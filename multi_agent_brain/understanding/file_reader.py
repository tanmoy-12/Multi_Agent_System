"""Reads every uploaded file *before* the request is planned.

Why this exists
---------------
The planner used to see an upload as a file name and nothing else. Asked
*"convert it into Java and explain OOP in Java, with a summary, as a PDF"* with
a PDF attached, it had no idea that "it" was a Python program inside that PDF.
It filled the gap from its own prompt: the plan it produced was a Java *bank
account* -- the worked example it had been shown -- and nothing in the run ever
looked at the file. A person would have opened the attachment first. Now the
system does.

What it produces
----------------
One :class:`FileDigest` per upload: what kind of file it is, its title and
section outline, its text, every block of source code in it (with the
language and the names it defines), table shapes for data files, and a
description for images. All of it is read deterministically -- the same
extractors the vision agent uses -- except image content, which only a vision
model can see.

The digest feeds three readers:

* the request-understanding step, which summarises each file and rewrites the
  request so "it" names the thing it refers to;
* the planner, which sees each file's summary and facts;
* every agent in the run, through the run metadata, so the coding agent gets
  the Python source out of the PDF without a separate task to "read the file".
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..utils import languages

logger = logging.getLogger(__name__)

DOCUMENT = "document"
DATA = "data"
IMAGE = "image"
CODE = "code"
UNREADABLE = "unreadable"

_DATA_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xlsm", ".parquet", ".jsonl"}
_MONOSPACE_FONT = re.compile(r"cour|mono|consol|menlo|code|fixed|lucida ?console|"
                             r"inconsolata|dejavu ?sans ?m|source ?code", re.I)

#: How much text one digest keeps in memory. Agents get a slice of it.
TEXT_CAP = 60_000


@dataclass
class CodeBlock:
    """One piece of source code found in a file."""

    source: str
    language: Optional[str] = None
    names: List[str] = field(default_factory=list)
    #: Where it was found: "page 2", "lines 10-40", "the whole file".
    where: str = ""

    @property
    def display_language(self) -> str:
        return languages.get(self.language).display if self.language else "code"

    def as_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "language": self.language,
                "names": list(self.names), "where": self.where}


@dataclass
class FileDigest:
    """Everything the system knows about one uploaded file before planning."""

    path: str
    name: str
    kind: str = UNREADABLE
    doc_type: str = ""
    pages: int = 0
    title: str = ""
    outline: List[str] = field(default_factory=list)
    text: str = ""
    code_blocks: List[CodeBlock] = field(default_factory=list)
    tables: int = 0
    columns: List[str] = field(default_factory=list)
    rows: int = 0
    sample_rows: List[List[str]] = field(default_factory=list)
    #: What the vision model saw, for images and scanned pages.
    description: str = ""
    #: Pages whose text came from the vision model rather than a text layer.
    ocr_pages: List[int] = field(default_factory=list)
    #: Pages with no text layer that were not read.
    unread_pages: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: str = ""
    #: Two or three sentences on what is in the file. Written by the
    #: understanding step; ``facts()`` stands in until then.
    summary: str = ""

    # ------------------------------------------------------------ properties

    @property
    def readable(self) -> bool:
        return not self.error and bool(self.text.strip() or self.description.strip()
                                       or self.columns)

    @property
    def has_text_layer(self) -> bool:
        """Whether the file's content was read from real text, not pixels."""
        return self.readable and self.kind in (DOCUMENT, CODE, DATA) \
            and not self.unread_pages

    @property
    def code_languages(self) -> List[str]:
        found: List[str] = []
        for block in self.code_blocks:
            if block.language and block.language not in found:
                found.append(block.language)
        return found

    @property
    def code_names(self) -> List[str]:
        names: List[str] = []
        for block in self.code_blocks:
            for name in block.names:
                if name not in names and not name.startswith("_"):
                    names.append(name)
        return names

    # --------------------------------------------------------------- views

    def kind_label(self) -> str:
        labels = {"pdf": "PDF", "docx": "Word document", "pptx": "PowerPoint",
                  "xlsx": "Excel workbook", "csv": "CSV file", "html": "web page",
                  "text": "text file", "image": "image", "parquet": "Parquet file",
                  "json": "JSON file"}
        if self.kind == CODE and self.code_blocks:
            return f"{self.code_blocks[0].display_language} source file"
        return labels.get(self.doc_type, self.doc_type or self.kind)

    def facts(self) -> str:
        """A deterministic one-paragraph description, true by construction."""
        if self.error:
            return f"Could not be read: {self.error}"
        parts: List[str] = [self.kind_label()]
        if self.pages and self.kind == DOCUMENT:
            unit = {"pptx": "slide", "xlsx": "sheet"}.get(self.doc_type, "page")
            parts[0] += f", {self.pages} {unit}{'s' if self.pages != 1 else ''}"
        if self.title:
            parts.append(f"titled \"{self.title}\"")
        sentence = ", ".join(parts) + "."
        extra: List[str] = []
        if self.outline:
            shown = [h for h in self.outline if h != self.title][:8]
            if shown:
                extra.append("Sections: " + "; ".join(shown)
                             + ("; ..." if len(self.outline) > len(shown) + 1 else "")
                             + ".")
        if self.code_blocks:
            langs = ", ".join(languages.get(l).display for l in self.code_languages) \
                or "source"
            names = self.code_names
            what = f"Contains {langs} code"
            if self.kind != CODE:
                what += (f" ({len(self.code_blocks)} block"
                         f"{'s' if len(self.code_blocks) != 1 else ''})")
            if names:
                what += " defining " + ", ".join(names[:12]) + (
                    ", ..." if len(names) > 12 else "")
            extra.append(what + ".")
        if self.columns:
            extra.append(f"{self.rows} rows; columns: "
                         + ", ".join(self.columns[:20])
                         + (", ..." if len(self.columns) > 20 else "") + ".")
        elif self.tables:
            extra.append(f"{self.tables} table{'s' if self.tables != 1 else ''}.")
        if self.description:
            extra.append(f"What it shows: {self.description[:400].strip()}")
        if self.ocr_pages:
            extra.append(f"Text of page(s) {self.ocr_pages[:10]} was read by the "
                         f"vision model and may contain errors.")
        if self.unread_pages:
            extra.append(f"{len(self.unread_pages)} page(s) are images that were "
                         f"not read yet.")
        return " ".join([sentence] + extra)

    def excerpt(self, budget: int = 2500) -> str:
        """The file as a model should first see it: shape, code, then text."""
        lines: List[str] = [f"Facts: {self.facts()}"]
        remaining = budget - len(lines[0])
        if self.columns and self.sample_rows:
            rows = [" | ".join(self.columns[:12])] + [
                " | ".join(str(c) for c in row[:12]) for row in self.sample_rows[:5]]
            block = "First rows:\n" + "\n".join(rows)
            lines.append(block[:max(0, remaining)])
            remaining -= len(block)
        if self.code_blocks and remaining > 300:
            biggest = max(self.code_blocks, key=lambda b: len(b.source))
            code = biggest.source
            share = int(remaining * (0.7 if self.kind != CODE else 0.95))
            if len(code) > share:
                code = code[:share] + "\n... (truncated)"
            lines.append(f"Code ({biggest.display_language}, {biggest.where}):\n{code}")
            remaining -= len(code) + 40
        if self.kind != CODE and self.text and remaining > 200:
            body = re.sub(r"\n{3,}", "\n\n", self.text).strip()
            lines.append("Text:\n" + body[:remaining]
                         + (" ..." if len(body) > remaining else ""))
        return "\n".join(lines)

    def context_text(self, budget: int = 12_000) -> str:
        """The file's content for an agent that must work from it."""
        header = f"=== {self.name} ({self.kind_label()}) ==="
        if self.error:
            return f"{header}\nCould not be read: {self.error}"
        parts: List[str] = [header]
        if self.summary:
            parts.append(f"Summary: {self.summary}")
        if self.columns:
            parts.append(f"Columns: {', '.join(self.columns)}; {self.rows} rows.")
        if self.description:
            parts.append(f"What the image shows: {self.description}")
        body = self.text.strip()
        if body:
            if len(body) > budget:
                body = body[:budget] + "\n... (the rest of the file is not shown)"
            parts.append(body)
        return "\n".join(parts)

    def as_context(self, text_cap: int = 30_000) -> Dict[str, Any]:
        """A JSON-safe record for the run metadata, which every agent reads."""
        return {
            "name": self.name, "path": self.path, "kind": self.kind,
            "doc_type": self.doc_type, "title": self.title,
            "summary": self.summary or self.facts(), "facts": self.facts(),
            "outline": list(self.outline[:40]),
            "text": self.text[:text_cap],
            "truncated": len(self.text) > text_cap,
            "code_blocks": [b.as_dict() for b in self.code_blocks],
            "columns": list(self.columns), "rows": self.rows,
            "description": self.description,
            "readable": self.readable, "error": self.error,
            "warnings": list(self.warnings),
        }

    def as_record(self) -> Dict[str, Any]:
        """What the saved plan keeps: no full text, just what was understood."""
        return {"name": self.name, "kind": self.kind, "doc_type": self.doc_type,
                "summary": self.summary or self.facts(), "facts": self.facts(),
                "code_languages": self.code_languages, "error": self.error}


# ---------------------------------------------------------------------------
# finding code inside documents
# ---------------------------------------------------------------------------


def _code_runs(lines: Sequence[str], min_lines: int = 3) -> List[List[str]]:
    """Runs of consecutive code-looking lines in plain text.

    Used where a document carries no font information (text files, Word
    documents without code styles, PDFs whose code is not in a monospace
    font). Blank lines inside a run are kept; a run must contain at least
    ``min_lines`` code lines to count, so one stray "x = 1" in prose is not
    reported as a program.
    """
    runs: List[List[str]] = []
    current: List[str] = []
    code_lines = 0
    for line in list(lines) + [""]:
        if languages.looks_like_code_line(line):
            current.append(line.rstrip())
            code_lines += 1
        elif not line.strip() and current:
            current.append("")
        else:
            if code_lines >= min_lines:
                runs.append(current)
            current, code_lines = [], 0
    if code_lines >= min_lines:
        runs.append(current)
    return [[l for l in run] for run in runs]


def _block(lines: Sequence[str], where: str, hint: str = "") -> Optional[CodeBlock]:
    source = "\n".join(lines).strip("\n")
    if not source.strip():
        return None
    language = languages.guess_language(source, hint)
    if language is None and not hint:
        return None
    return CodeBlock(source=source + "\n", language=language,
                     names=languages.defined_names(source, language), where=where)


def combined_program(blocks: Sequence[CodeBlock], language: Optional[str] = None
                     ) -> str:
    """The program a document contains, as one piece of source.

    A tutorial shows a program a few lines at a time and often ends with the
    full listing. When one block defines (nearly) everything the others do,
    that block *is* the program and is returned alone -- gluing the fragments
    to it would define every class twice. Otherwise the fragments are joined
    in document order, which is how the document builds the program up.
    """
    if not blocks:
        return ""
    if language is None:
        counts: Dict[str, int] = {}
        for block in blocks:
            if block.language:
                counts[block.language] = counts.get(block.language, 0) + len(block.source)
        language = max(counts, key=counts.get) if counts else None
    chosen = [b for b in blocks if language is None or b.language == language]
    if not chosen:
        return ""
    every_name = {n for b in chosen for n in b.names}
    biggest = max(chosen, key=lambda b: len(b.source))
    if every_name and len(set(biggest.names) & every_name) >= 0.8 * len(every_name):
        return biggest.source
    seen: set = set()
    parts: List[str] = []
    for block in chosen:
        key = block.source.strip()
        if key in seen:
            continue
        seen.add(key)
        parts.append(block.source.rstrip())
    return "\n\n".join(parts) + "\n"


def _pdf_structure(path: Path, max_pages: int) -> Dict[str, Any]:
    """Code blocks, with indentation, from a PDF's monospace text.

    The generic extractor strips each line, which is right for prose and
    wrong for Python, where indentation is syntax. Code in a PDF is almost
    always set in a monospace font, so lines in one are collected separately,
    and any indentation the PDF stored as position rather than as spaces is
    rebuilt from each line's x offset.
    """
    from ..agents.vision.extractors import _import_pymupdf

    fitz = _import_pymupdf()
    blocks: List[CodeBlock] = []
    pdf = fitz.open(str(path))
    try:
        #: (x offset, text, font size) for each monospace line of the block
        #: being collected. A block that runs over a page break stays one
        #: block: only a line of prose ends it.
        current: List[tuple] = []
        first_page = 0

        def flush():
            nonlocal current
            if current:
                left = min(x for x, _, _ in current)
                sizes = sorted(s for _, _, s in current)
                char_width = (sizes[len(sizes) // 2] or 10.0) * 0.6
                lines = []
                for x0, text, _ in current:
                    if not text.startswith((" ", "\t")) and x0 > left + char_width * 0.8:
                        text = " " * int(round((x0 - left) / char_width)) + text
                    lines.append(text.rstrip())
                block = _block(lines, f"page {first_page}")
                if block is not None:
                    blocks.append(block)
            current = []

        for index in range(min(pdf.page_count, max_pages)):
            data = pdf.load_page(index).get_text("dict")
            for raw_block in data.get("blocks", []):
                if raw_block.get("type") != 0:
                    continue
                for line in raw_block.get("lines", []):
                    spans = [s for s in line.get("spans", []) if s.get("text")]
                    text = "".join(s["text"] for s in spans)
                    if not text.strip():
                        continue
                    mono = all(_MONOSPACE_FONT.search(s.get("font", ""))
                               for s in spans if s["text"].strip())
                    if not mono:
                        flush()
                        continue
                    if not current:
                        first_page = index + 1
                    current.append((float(line.get("bbox", [0])[0]), text,
                                    float(spans[0].get("size", 10) or 10)))
        flush()
    finally:
        pdf.close()
    return {"code_blocks": blocks}


def _docx_code_blocks(path: Path) -> List[CodeBlock]:
    """Code in a Word document: paragraphs set in a code style or font."""
    import docx

    source = docx.Document(str(path))
    blocks: List[CodeBlock] = []
    current: List[str] = []

    def is_code(paragraph) -> bool:
        style = (paragraph.style.name if paragraph.style is not None else "") or ""
        if re.search(r"code|preformatted|source|verbatim|plain text", style, re.I):
            return True
        fonts = [run.font.name for run in paragraph.runs if run.text.strip()]
        return bool(fonts) and all(f and _MONOSPACE_FONT.search(f) for f in fonts)

    for paragraph in source.paragraphs:
        if is_code(paragraph):
            current.extend(paragraph.text.split("\n"))
            continue
        if current and not paragraph.text.strip():
            current.append("")
            continue
        if current:
            block = _block(current, "document")
            if block is not None:
                blocks.append(block)
            current = []
    if current:
        block = _block(current, "document")
        if block is not None:
            blocks.append(block)
    return blocks


_FENCE = re.compile(r"```[ \t]*([\w+#.-]*)[ \t]*\n(.*?)```", re.S)


def _fenced_blocks(text: str) -> List[CodeBlock]:
    blocks: List[CodeBlock] = []
    for match in _FENCE.finditer(text or ""):
        block = _block(match.group(2).splitlines(), "fenced block",
                       hint=match.group(1))
        if block is not None:
            blocks.append(block)
    return blocks


def _heuristic_blocks(text: str) -> List[CodeBlock]:
    blocks: List[CodeBlock] = []
    for run in _code_runs((text or "").splitlines()):
        block = _block(run, "text")
        if block is not None:
            blocks.append(block)
    return blocks


# ---------------------------------------------------------------------------
# reading one file (no model involved)
# ---------------------------------------------------------------------------


def _read_code_file(path: Path, digest: FileDigest) -> None:
    from ..agents.vision.extractors import _decode_text

    raw = path.read_bytes()
    text = _decode_text(raw).replace("\r\n", "\n").replace("\r", "\n")
    language = languages.by_extension(path.name)
    digest.kind = CODE
    digest.doc_type = (language.key if language else "text")
    digest.text = text[:TEXT_CAP]
    digest.pages = 1
    digest.code_blocks = [CodeBlock(
        source=text if text.endswith("\n") else text + "\n",
        language=language.key if language else languages.guess_language(text),
        names=languages.defined_names(text), where="the whole file")]


def _read_data_file(path: Path, digest: FileDigest) -> None:
    """Shape of a dataset: columns, row count and the first few rows."""
    suffix = path.suffix.lower()
    digest.kind = DATA
    digest.doc_type = {"csv": "csv", "tsv": "csv", "xlsx": "xlsx", "xlsm": "xlsx",
                       "parquet": "parquet", "jsonl": "json"}.get(suffix[1:], suffix[1:])
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - pandas is a project dependency
        pd = None

    frame = None
    if pd is not None:
        try:
            if suffix in (".csv", ".tsv"):
                frame = pd.read_csv(path, sep=None, engine="python", nrows=50_000)
            elif suffix in (".xlsx", ".xlsm"):
                sheets = pd.read_excel(path, sheet_name=None, nrows=50_000)
                if sheets:
                    digest.pages = len(sheets)
                    digest.outline = [f"sheet '{name}' ({len(df)} rows)"
                                      for name, df in sheets.items()]
                    frame = next(iter(sheets.values()))
            elif suffix == ".parquet":
                frame = pd.read_parquet(path)
            elif suffix == ".jsonl":
                frame = pd.read_json(path, lines=True)
        except Exception as exc:  # noqa: BLE001 - fall back to the extractor
            digest.warnings.append(f"could not read the table directly: {exc}")
            frame = None
    if frame is not None:
        digest.columns = [str(c) for c in frame.columns]
        digest.rows = int(len(frame))
        digest.sample_rows = [[("" if v is None else str(v))[:40] for v in row]
                              for row in frame.head(5).itertuples(index=False)]
        digest.text = frame.head(40).to_csv(index=False)[:TEXT_CAP]
        return
    # Without pandas (or when it failed) the vision extractor still renders
    # the cells as text.
    _read_document(path, digest)
    digest.kind = DATA


def _read_document(path: Path, digest: FileDigest) -> None:
    from ..agents.vision.document import BlockKind, ExtractionError
    from ..agents.vision.extractors import ExtractionLimits, extract_document

    try:
        document = extract_document(path, ExtractionLimits(max_pages=120))
    except ExtractionError as exc:
        digest.error = str(exc)
        return
    digest.kind = IMAGE if document.doc_type == "image" else DOCUMENT
    digest.doc_type = document.doc_type
    digest.pages = document.page_count
    digest.warnings.extend(document.warnings)
    digest.unread_pages = list(document.pages_needing_ocr)
    meta = document.metadata or {}

    headings: List[str] = []
    tables = 0
    for page in document.pages:
        for block in page.blocks:
            if block.kind == BlockKind.HEADING and block.text.strip():
                if block.text.strip() not in headings:
                    headings.append(block.text.strip()[:120])
            elif block.kind == BlockKind.TABLE:
                tables += 1
    digest.outline = headings[:60]
    digest.tables = tables
    digest.title = (str(meta.get("title") or "").strip()
                    or (headings[0] if headings else "")
                    or next((line.strip() for line in document.text.splitlines()
                             if line.strip()), "")[:120])
    if document.doc_type == "csv":
        digest.columns = [str(c) for c in meta.get("columns") or []]
        digest.rows = int(meta.get("data_rows") or 0)
    digest.text = document.text[:TEXT_CAP]

    # Code: by font where the format records one, by fence in markdown, and by
    # the shape of the lines everywhere else.
    blocks: List[CodeBlock] = []
    try:
        if document.doc_type == "pdf":
            blocks = _pdf_structure(path, max_pages=120)["code_blocks"]
        elif document.doc_type == "docx":
            blocks = _docx_code_blocks(path)
    except Exception as exc:  # noqa: BLE001 - code detection is a bonus
        logger.debug("code detection by font failed for %s: %s", path.name, exc)
    if not blocks:
        raw_text = document.text
        if document.doc_type == "text" and path.suffix.lower() in (".md", ".markdown"):
            try:
                from ..agents.vision.extractors import _decode_text
                raw_text = _decode_text(path.read_bytes())
            except OSError:
                pass
        blocks = _fenced_blocks(raw_text) or _heuristic_blocks(raw_text)
    digest.code_blocks = [b for b in blocks if b.language][:40]

    if digest.code_blocks and document.doc_type == "pdf":
        # The extracted text lost the code's indentation; put the faithful
        # copies back in so an agent reading the text sees runnable code.
        digest.text = _with_code_restored(digest.text, digest.code_blocks)[:TEXT_CAP]


def _with_code_restored(text: str, blocks: Sequence[CodeBlock]) -> str:
    """Replace each code block's stripped lines in ``text`` with the real ones."""
    for block in blocks:
        lines = [l for l in block.source.splitlines() if l.strip()]
        if not lines:
            continue
        stripped = [l.strip() for l in lines]
        first, last = re.escape(stripped[0]), re.escape(stripped[-1])
        pattern = re.compile(first + r".*?" + last, re.S)
        fence = languages.get(block.language).fence if block.language else ""
        replacement = f"```{fence}\n{block.source.rstrip()}\n```"
        text, count = pattern.subn(lambda _m: replacement, text, count=1)
    return text


def read_file(path: str) -> FileDigest:
    """Read one file without any model. Never raises."""
    file_path = Path(str(path))
    digest = FileDigest(path=str(file_path), name=file_path.name)
    try:
        if not file_path.is_file():
            digest.error = "the file no longer exists"
            return digest
        suffix = file_path.suffix.lower()
        if suffix in languages.CODE_EXTENSIONS:
            _read_code_file(file_path, digest)
        elif suffix in _DATA_EXTENSIONS:
            _read_data_file(file_path, digest)
        elif suffix == ".json":
            _read_document(file_path, digest)
            try:
                parsed = json.loads(file_path.read_text(encoding="utf-8"))
                if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                    digest.kind = DATA
                    digest.doc_type = "json"
                    digest.columns = [str(k) for k in parsed[0]]
                    digest.rows = len(parsed)
            except (ValueError, OSError):
                pass
        else:
            _read_document(file_path, digest)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop a run
        logger.warning("reading %s failed: %s: %s", file_path.name,
                       type(exc).__name__, exc)
        digest.error = f"{type(exc).__name__}: {exc}"
    return digest


# ---------------------------------------------------------------------------
# the parts only a vision model can read
# ---------------------------------------------------------------------------


class _Vision:
    """The local vision model, probed once and used for images and scans."""

    def __init__(self, client=None, *, timeout: Optional[float] = None):
        from ..config import settings
        if client is None:
            from ..llm.ollama_client import OllamaClient
            client = OllamaClient(
                model=settings.VISION_IMAGE_MODEL,
                timeout=timeout or settings.FILE_READER_VISION_TIMEOUT,
                temperature=0.0)
        from ..agents.vision.vision_backend import VisionReader
        self.client = client
        self.reader = VisionReader(client,
                                   max_dimension=settings.VISION_IMAGE_MAX_DIMENSION)
        self._available: Optional[bool] = None
        self.detail = ""

    async def available(self) -> bool:
        if self._available is None:
            try:
                capability = await self.client.probe(expect_images=True)
                self._available = bool(capability.available
                                       and capability.supports_images)
                self.detail = capability.detail or ""
            except Exception as exc:  # noqa: BLE001
                self._available = False
                self.detail = f"{type(exc).__name__}: {exc}"
        return self._available


async def _look_at_images(digest: FileDigest, vision: _Vision,
                          ocr_pages: int) -> None:
    from ..agents.vision.extractors import render_pdf_page_png

    if digest.kind == IMAGE:
        if not await vision.available():
            digest.warnings.append(f"the image could not be looked at: "
                                   f"{vision.detail or 'no vision model'}")
            return
        try:
            raw = Path(digest.path).read_bytes()
            digest.description = (await vision.reader.describe(raw)).strip()[:2000]
            digest.text = digest.description
            if digest.description:
                # The image's one "page" has now been looked at.
                digest.unread_pages = []
        except Exception as exc:  # noqa: BLE001
            digest.warnings.append(f"the vision model could not read the image: {exc}")
        return

    if digest.doc_type == "pdf" and digest.unread_pages and ocr_pages > 0:
        if not await vision.available():
            digest.warnings.append(
                f"{len(digest.unread_pages)} scanned page(s) were not read: "
                f"{vision.detail or 'no vision model'}")
            return
        read: List[str] = []
        for number in list(digest.unread_pages)[:ocr_pages]:
            try:
                png = render_pdf_page_png(digest.path, number, dpi=150)
                text = (await vision.reader.transcribe(png)).strip()
            except Exception as exc:  # noqa: BLE001
                digest.warnings.append(f"page {number} could not be read: {exc}")
                continue
            if text:
                read.append(f"[page {number}, read by the vision model]\n{text}")
                digest.ocr_pages.append(number)
        digest.unread_pages = [p for p in digest.unread_pages
                               if p not in digest.ocr_pages]
        if read:
            digest.text = (digest.text + "\n\n" + "\n\n".join(read)).strip()[:TEXT_CAP]
            if not digest.title:
                digest.title = read[0].split("\n", 2)[1][:120] if "\n" in read[0] else ""
            if not digest.code_blocks:
                digest.code_blocks = _heuristic_blocks("\n".join(read))


async def read_files(paths: Sequence[str], *, vision_client=None,
                     look_at_images: Optional[bool] = None,
                     ocr_pages: Optional[int] = None,
                     on_file: Optional[Callable[[FileDigest], None]] = None
                     ) -> List[FileDigest]:
    """Read every upload. Text is read on a worker thread; pixels by the model.

    ``look_at_images`` (default: the ``FILE_READER_IMAGES`` setting) turns the
    vision model on for images and scanned pages. Without it an image is still
    listed -- its size and format -- so the planner knows it exists.
    """
    from ..config import settings

    if look_at_images is None:
        look_at_images = settings.FILE_READER_IMAGES
    if ocr_pages is None:
        ocr_pages = settings.FILE_READER_OCR_PAGES
    digests: List[FileDigest] = []
    vision: Optional[_Vision] = None
    for path in paths:
        digest = await asyncio.to_thread(read_file, str(path))
        needs_eyes = digest.kind == IMAGE or (digest.doc_type == "pdf"
                                              and digest.unread_pages)
        if needs_eyes and look_at_images and not digest.error:
            if vision is None:
                vision = _Vision(vision_client)
            await _look_at_images(digest, vision, ocr_pages)
        logger.info("[FILE_READER] %s: %s", digest.name, digest.facts()[:300])
        digests.append(digest)
        if on_file is not None:
            try:
                on_file(digest)
            except Exception:  # noqa: BLE001 - a display hook must not break reading
                logger.debug("on_file hook failed", exc_info=True)
    return digests
