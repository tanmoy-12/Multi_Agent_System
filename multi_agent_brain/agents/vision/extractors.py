"""Deterministic text extraction, one extractor per file family.

No language model is involved here. Everything these extractors return was physically
present in the file, which is what makes later citations verifiable.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Type

from .document import Block, BlockKind, Document, ExtractionError, Page

logger = logging.getLogger(__name__)

# Tried in order; the first that decodes without replacement characters wins.
_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


@dataclass
class ExtractionLimits:
    """Hard ceilings, so a pathological file degrades instead of exhausting memory."""
    max_file_mb: int = 50
    max_pages: int = 300
    max_chars: int = 4_000_000
    # Below this many characters a PDF page is treated as having no usable text layer.
    min_chars_per_pdf_page: int = 12


def _decode_text(raw: bytes) -> str:
    for encoding in _TEXT_ENCODINGS:
        try:
            decoded = raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
        if "�" not in decoded:
            return decoded
    # Last resort: never fail on encoding alone, but make the damage visible.
    return raw.decode("utf-8", errors="replace")


def _split_paragraphs(text: str) -> List[str]:
    parts: List[str] = []
    for raw in text.replace("\r\n", "\n").split("\n\n"):
        cleaned = raw.strip()
        if cleaned:
            parts.append(cleaned)
    return parts


class BaseExtractor:
    extensions: Sequence[str] = ()
    doc_type: str = "unknown"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:  # pragma: no cover
        raise NotImplementedError

    def _new_document(self, path: Path) -> Document:
        return Document(path=str(path), filename=path.name, doc_type=self.doc_type)


# --------------------------------------------------------------------------------- PDF

class PdfExtractor(BaseExtractor):
    extensions = (".pdf",)
    doc_type = "pdf"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        fitz = _import_pymupdf()

        document = self._new_document(path)
        try:
            pdf = fitz.open(str(path))
        except Exception as exc:
            raise ExtractionError(f"Could not open the PDF: {exc}", reason="CORRUPT") from exc

        try:
            if pdf.needs_pass:
                raise ExtractionError("The PDF is password-protected.", reason="ENCRYPTED")
            if pdf.page_count == 0:
                raise ExtractionError("The PDF contains no pages.", reason="EMPTY")

            document.metadata = {
                "page_count": pdf.page_count,
                "title": (pdf.metadata or {}).get("title") or "",
                "author": (pdf.metadata or {}).get("author") or "",
            }

            page_limit = min(pdf.page_count, limits.max_pages)
            if pdf.page_count > page_limit:
                document.warnings.append(
                    f"PDF has {pdf.page_count} pages; only the first {page_limit} were read "
                    f"(max_pages={limits.max_pages}).")

            total_chars = 0
            for index in range(page_limit):
                page = pdf.load_page(index)
                blocks, raw_text = self._page_blocks(page)
                has_text = len(raw_text.strip()) >= limits.min_chars_per_pdf_page
                document.pages.append(Page(
                    number=index + 1,
                    label=f"page {index + 1}",
                    blocks=blocks if has_text else [],
                    has_text_layer=has_text,
                    needs_ocr=not has_text,
                    width=float(page.rect.width),
                    height=float(page.rect.height),
                ))
                total_chars += len(raw_text)
                if total_chars > limits.max_chars:
                    document.warnings.append(
                        f"Stopped after page {index + 1}: character cap "
                        f"({limits.max_chars}) reached.")
                    break

            scanned = document.pages_needing_ocr
            if scanned:
                document.warnings.append(
                    f"{len(scanned)} page(s) have no selectable text and need OCR: "
                    f"{scanned[:20]}{'...' if len(scanned) > 20 else ''}")
            return document
        finally:
            pdf.close()

    def _page_blocks(self, page) -> tuple[List[Block], str]:
        """Segment a page into blocks, inferring headings from relative font size."""
        try:
            data = page.get_text("dict")
        except Exception:
            text = page.get_text("text") or ""
            return [Block(kind=BlockKind.PARAGRAPH, text=p) for p in _split_paragraphs(text)], text

        sizes: List[float] = []
        raw_blocks: List[tuple[str, float]] = []
        for block in data.get("blocks", []):
            if block.get("type") != 0:  # 0 == text
                continue
            lines: List[str] = []
            block_sizes: List[float] = []
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                line_text = "".join(s.get("text", "") for s in spans).strip()
                if line_text:
                    lines.append(line_text)
                block_sizes.extend(float(s.get("size", 0)) for s in spans if s.get("text", "").strip())
            if not lines:
                continue
            text = "\n".join(lines).strip()
            size = max(block_sizes) if block_sizes else 0.0
            raw_blocks.append((text, size))
            sizes.extend(block_sizes)

        body_size = _median(sizes) if sizes else 0.0
        blocks: List[Block] = []
        for text, size in raw_blocks:
            is_heading = (body_size > 0 and size >= body_size * 1.18
                          and len(text) <= 140 and "\n" not in text)
            blocks.append(Block(
                kind=BlockKind.HEADING if is_heading else BlockKind.PARAGRAPH,
                text=text,
                level=1 if is_heading else None,
            ))
        return blocks, "\n".join(t for t, _ in raw_blocks)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(v for v in values if v > 0)
    if not ordered:
        return 0.0
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _import_pymupdf():
    """Import PyMuPDF under whichever name this version exposes.

    The package renamed its module from ``fitz`` to ``pymupdf``; the old name still works
    but emits a FutureWarning, so the new one is preferred when present.
    """
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        pass
    try:
        import fitz
        return fitz
    except ImportError as exc:
        raise ExtractionError(
            "PDF support requires PyMuPDF. Install with: pip install PyMuPDF",
            reason="MISSING_DEPENDENCY") from exc


def render_pdf_page_png(path: str, page_number: int, dpi: int = 160) -> bytes:
    """Rasterise one PDF page, for pages that have no text layer."""
    fitz = _import_pymupdf()

    pdf = fitz.open(str(path))
    try:
        if page_number < 1 or page_number > pdf.page_count:
            raise ExtractionError(f"Page {page_number} is out of range.", reason="BAD_PAGE")
        page = pdf.load_page(page_number - 1)
        zoom = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return pix.tobytes("png")
    finally:
        pdf.close()


# -------------------------------------------------------------------------------- DOCX

class DocxExtractor(BaseExtractor):
    extensions = (".docx",)
    doc_type = "docx"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        try:
            import docx
        except ImportError as exc:
            raise ExtractionError(
                "Word support requires python-docx. Install with: pip install python-docx",
                reason="MISSING_DEPENDENCY") from exc

        try:
            source = docx.Document(str(path))
        except Exception as exc:
            raise ExtractionError(
                f"Could not open the Word document: {exc}. Legacy .doc files are not "
                "supported; re-save as .docx.", reason="CORRUPT") from exc

        document = self._new_document(path)
        blocks: List[Block] = []
        section_path: List[str] = []

        for paragraph in source.paragraphs:
            text = (paragraph.text or "").strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            level = _heading_level(style)
            if level is not None:
                section_path = section_path[: level - 1]
                section_path.append(text)
                blocks.append(Block(kind=BlockKind.HEADING, text=text, level=level,
                                    section_path=list(section_path[:-1])))
            elif style.startswith("List"):
                blocks.append(Block(kind=BlockKind.LIST_ITEM, text=text,
                                    section_path=list(section_path)))
            else:
                blocks.append(Block(kind=BlockKind.PARAGRAPH, text=text,
                                    section_path=list(section_path)))

        for table_index, table in enumerate(source.tables, start=1):
            rendered = _render_table([[cell.text for cell in row.cells] for row in table.rows])
            if rendered:
                blocks.append(Block(kind=BlockKind.TABLE,
                                    text=f"[Table {table_index}]\n{rendered}",
                                    section_path=list(section_path)))

        if not blocks:
            document.warnings.append("The Word document contains no extractable text.")

        # Word has no fixed pagination available without rendering, so the file is one
        # citation unit. Section paths carry the real structure instead.
        document.pages.append(Page(number=1, label="document", blocks=blocks))
        document.metadata = {"paragraphs": len(source.paragraphs), "tables": len(source.tables)}
        return document


def _heading_level(style_name: str) -> Optional[int]:
    if not style_name.lower().startswith("heading"):
        return None
    tail = style_name.split()[-1]
    try:
        return max(1, min(9, int(tail)))
    except ValueError:
        return 1


def _render_table(rows: List[List[str]]) -> str:
    cleaned = [[(c or "").strip().replace("\n", " ") for c in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return ""
    # A pipe layout keeps each row on one line, so a chunk never splits a row's cells
    # from its header and a quoted cell value stays verifiable.
    return "\n".join(" | ".join(row) for row in cleaned)


# -------------------------------------------------------------------------------- XLSX

class XlsxExtractor(BaseExtractor):
    extensions = (".xlsx", ".xlsm")
    doc_type = "xlsx"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        try:
            import openpyxl
        except ImportError as exc:
            raise ExtractionError(
                "Spreadsheet support requires openpyxl. Install with: pip install openpyxl",
                reason="MISSING_DEPENDENCY") from exc

        try:
            workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        except Exception as exc:
            raise ExtractionError(f"Could not open the spreadsheet: {exc}",
                                  reason="CORRUPT") from exc

        document = self._new_document(path)
        try:
            for index, sheet in enumerate(workbook.worksheets, start=1):
                if index > limits.max_pages:
                    document.warnings.append(
                        f"Workbook has {len(workbook.worksheets)} sheets; only the first "
                        f"{limits.max_pages} were read.")
                    break
                rows: List[List[str]] = []
                for row in sheet.iter_rows(values_only=True):
                    values = ["" if v is None else str(v) for v in row]
                    if any(v.strip() for v in values):
                        rows.append(values)
                    if len(rows) >= 5000:
                        document.warnings.append(
                            f"Sheet '{sheet.title}' truncated at 5000 non-empty rows.")
                        break
                blocks = []
                if rows:
                    blocks.append(Block(kind=BlockKind.TABLE, text=_render_table(rows),
                                        section_path=[sheet.title]))
                document.pages.append(Page(number=index, label=f"sheet '{sheet.title}'",
                                           blocks=blocks))
            document.metadata = {"sheets": [ws.title for ws in workbook.worksheets]}
        finally:
            workbook.close()

        if not any(p.text.strip() for p in document.pages):
            document.warnings.append("The spreadsheet contains no readable cell values.")
        return document


# -------------------------------------------------------------------------------- PPTX

class PptxExtractor(BaseExtractor):
    extensions = (".pptx",)
    doc_type = "pptx"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        try:
            from pptx import Presentation
        except ImportError as exc:
            raise ExtractionError(
                "PowerPoint support requires python-pptx. Install with: pip install python-pptx",
                reason="MISSING_DEPENDENCY") from exc

        try:
            presentation = Presentation(str(path))
        except Exception as exc:
            raise ExtractionError(f"Could not open the presentation: {exc}",
                                  reason="CORRUPT") from exc

        document = self._new_document(path)
        for index, slide in enumerate(presentation.slides, start=1):
            if index > limits.max_pages:
                document.warnings.append(f"Only the first {limits.max_pages} slides were read.")
                break
            blocks: List[Block] = []
            title = ""
            try:
                if slide.shapes.title is not None and slide.shapes.title.text.strip():
                    title = slide.shapes.title.text.strip()
                    blocks.append(Block(kind=BlockKind.HEADING, text=title, level=1))
            except Exception:
                pass

            for shape in slide.shapes:
                if not getattr(shape, "has_text_frame", False):
                    if getattr(shape, "has_table", False):
                        rows = [[c.text for c in row.cells] for row in shape.table.rows]
                        rendered = _render_table(rows)
                        if rendered:
                            blocks.append(Block(kind=BlockKind.TABLE, text=rendered,
                                                section_path=[title] if title else []))
                    continue
                text = (shape.text_frame.text or "").strip()
                if text and text != title:
                    blocks.append(Block(kind=BlockKind.PARAGRAPH, text=text,
                                        section_path=[title] if title else []))

            try:
                if slide.has_notes_slide:
                    notes = (slide.notes_slide.notes_text_frame.text or "").strip()
                    if notes:
                        blocks.append(Block(kind=BlockKind.NOTES, text=f"[Speaker notes]\n{notes}",
                                            section_path=[title] if title else []))
            except Exception:
                pass

            document.pages.append(Page(number=index, label=f"slide {index}", blocks=blocks))

        document.metadata = {"slides": len(document.pages)}
        if not any(p.text.strip() for p in document.pages):
            document.warnings.append(
                "No text found on any slide; the deck may be image-only and need OCR.")
        return document


# ------------------------------------------------------------------------- plain / html

class _HtmlTextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "template"}
    _HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: List[Block] = []
        self._buffer: List[str] = []
        self._skip_depth = 0
        self._heading: Optional[int] = None

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._HEADINGS:
            self._flush()
            self._heading = self._HEADINGS[tag]
        elif tag in ("p", "br", "div", "li", "tr", "section", "article"):
            self._flush()

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._HEADINGS:
            self._flush()

    def handle_data(self, data):
        if self._skip_depth == 0 and data.strip():
            self._buffer.append(data.strip())

    def _flush(self):
        text = " ".join(self._buffer).strip()
        self._buffer.clear()
        if not text:
            self._heading = None
            return
        if self._heading is not None:
            self.blocks.append(Block(kind=BlockKind.HEADING, text=text, level=self._heading))
            self._heading = None
        else:
            self.blocks.append(Block(kind=BlockKind.PARAGRAPH, text=text))

    def close(self):
        super().close()
        self._flush()


class HtmlExtractor(BaseExtractor):
    extensions = (".html", ".htm", ".xhtml")
    doc_type = "html"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        raw = path.read_bytes()
        parser = _HtmlTextExtractor()
        parser.feed(_decode_text(raw))
        parser.close()
        document = self._new_document(path)
        if not parser.blocks:
            document.warnings.append("No readable text found in the HTML file.")
        document.pages.append(Page(number=1, label="document", blocks=parser.blocks))
        return document


class CsvExtractor(BaseExtractor):
    extensions = (".csv", ".tsv")
    doc_type = "csv"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        text = _decode_text(path.read_bytes())
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
            delimiter = dialect.delimiter
        except Exception:
            pass

        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
        rows = [r for r in rows if any((c or "").strip() for c in r)]
        document = self._new_document(path)
        if not rows:
            document.warnings.append("The delimited file contains no rows.")
            document.pages.append(Page(number=1, label="document", blocks=[]))
            return document

        header, body = rows[0], rows[1:]
        # Repeat the header inside every chunk-sized slab so a retrieved row is still
        # interpretable on its own.
        blocks: List[Block] = []
        slab = 40
        for start in range(0, max(len(body), 1), slab):
            window = body[start:start + slab]
            rendered = _render_table([header] + window)
            blocks.append(Block(kind=BlockKind.TABLE, text=rendered,
                                section_path=[f"rows {start + 1}-{start + len(window)}"]))
        document.pages.append(Page(number=1, label="document", blocks=blocks))
        document.metadata = {"columns": header, "data_rows": len(body)}
        return document


class PlainTextExtractor(BaseExtractor):
    extensions = (".txt", ".md", ".markdown", ".rst", ".log", ".json", ".yaml", ".yml",
                  ".py", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".go", ".rs", ".sql",
                  ".sh", ".ini", ".cfg", ".toml", ".xml", ".tex")
    doc_type = "text"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        text = _decode_text(path.read_bytes())
        document = self._new_document(path)
        suffix = path.suffix.lower()

        if suffix == ".json":
            try:
                parsed = json.loads(text)
                text = json.dumps(parsed, indent=2, ensure_ascii=False)
            except json.JSONDecodeError as exc:
                document.warnings.append(f"File is not valid JSON ({exc}); read as plain text.")

        blocks: List[Block] = []
        if suffix in (".md", ".markdown"):
            blocks = _markdown_blocks(text)
        else:
            blocks = [Block(kind=BlockKind.PARAGRAPH, text=p) for p in _split_paragraphs(text)]

        if not blocks:
            document.warnings.append("The file is empty or contains only whitespace.")
        document.pages.append(Page(number=1, label="document", blocks=blocks))
        document.metadata = {"characters": len(text)}
        return document


def _markdown_blocks(text: str) -> List[Block]:
    blocks: List[Block] = []
    section_path: List[str] = []
    buffer: List[str] = []
    in_fence = False

    def flush():
        joined = "\n".join(buffer).strip()
        buffer.clear()
        if joined:
            blocks.append(Block(kind=BlockKind.PARAGRAPH, text=joined,
                                section_path=list(section_path)))

    for line in text.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            buffer.append(line)
            continue
        if not in_fence and stripped.startswith("#"):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped.lstrip("#").strip()
            if title:
                section_path = section_path[: max(0, level - 1)]
                section_path.append(title)
                blocks.append(Block(kind=BlockKind.HEADING, text=title, level=level,
                                    section_path=list(section_path[:-1])))
            continue
        if not stripped and not in_fence:
            flush()
            continue
        buffer.append(line)
    flush()
    return blocks


# ------------------------------------------------------------------------------ images

class ImageExtractor(BaseExtractor):
    extensions = tuple(IMAGE_EXTENSIONS)
    doc_type = "image"

    def extract(self, path: Path, limits: ExtractionLimits) -> Document:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ExtractionError(
                "Image support requires Pillow. Install with: pip install Pillow",
                reason="MISSING_DEPENDENCY") from exc

        try:
            with Image.open(str(path)) as image:
                image.verify()
            with Image.open(str(path)) as image:
                width, height = image.size
                fmt = image.format or path.suffix.lstrip(".").upper()
        except Exception as exc:
            raise ExtractionError(f"Could not decode the image: {exc}", reason="CORRUPT") from exc

        document = self._new_document(path)
        # An image has no text layer by definition: all of its content must come from a
        # vision model, so it is marked for OCR rather than returned as empty text.
        document.pages.append(Page(number=1, label="image", blocks=[], has_text_layer=False,
                                  needs_ocr=True, width=float(width), height=float(height)))
        document.metadata = {"format": fmt, "width": width, "height": height}
        return document


# ---------------------------------------------------------------------------- registry

_EXTRACTORS: List[Type[BaseExtractor]] = [
    PdfExtractor, DocxExtractor, XlsxExtractor, PptxExtractor,
    HtmlExtractor, CsvExtractor, PlainTextExtractor, ImageExtractor,
]

_BY_EXTENSION: Dict[str, BaseExtractor] = {}
for _cls in _EXTRACTORS:
    _instance = _cls()
    for _ext in _cls.extensions:
        _BY_EXTENSION[_ext] = _instance

SUPPORTED_EXTENSIONS = frozenset(_BY_EXTENSION)

# Formats people commonly try that need an explicit, actionable message.
_KNOWN_UNSUPPORTED = {
    ".doc": "Legacy .doc is not supported. Re-save the file as .docx.",
    ".ppt": "Legacy .ppt is not supported. Re-save the file as .pptx.",
    ".xls": "Legacy .xls is not supported. Re-save the file as .xlsx.",
    ".pages": "Apple Pages files are not supported. Export to PDF or .docx.",
    ".epub": "EPUB is not supported yet. Convert to PDF.",
    ".rtf": "RTF is not supported yet. Re-save as .docx or .txt.",
}


def extract_document(path, limits: Optional[ExtractionLimits] = None) -> Document:
    """Read a file into a Document, or raise ExtractionError explaining why not."""
    limits = limits or ExtractionLimits()
    file_path = Path(str(path)).expanduser()

    if not file_path.exists():
        raise ExtractionError(f"File not found: {file_path}", reason="NOT_FOUND")
    if file_path.is_dir():
        raise ExtractionError(f"Path is a directory, not a file: {file_path}",
                              reason="NOT_A_FILE")

    size = file_path.stat().st_size
    if size == 0:
        raise ExtractionError(f"File is empty: {file_path.name}", reason="EMPTY")
    if size > limits.max_file_mb * 1024 * 1024:
        raise ExtractionError(
            f"{file_path.name} is {size / 1024 / 1024:.1f} MB, over the "
            f"{limits.max_file_mb} MB limit.", reason="TOO_LARGE")

    suffix = file_path.suffix.lower()
    extractor = _BY_EXTENSION.get(suffix)
    if extractor is None:
        if suffix in _KNOWN_UNSUPPORTED:
            raise ExtractionError(_KNOWN_UNSUPPORTED[suffix], reason="UNSUPPORTED_FORMAT")
        raise ExtractionError(
            f"Unsupported file type '{suffix or '(none)'}'. Supported: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}", reason="UNSUPPORTED_FORMAT")

    document = extractor.extract(file_path, limits)
    document.metadata.setdefault("size_bytes", size)
    logger.info("Extracted %s: %d page(s), %d chars, %d warning(s)",
                file_path.name, document.page_count, document.char_count,
                len(document.warnings))
    return document
