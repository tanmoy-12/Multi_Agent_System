"""Rearranging PDFs: merging, splitting, taking pages out.

The system could read a PDF and write a new one from markdown, but it could
not do the plainest thing anyone asks of a pile of PDFs -- put them together,
or pull a few pages out. Those are not language problems and no model should
be involved in them; PyMuPDF, which is already here for reading, does all of
it exactly.

Page numbers in and out of this tool are 1-based, because that is what is
printed on the page and what a person means by "pages 3 to 7".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..config import settings
from .base import BaseTool, tool_error

ACTIONS = ("merge", "split", "extract", "rotate", "info")

#: Most pages in a produced document, so a runaway range cannot fill a disk.
MAX_PAGES = 5_000


def _output_dir(arguments: Dict[str, Any]) -> Path:
    raw = arguments.get("output_dir") or getattr(
        settings, "TOOL_OUTPUT_DIR", "outputs/files")
    return Path(str(raw))


def _safe_stem(raw: str, fallback: str) -> str:
    stem = "".join(c for c in Path(str(raw or "")).stem
                   if c.isalnum() or c in " -_.()").strip()
    return (stem or fallback)[:80]


def parse_pages(spec: Any, page_count: int) -> List[int]:
    """A page selection as a list of 0-based indexes, in the order asked for.

    Accepts "1-3,7", "2", [1, 2, 5] and "all". Ranges are inclusive, which is
    what "pages 3 to 7" means to the person asking. An out-of-range page is an
    error rather than something quietly dropped: being handed a four-page
    document when you asked for pages 1-10 tells you nothing about what went
    wrong.
    """
    if spec is None or (isinstance(spec, str) and spec.strip().lower() in
                        ("", "all")):
        return list(range(page_count))

    wanted: List[int] = []
    if isinstance(spec, (list, tuple)):
        parts = [str(p) for p in spec]
    else:
        parts = [p for p in str(spec).replace(" ", "").split(",") if p]

    for part in parts:
        if "-" in part.lstrip("-"):
            lo_s, _, hi_s = part.partition("-")
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                raise ValueError(f"'{part}' is not a page range")
            if lo > hi:
                raise ValueError(f"'{part}' counts backwards")
            span = range(lo, hi + 1)
        else:
            try:
                span = [int(part)]
            except ValueError:
                raise ValueError(f"'{part}' is not a page number")
        for number in span:
            if number < 1 or number > page_count:
                raise ValueError(
                    f"page {number} does not exist; the document has "
                    f"{page_count} page" + ("s" if page_count != 1 else ""))
            wanted.append(number - 1)

    if not wanted:
        raise ValueError("no pages were selected")
    if len(wanted) > MAX_PAGES:
        raise ValueError(f"{len(wanted)} pages is over the {MAX_PAGES} limit")
    return wanted


class PdfToolkitTool(BaseTool):
    tool_id = "pdf_toolkit"
    name = "PDF Toolkit"
    description = (
        "Merges, splits, extracts pages from or rotates PDFs, and reports what "
        "is in one. Args: action (merge|split|extract|rotate|info), sources "
        "(paths) or source, pages ('1-3,7'), filename, output_dir. Page "
        "numbers are 1-based. Returns the path(s) written."
    )
    side_effects = ("writes_file",)

    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(ACTIONS),
                       "description": "What to do. Default 'info'."},
            "source": {"type": "string",
                       "description": "The PDF, for split/extract/rotate/info."},
            "sources": {"type": "array", "items": {"type": "string"},
                        "description": "The PDFs to merge, in order."},
            "pages": {"type": "string",
                      "description": "Pages, 1-based: '1-3,7' or 'all'."},
            "rotate": {"type": "integer",
                       "description": "Degrees clockwise: 90, 180 or 270."},
            "filename": {"type": "string",
                         "description": "Name for the written file."},
            "output_dir": {"type": "string",
                           "description": "Where to write. Defaults to "
                                          "TOOL_OUTPUT_DIR."},
        },
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        action = str(arguments.get("action") or "info").strip().lower()
        if action not in ACTIONS:
            return tool_error(
                f"'{action}' is not something this does. Actions: "
                + ", ".join(ACTIONS), "INPUT_ERROR")

        try:
            import pymupdf
        except ImportError as exc:  # pragma: no cover - PyMuPDF is a dependency
            return tool_error(f"PDF work needs PyMuPDF: {exc}",
                              "NOT_CONFIGURED")

        try:
            if action == "merge":
                return self._merge(pymupdf, arguments)
            return self._single(pymupdf, action, arguments)
        except _Refused as exc:
            return tool_error(str(exc), exc.error_type)
        except Exception as exc:  # noqa: BLE001
            return tool_error(f"{action} failed: {type(exc).__name__}: {exc}",
                              "EXECUTION_ERROR")

    # ---- one document in ------------------------------------------------

    @staticmethod
    def _open(pymupdf, raw: Any, label: str = "source"):
        value = str(raw or "").strip()
        if not value:
            raise _Refused(f"'{label}' is required", "INPUT_ERROR")
        path = Path(value)
        if not path.is_file():
            raise _Refused(f"no such file: {value}", "NOT_FOUND")
        try:
            document = pymupdf.open(path)
        except Exception as exc:  # noqa: BLE001
            raise _Refused(f"{path.name} is not a readable PDF: {exc}",
                           "INPUT_ERROR")
        if document.page_count == 0:
            document.close()
            raise _Refused(f"{path.name} has no pages", "INPUT_ERROR")
        return path, document

    def _single(self, pymupdf, action: str, arguments: Dict[str, Any]) -> Any:
        path, document = self._open(pymupdf, arguments.get("source"))
        try:
            if action == "info":
                meta = document.metadata or {}
                return {
                    "path": str(path),
                    "pages": document.page_count,
                    "title": meta.get("title") or "",
                    "author": meta.get("author") or "",
                    "encrypted": bool(document.is_encrypted),
                    "page_sizes": [
                        {"page": i + 1,
                         "width": round(document[i].rect.width, 1),
                         "height": round(document[i].rect.height, 1)}
                        for i in range(min(document.page_count, 20))],
                    "has_text": any(document[i].get_text().strip()
                                    for i in range(min(document.page_count, 5))),
                }

            try:
                pages = parse_pages(arguments.get("pages"), document.page_count)
            except ValueError as exc:
                raise _Refused(str(exc), "INPUT_ERROR")

            out_dir = _output_dir(arguments)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = _safe_stem(arguments.get("filename") or path.stem, "document")

            if action == "split":
                written = []
                for index in pages:
                    target = out_dir / f"{stem}_p{index + 1}.pdf"
                    with pymupdf.open() as piece:
                        piece.insert_pdf(document, from_page=index,
                                         to_page=index)
                        piece.save(str(target))
                    written.append({"path": str(target), "page": index + 1,
                                    "bytes": target.stat().st_size})
                return {"action": "split", "source": str(path),
                        "files": written, "file_count": len(written)}

            target = out_dir / f"{stem}_{action}.pdf"
            with pymupdf.open() as out:
                for index in pages:
                    out.insert_pdf(document, from_page=index, to_page=index)
                if action == "rotate":
                    turn = arguments.get("rotate", 90)
                    if turn not in (90, 180, 270, -90, -180, -270):
                        raise _Refused("'rotate' must be 90, 180 or 270",
                                       "INPUT_ERROR")
                    for page in out:
                        page.set_rotation((page.rotation + int(turn)) % 360)
                out.save(str(target))
            return {"action": action, "source": str(path),
                    "path": str(target), "pages": [i + 1 for i in pages],
                    "page_count": len(pages),
                    "bytes": target.stat().st_size}
        finally:
            document.close()

    # ---- several documents in -------------------------------------------

    def _merge(self, pymupdf, arguments: Dict[str, Any]) -> Any:
        raw = arguments.get("sources") or []
        if isinstance(raw, str):
            raw = [raw]
        if len(raw) < 2:
            raise _Refused("merging needs at least two files in 'sources'",
                           "INPUT_ERROR")

        out_dir = _output_dir(arguments)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = _safe_stem(arguments.get("filename"), "merged")
        target = out_dir / f"{stem}.pdf"

        merged_from: List[Dict[str, Any]] = []
        total = 0
        with pymupdf.open() as out:
            for item in raw:
                path, document = self._open(pymupdf, item, "sources")
                try:
                    if total + document.page_count > MAX_PAGES:
                        raise _Refused(
                            f"the merged document would be over {MAX_PAGES} "
                            f"pages", "INPUT_ERROR")
                    out.insert_pdf(document)
                    total += document.page_count
                    merged_from.append({"path": str(path),
                                        "pages": document.page_count})
                finally:
                    document.close()
            out.save(str(target))

        return {"action": "merge", "path": str(target),
                "absolute_path": str(target.resolve()),
                "page_count": total, "merged_from": merged_from,
                "bytes": target.stat().st_size}


class _Refused(Exception):
    """A request this tool will not carry out, with the reason the caller gets."""

    def __init__(self, message: str, error_type: str = "INPUT_ERROR"):
        super().__init__(message)
        self.error_type = error_type
