# multi_agent_brain/tools/document_export.py
"""Turn markdown into a file a person can open: PDF, DOCX, XLSX, HTML, MD or TXT.

The system could not do this at all. A goal ending "...prepare a documentation on it
& save it in my pc in pdf format" ran to completion and produced no document, because
nothing in the project could write one; the writing agent emits ``document.md`` and
that was the end of it.

No new dependency was added for this. PyMuPDF is already required for reading PDFs
and can write them; python-docx is already required for reading .docx and can write
them; openpyxl is already required for reading .xlsx and can write them.
``requirements.txt`` explicitly declines reportlab ("report export belongs to the
writing agent"), and that decision is kept.

The five formats a person actually asks for are PDF, Word, Excel, Markdown and
plain text. HTML is here because it costs nothing on top of the markdown parser.
"""
from __future__ import annotations

import html as html_escape
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

from ..config import settings
from ._markdown import Block, first_heading, parse
from .base import BaseTool, tool_error

FORMATS = ("pdf", "docx", "xlsx", "html", "md", "txt")

#: Excel caps a sheet name at 31 characters and forbids these outright.
_SHEET_FORBIDDEN = set("[]:*?/\\")
_SHEET_LIMIT = 31
#: Widest a generated column gets. Long prose in a cell should wrap, not push the
#: next column off the screen.
_MAX_COL_WIDTH = 60

#: What a character becomes in a PDF.
#:
#: PyMuPDF's built-in fonts are Latin-1 only, and a character outside that set
#: is silently replaced -- not flagged, not dropped, but rendered as a middle
#: dot. A research document is full of them, so the exported PDF came out
#: reading "Ellipsis. em-dash.en-dash.curly .quotes." where the markdown said
#: something perfectly ordinary. Transliterating is the honest repair: the
#: alternative is embedding a Unicode font from the host, which would make the
#: output depend on which machine wrote it.
_PDF_SUBSTITUTIONS = {
    "\u2026": "...", "\u2014": " - ", "\u2013": "-", "\u2012": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"', "\u2032": "'",
    "\u2022": "-", "\u2023": "-", "\u25cf": "-", "\u25aa": "-", "\u00b7": "-",
    "\u2190": "<-", "\u2192": "->", "\u2194": "<->", "\u21d2": "=>",
    "\u2248": "~", "\u2264": "<=", "\u2265": ">=", "\u2260": "!=",
    "\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u200b": "",
    "\u20ac": "EUR ", "\u2122": "(TM)", "\u2117": "(P)",
    "\u00bd": "1/2", "\u00bc": "1/4", "\u00be": "3/4",
}

# A4 in points, with margins wide enough to read.
_PAGE_W, _PAGE_H = 595.0, 842.0
_MARGIN = 56.0
_BODY_SIZE = 10.5
_LEADING = 1.45
_HEADING_SIZES = {1: 18.0, 2: 14.0, 3: 12.0, 4: 11.0, 5: 11.0, 6: 11.0}


class DocumentExportTool(BaseTool):
    tool_id = "document_export"
    name = "Document Export"
    description = (
        "Writes markdown out as a PDF, DOCX, XLSX, HTML, Markdown or TXT file. "
        "XLSX puts each table on its own sheet with real numbers in the cells. "
        "Args: content (markdown), format, filename. Returns the path written."
    )
    side_effects = ("writes_file",)

    parameters = {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The markdown to export."},
            "format": {"type": "string", "enum": list(FORMATS),
                       "description": "Output format. Default pdf."},
            "filename": {"type": "string",
                         "description": "File name or path. The extension is "
                                        "corrected to match the format."},
            "title": {"type": "string",
                      "description": "Document title. Defaults to the first heading."},
            "output_dir": {"type": "string",
                           "description": "Directory to write into. Defaults to "
                                          "WRITING_OUTPUT_DIR."},
        },
        "required": ["content"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        content = arguments.get("content")
        if not isinstance(content, str) or not content.strip():
            return tool_error("'content' must be non-empty markdown text")

        fmt = str(arguments.get("format") or "pdf").lower().lstrip(".")
        if fmt == "markdown":
            fmt = "md"
        if fmt not in FORMATS:
            return tool_error(
                f"format must be one of {', '.join(FORMATS)}; got {fmt!r}")

        blocks = parse(content)
        title = (arguments.get("title") or first_heading(blocks)
                 or "Document").strip()

        target = self._target_path(arguments, title, fmt)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return tool_error(f"cannot create {target.parent}: {exc}",
                              "EXECUTION_ERROR")

        writers = {
            "pdf": self._write_pdf, "docx": self._write_docx,
            "xlsx": self._write_xlsx,
            "html": self._write_html, "md": self._write_md, "txt": self._write_txt,
        }
        try:
            pages = writers[fmt](blocks, title, content, target)
        except ImportError as exc:
            return tool_error(
                f"{fmt} export needs a library that is not installed: {exc}",
                "NOT_CONFIGURED")
        except Exception as exc:
            return tool_error(f"writing {fmt} failed: {type(exc).__name__}: {exc}",
                              "EXECUTION_ERROR")

        return {
            "path": str(target),
            "absolute_path": str(target.resolve()),
            "format": fmt,
            "title": title,
            "bytes": target.stat().st_size if target.exists() else 0,
            "pages": pages,
            "blocks": len(blocks),
        }

    # ---- where it goes ---------------------------------------------------

    @staticmethod
    def _target_path(arguments: Dict[str, Any], title: str, fmt: str) -> Path:
        raw = str(arguments.get("filename") or "").strip()
        if not raw:
            safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)
            raw = (safe.strip() or "document").replace(" ", "_")[:60]

        candidate = Path(raw)
        if candidate.suffix.lower().lstrip(".") != fmt:
            candidate = candidate.with_suffix(f".{fmt}")

        if candidate.is_absolute():
            return candidate
        base = Path(str(arguments.get("output_dir")
                        or getattr(settings, "WRITING_OUTPUT_DIR", "outputs/documents")))
        return base / candidate

    # ---- renderers -------------------------------------------------------

    @staticmethod
    def _write_pdf(blocks: List[Block], title: str, _raw: str, target: Path) -> int:
        import pymupdf

        doc = pymupdf.open()
        state = {"page": doc.new_page(width=_PAGE_W, height=_PAGE_H), "y": _MARGIN}

        def new_page() -> None:
            state["page"] = doc.new_page(width=_PAGE_W, height=_PAGE_H)
            state["y"] = _MARGIN

        def write(text: str, size: float, font: str, indent: float = 0.0) -> None:
            """One wrapped, paginated run of text.

            Transliterated once, here, so the width it is measured at and the
            string that is drawn are the same one.
            """
            text = _pdf_text(text)
            width = _PAGE_W - 2 * _MARGIN - indent
            for line in _wrap(text, size, font, width, pymupdf):
                if state["y"] + size * _LEADING > _PAGE_H - _MARGIN:
                    new_page()
                state["page"].insert_text(
                    (_MARGIN + indent, state["y"] + size), line,
                    fontsize=size, fontname=font)
                state["y"] += size * _LEADING

        def gap(points: float) -> None:
            state["y"] = min(state["y"] + points, _PAGE_H - _MARGIN)

        def write_code(text: str) -> None:
            """A code block, with its whitespace intact.

            ``write`` wraps on ``str.split()``, which collapses every run of
            spaces -- so a Python block came out with no indentation at all,
            which for Python is not a cosmetic loss: the code no longer means
            what it meant. Code is laid out character by character in a
            monospace font instead, long lines are cut at the margin and
            continued with a hanging indent, and the block sits on a light
            background so it reads as code.
            """
            size = _BODY_SIZE - 1.5
            pad = 4.0
            left = _MARGIN + 6
            width = _PAGE_W - 2 * _MARGIN - 12
            char_w = pymupdf.get_text_length("M", fontname="cour", fontsize=size)
            per_line = max(20, int((width - 2 * pad) / max(char_w, 0.1)))
            step = size * _LEADING

            lines: List[str] = []
            for raw in _pdf_text(text).replace("\t", "    ").split("\n"):
                if len(raw) <= per_line:
                    lines.append(raw)
                    continue
                indent = len(raw) - len(raw.lstrip(" "))
                hang = " " * min(indent + 4, per_line // 2)
                lines.append(raw[:per_line])
                rest = raw[per_line:]
                room = per_line - len(hang)
                while rest:
                    lines.append(hang + rest[:room])
                    rest = rest[room:]

            gap(2)
            for line in lines or [""]:
                if state["y"] + step + pad > _PAGE_H - _MARGIN:
                    new_page()
                top = state["y"]
                state["page"].draw_rect(
                    pymupdf.Rect(left, top, left + width, top + step),
                    color=None, fill=(0.95, 0.95, 0.96), width=0)
                state["page"].insert_text((left + pad, top + size), line,
                                          fontsize=size, fontname="cour")
                state["y"] += step
            gap(2)

        def draw_table(block: Block) -> None:
            """A table as a grid, not as "a  |  b" text.

            Columns are measured and aligned, and the rules are drawn. Two
            things turn on this. The page reads as a document rather than as a
            paste of a spreadsheet, which is the whole point of asking for a
            PDF. And the table can be found again: PyMuPDF locates a table by
            its ruling lines, so a table written as run-together text is one
            this system can produce but not read back, and the analysis agent
            now reads tables out of PDFs.
            """
            header = [_pdf_text(str(c)) for c in block.header]
            rows = [[_pdf_text(str(c)) for c in r] for r in block.rows]
            columns = max([len(header)] + [len(r) for r in rows] or [0])
            if not columns:
                return
            header += [""] * (columns - len(header))
            for row in rows:
                row += [""] * (columns - len(row))

            pad = 5.0
            available = _PAGE_W - 2 * _MARGIN
            size = _BODY_SIZE

            # Natural width of each column, then shrunk proportionally if the
            # table is wider than the page. Text that still does not fit wraps.
            # Each cell is measured in the font it is actually drawn in. The
            # header is bold and so is wider than the same word in the body
            # font; measuring it as regular makes the column a few points too
            # narrow, and "region" comes out wrapped as "regio/n".
            natural = []
            for index in range(columns):
                cells = [(header[index], "hebo")]
                cells += [(row[index], "helv") for row in rows]
                natural.append(max(
                    (pymupdf.get_text_length(str(cell), fontname=font,
                                             fontsize=size)
                     for cell, font in cells), default=0.0) + 2 * pad)
            total = sum(natural) or 1.0
            if total > available:
                # Proportional scaling alone squeezes a short column until its
                # own heading breaks apart: a "Task"/"Agent"/"Work"/"Status"
                # table beside one long description came out reading "Tas/k"
                # and "Statu/s". A column is never taken below the width of the
                # longest single word in it, since that word cannot wrap; the
                # slack is found in the columns that hold prose.
                floors = []
                for index in range(columns):
                    cells = [(header[index], "hebo")]
                    cells += [(row[index], "helv") for row in rows]
                    longest = 0.0
                    for cell, font in cells:
                        for word in str(cell).split():
                            longest = max(longest, pymupdf.get_text_length(
                                word, fontname=font, fontsize=size))
                    floors.append(min(longest + 2 * pad, available / columns))
                scale = available / total
                widths = [max(w * scale, floors[i])
                          for i, w in enumerate(natural)]
                # Holding those floors can push the total back over the page.
                # Take it back from the widest column, which is the one with
                # room to wrap.
                over = sum(widths) - available
                while over > 0.5:
                    widest = max(range(columns), key=lambda i: widths[i] - floors[i])
                    give = min(over, widths[widest] - floors[widest])
                    if give <= 0:
                        break
                    widths[widest] -= give
                    over -= give
            else:
                widths = natural
            edges = [_MARGIN]
            for width in widths:
                edges.append(edges[-1] + width)

            def row_lines(cells: List[str], font: str) -> List[List[str]]:
                return [_wrap(str(cell), size, font, widths[i] - 2 * pad, pymupdf)
                        for i, cell in enumerate(cells)]

            def draw_row(cells: List[str], font: str) -> None:
                lines = row_lines(cells, font)
                height = max(len(c) for c in lines) * size * _LEADING + pad
                if state["y"] + height > _PAGE_H - _MARGIN:
                    new_page()
                    if header_drawn["done"]:
                        # A table running onto a second page keeps its header,
                        # or the figures underneath lose their meaning.
                        draw_row(header, "hebo")
                top = state["y"]
                for index, cell_lines in enumerate(lines):
                    y = top + size
                    for line in cell_lines:
                        state["page"].insert_text(
                            (edges[index] + pad, y), line,
                            fontsize=size, fontname=font)
                        y += size * _LEADING
                bottom = top + height
                state["page"].draw_line(
                    (edges[0], bottom), (edges[-1], bottom),
                    color=(0.78, 0.78, 0.78), width=0.4)
                for edge in edges:
                    state["page"].draw_line((edge, top), (edge, bottom),
                                            color=(0.78, 0.78, 0.78), width=0.4)
                state["y"] = bottom

            header_drawn = {"done": False}
            if any(cell.strip() for cell in header):
                top = state["y"]
                state["page"].draw_line((edges[0], top), (edges[-1], top),
                                        color=(0.78, 0.78, 0.78), width=0.4)
                draw_row(header, "hebo")
                header_drawn["done"] = True
            elif rows:
                top = state["y"]
                state["page"].draw_line((edges[0], top), (edges[-1], top),
                                        color=(0.78, 0.78, 0.78), width=0.4)
            for row in rows:
                draw_row(row, "helv")

        doc.set_metadata({"title": _pdf_text(title),
                          "producer": "multi_agent_brain"})

        for block in blocks:
            if block.kind == "heading":
                gap(6)
                write(block.text, _HEADING_SIZES.get(block.level, 11.0), "hebo")
                gap(3)
            elif block.kind == "paragraph":
                write(block.text, _BODY_SIZE, "helv")
                gap(5)
            elif block.kind in ("bullets", "ordered"):
                for n, item in enumerate(block.items, 1):
                    marker = f"{n}." if block.kind == "ordered" else "\u2022"
                    write(f"{marker}  {item}", _BODY_SIZE, "helv", indent=12)
                gap(5)
            elif block.kind == "code":
                write_code(block.text)
                gap(6)
            elif block.kind == "quote":
                write(block.text, _BODY_SIZE, "heit", indent=16)
                gap(5)
            elif block.kind == "table":
                draw_table(block)
                gap(6)
            elif block.kind == "rule":
                gap(4)
                y = state["y"]
                if y < _PAGE_H - _MARGIN:
                    state["page"].draw_line((_MARGIN, y), (_PAGE_W - _MARGIN, y),
                                            color=(0.7, 0.7, 0.7), width=0.5)
                gap(8)

        doc.save(str(target), garbage=3, deflate=True)
        pages = doc.page_count
        doc.close()
        return pages

    @staticmethod
    def _write_docx(blocks: List[Block], title: str, _raw: str, target: Path) -> int:
        from docx import Document

        document = Document()
        document.core_properties.title = title

        for block in blocks:
            if block.kind == "heading":
                document.add_heading(block.text, level=min(block.level, 9))
            elif block.kind == "paragraph":
                document.add_paragraph(block.text)
            elif block.kind == "bullets":
                for item in block.items:
                    document.add_paragraph(item, style="List Bullet")
            elif block.kind == "ordered":
                for item in block.items:
                    document.add_paragraph(item, style="List Number")
            elif block.kind == "code":
                paragraph = document.add_paragraph()
                run = paragraph.add_run(block.text)
                run.font.name = "Consolas"
            elif block.kind == "quote":
                document.add_paragraph(block.text, style="Intense Quote")
            elif block.kind == "table":
                columns = max(len(block.header),
                              max((len(r) for r in block.rows), default=0)) or 1
                table = document.add_table(rows=0, cols=columns)
                table.style = "Light Grid Accent 1"
                if block.header:
                    cells = table.add_row().cells
                    for index, text in enumerate(block.header[:columns]):
                        cells[index].text = text
                for row in block.rows:
                    cells = table.add_row().cells
                    for index, text in enumerate(row[:columns]):
                        cells[index].text = text
            elif block.kind == "rule":
                document.add_paragraph("\u2500" * 40)

        document.save(str(target))
        return 0

    @staticmethod
    def _write_html(blocks: List[Block], title: str, _raw: str, target: Path) -> int:
        esc = html_escape.escape
        parts: List[str] = [
            "<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
            f"<title>{esc(title)}</title>",
            "<style>body{max-width:46rem;margin:3rem auto;padding:0 1.25rem;"
            "font:16px/1.65 -apple-system,Segoe UI,Roboto,sans-serif;color:#1a1a1a}"
            "h1,h2,h3{line-height:1.3;margin:1.8rem 0 .6rem}"
            "code,pre{font-family:Consolas,monospace;font-size:.9em}"
            "pre{background:#f5f5f5;padding:.9rem;border-radius:6px;overflow-x:auto}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0}"
            "th,td{border:1px solid #ddd;padding:.45rem .65rem;text-align:left}"
            "th{background:#fafafa}blockquote{border-left:3px solid #ddd;"
            "margin:0;padding-left:1rem;color:#555}</style></head><body>",
        ]
        for block in blocks:
            if block.kind == "heading":
                level = min(block.level, 6)
                parts.append(f"<h{level}>{esc(block.text)}</h{level}>")
            elif block.kind == "paragraph":
                parts.append(f"<p>{esc(block.text)}</p>")
            elif block.kind in ("bullets", "ordered"):
                tag = "ol" if block.kind == "ordered" else "ul"
                items = "".join(f"<li>{esc(i)}</li>" for i in block.items)
                parts.append(f"<{tag}>{items}</{tag}>")
            elif block.kind == "code":
                parts.append(f"<pre><code>{esc(block.text)}</code></pre>")
            elif block.kind == "quote":
                parts.append(f"<blockquote>{esc(block.text)}</blockquote>")
            elif block.kind == "table":
                head = "".join(f"<th>{esc(h)}</th>" for h in block.header)
                body = "".join(
                    "<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>"
                    for row in block.rows)
                parts.append(f"<table><thead><tr>{head}</tr></thead>"
                             f"<tbody>{body}</tbody></table>")
            elif block.kind == "rule":
                parts.append("<hr>")
        parts.append("</body></html>")
        target.write_text("\n".join(parts), encoding="utf-8")
        return 0

    # ---- Excel -----------------------------------------------------------

    @staticmethod
    def _sheet_name(raw: str, used: set) -> str:
        """A sheet name Excel will accept, unique within the workbook."""
        cleaned = "".join(" " if ch in _SHEET_FORBIDDEN else ch
                          for ch in str(raw or "").strip())
        cleaned = " ".join(cleaned.split())[:_SHEET_LIMIT].strip("' ")
        candidate = cleaned or "Table"
        suffix = 2
        while candidate.lower() in used:
            # Truncate rather than overflow: " (2)" has to fit inside the 31.
            tail = f" ({suffix})"
            candidate = (cleaned or "Table")[:_SHEET_LIMIT - len(tail)] + tail
            suffix += 1
        used.add(candidate.lower())
        return candidate

    @staticmethod
    def _cell_value(text: str):
        """A number where the text is a number, otherwise the text.

        An Excel export whose figures are text is useless for the one thing Excel
        is for: the cells will not sum, sort or chart. Thousands separators and a
        trailing percent are handled because that is how a report writes a figure;
        a percent becomes its fraction, which is what Excel's own percent format
        means by 12%.
        """
        raw = ("" if text is None else str(text)).strip()
        if not raw:
            return ""
        token = raw.replace(",", "").replace("\u2212", "-")
        percent = token.endswith("%")
        if percent:
            token = token[:-1].strip()
        if token.startswith("$") or token.startswith("\u20ac") or token.startswith("\u00a3"):
            token = token[1:].strip()
        try:
            number = float(token)
        except ValueError:
            return raw
        if percent:
            return number / 100.0
        # An integer stays an integer, so "40" is not shown as 40.0.
        return int(number) if number.is_integer() and abs(number) < 2**53 else number

    @classmethod
    def _write_xlsx(cls, blocks: List[Block], title: str, _raw: str,
                    target: Path) -> int:
        """Each markdown table on its own sheet, with the prose kept beside them.

        Excel is for tables, so the tables are the point: they are written as real
        cells with real numbers. But a document is more than its tables, and an
        export that silently dropped every heading and paragraph would lose the
        part that says what the numbers mean -- so the narrative goes on a first
        sheet rather than nowhere.

        Sheets are named after the heading each table sits under, which is what
        makes a multi-table workbook navigable.
        """
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font
        from openpyxl.utils import get_column_letter

        workbook = Workbook()
        used_names: set = set()

        narrative = workbook.active
        narrative.title = cls._sheet_name(title or "Document", used_names)

        tables: List[tuple] = []          # (sheet name source, Block)
        heading = title
        row = 1
        for block in blocks:
            if block.kind == "heading":
                heading = block.text or heading
                cell = narrative.cell(row=row, column=1, value=block.text)
                cell.font = Font(bold=True,
                                 size=13 if block.level <= 1 else 11)
                row += 2
            elif block.kind == "paragraph":
                narrative.cell(row=row, column=1, value=block.text)
                row += 2
            elif block.kind in ("bullets", "ordered"):
                for index, item in enumerate(block.items, start=1):
                    marker = f"{index}." if block.kind == "ordered" else "\u2022"
                    narrative.cell(row=row, column=1, value=f"{marker} {item}")
                    row += 1
                row += 1
            elif block.kind == "quote":
                cell = narrative.cell(row=row, column=1, value=block.text)
                cell.font = Font(italic=True)
                row += 2
            elif block.kind == "code":
                for line in block.text.splitlines():
                    cell = narrative.cell(row=row, column=1, value=line)
                    cell.font = Font(name="Consolas", size=9)
                    row += 1
                row += 1
            elif block.kind == "table":
                tables.append((heading, block))
                # A pointer, so a reader of the narrative knows where the table went.
                narrative.cell(row=row, column=1,
                               value=f"[table: see sheet \u201c{heading}\u201d]")
                row += 2

        narrative.column_dimensions["A"].width = _MAX_COL_WIDTH
        for merged in narrative["A"]:
            merged.alignment = Alignment(vertical="top", wrap_text=True)

        for source_heading, block in tables:
            sheet = workbook.create_sheet(cls._sheet_name(source_heading, used_names))
            widths: Dict[int, int] = {}

            for column, header in enumerate(block.header, start=1):
                cell = sheet.cell(row=1, column=column, value=header)
                cell.font = Font(bold=True)
                widths[column] = len(str(header))
            for row_index, data_row in enumerate(block.rows, start=2):
                for column, value in enumerate(data_row, start=1):
                    converted = cls._cell_value(value)
                    sheet.cell(row=row_index, column=column, value=converted)
                    widths[column] = max(widths.get(column, 0),
                                         len(str(value or "")))
            for column, width in widths.items():
                sheet.column_dimensions[get_column_letter(column)].width = \
                    min(max(width + 2, 9), _MAX_COL_WIDTH)
            if block.header:
                # The header stays visible while scrolling, which is the single
                # most useful thing to do to a sheet of numbers.
                sheet.freeze_panes = "A2"
                sheet.auto_filter.ref = (
                    f"A1:{get_column_letter(len(block.header))}"
                    f"{len(block.rows) + 1}")

        workbook.save(str(target))
        return len(workbook.worksheets)

    @staticmethod
    def _write_md(_blocks: List[Block], _title: str, raw: str, target: Path) -> int:
        target.write_text(raw, encoding="utf-8")
        return 0

    @staticmethod
    def _write_txt(blocks: List[Block], title: str, _raw: str, target: Path) -> int:
        lines: List[str] = [title, "=" * len(title), ""]
        for block in blocks:
            if block.kind == "heading":
                lines += [block.text, "-" * len(block.text), ""]
            elif block.kind == "paragraph":
                lines += [block.text, ""]
            elif block.kind in ("bullets", "ordered"):
                for n, item in enumerate(block.items, 1):
                    marker = f"{n}." if block.kind == "ordered" else "*"
                    lines.append(f"  {marker} {item}")
                lines.append("")
            elif block.kind == "code":
                lines += [f"    {line}" for line in block.text.split("\n")] + [""]
            elif block.kind == "quote":
                lines += [f"  | {block.text}", ""]
            elif block.kind == "table":
                if block.header:
                    lines.append("  " + " | ".join(block.header))
                lines += ["  " + " | ".join(row) for row in block.rows] + [""]
            elif block.kind == "rule":
                lines += ["-" * 60, ""]
        target.write_text("\n".join(lines), encoding="utf-8")
        return 0


def _pdf_text(text: str) -> str:
    """``text`` reduced to what a built-in PDF font can actually draw.

    Known punctuation is replaced with its ASCII equivalent; anything else
    outside Latin-1 is decomposed (so an accented letter keeps its letter) and,
    failing that, becomes "?" rather than a character that looks like data.
    """
    if not text:
        return ""
    for bad, good in _PDF_SUBSTITUTIONS.items():
        if bad in text:
            text = text.replace(bad, good)
    try:
        text.encode("latin-1")
        return text
    except UnicodeEncodeError:
        pass
    out = []
    for char in text:
        try:
            char.encode("latin-1")
            out.append(char)
            continue
        except UnicodeEncodeError:
            pass
        folded = unicodedata.normalize("NFKD", char)
        kept = "".join(c for c in folded
                       if not unicodedata.combining(c) and _is_latin1(c))
        out.append(kept or "?")
    return "".join(out)


def _is_latin1(char: str) -> bool:
    try:
        char.encode("latin-1")
        return True
    except UnicodeEncodeError:
        return False


def _wrap(text: str, size: float, font: str, width: float, pymupdf) -> List[str]:
    """Break text into lines that fit ``width``, measured in the real font."""
    if not text:
        return [""]
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if pymupdf.get_text_length(trial, fontname=font, fontsize=size) <= width:
            current = trial
            continue
        if current:
            lines.append(current)
        # A single word longer than the line (a URL, say) is cut rather than
        # allowed to run off the page edge.
        while pymupdf.get_text_length(word, fontname=font, fontsize=size) > width:
            cut = max(1, int(len(word) * width /
                             max(pymupdf.get_text_length(word, fontname=font,
                                                         fontsize=size), 1)))
            lines.append(word[:cut])
            word = word[cut:]
        current = word
    if current:
        lines.append(current)
    return lines or [""]
