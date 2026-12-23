"""Turning a table that exists into a table file somebody can use.

The system could already *read* tables from CSV, TSV, Excel, JSON, Parquet,
Word and PDF, and it could write a markdown table into a document. What it
could not do is the thing people ask for most often with data: take the table
out of whatever it arrived in and hand it back as a file.

"Pull the table out of this PDF and give me the spreadsheet" needed three
agents and produced none of it. It is one deterministic step, and nothing
about it should involve a language model.

The reader is the analysis agent's own loader, so every format that agent can
analyse is a format this can convert, and the type recovery that turns the
text in a Word cell back into a number happens here too.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import settings
from .base import BaseTool, tool_error

#: What a table can be written as.
FORMATS = ("csv", "tsv", "xlsx", "json", "jsonl", "md")

#: Most rows written to one file. A conversion that silently truncates is a
#: lie about the data, so this is reported rather than applied quietly.
_MAX_ROWS = 200_000


def _output_dir(arguments: Dict[str, Any]) -> Path:
    raw = arguments.get("output_dir") or getattr(
        settings, "TOOL_OUTPUT_DIR", "outputs/files")
    return Path(str(raw))


def _safe_stem(raw: str, fallback: str) -> str:
    name = Path(str(raw or "")).name
    stem = "".join(c for c in Path(name).stem
                   if c.isalnum() or c in " -_.()").strip()
    return (stem or fallback)[:80]


class TableConvertTool(BaseTool):
    tool_id = "table_convert"
    name = "Table Convert"
    description = (
        "Reads a table out of a CSV, TSV, Excel, JSON, Parquet, Word or PDF "
        "file and writes it as CSV, TSV, XLSX, JSON, JSONL or Markdown. "
        "Optionally selects columns, filters rows with a query, and sorts. "
        "Args: source (path), format, columns, query, sort_by, limit. "
        "Returns the path written, the row and column counts."
    )
    side_effects = ("writes_file",)

    parameters = {
        "type": "object",
        "properties": {
            "source": {"type": "string",
                       "description": "Path of the file holding the table."},
            "format": {"type": "string", "enum": list(FORMATS),
                       "description": "Output format. Default xlsx."},
            "table": {"type": "string",
                      "description": "Which table, when the source holds "
                                     "several (a sheet name, or 'file:p2_table_1'). "
                                     "Default: the first."},
            "columns": {"type": "array", "items": {"type": "string"},
                        "description": "Keep only these columns, in this order."},
            "query": {"type": "string",
                      "description": "pandas query() expression to filter rows, "
                                     "e.g. \"region == 'North' and units > 10\"."},
            "sort_by": {"type": "string",
                        "description": "Column to sort by. Prefix with '-' for "
                                       "descending."},
            "limit": {"type": "integer",
                      "description": "Keep at most this many rows."},
            "filename": {"type": "string",
                         "description": "Name for the written file."},
            "output_dir": {"type": "string",
                           "description": "Where to write. Defaults to "
                                          "TOOL_OUTPUT_DIR."},
        },
        "required": ["source"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        source = str(arguments.get("source") or "").strip()
        if not source:
            return tool_error("'source' is required", "INPUT_ERROR")
        path = Path(source)
        if not path.is_file():
            return tool_error(f"no such file: {source}", "NOT_FOUND")

        fmt = str(arguments.get("format") or "xlsx").strip().lower().lstrip(".")
        if fmt not in FORMATS:
            return tool_error(
                f"'{fmt}' is not a format this writes. Supported: "
                + ", ".join(FORMATS), "INPUT_ERROR")

        # Imported here, not at module scope: the loader pulls in pandas, and a
        # tool registry is built in places that should not pay for that.
        try:
            from ..agents.analysis.tabular import (TabularError, TabularLimits,
                                                   load_tables)
        except ImportError as exc:  # pragma: no cover - pandas is a dependency
            return tool_error(f"the table reader is unavailable: {exc}",
                              "NOT_CONFIGURED")

        try:
            tables = load_tables(path, TabularLimits(max_rows=_MAX_ROWS))
        except TabularError as exc:
            # The loader's refusals already say what to do instead -- which
            # agent reads a scan, why a prose document holds no table -- so
            # they are passed through rather than reworded into something
            # vaguer.
            return tool_error(str(exc), "INPUT_ERROR", reason=exc.reason)
        except Exception as exc:  # noqa: BLE001
            return tool_error(f"could not read {path.name}: {exc}",
                              "EXECUTION_ERROR")

        if not tables:
            return tool_error(f"{path.name} holds no table", "NOT_FOUND")

        wanted = str(arguments.get("table") or "").strip()
        if wanted:
            match = next((t for t in tables
                          if t.name == wanted or t.name.endswith(f":{wanted}")),
                         None)
            if match is None:
                return tool_error(
                    f"{path.name} has no table called '{wanted}'. It has: "
                    + ", ".join(t.name for t in tables), "NOT_FOUND")
            table = match
        else:
            table = tables[0]

        frame = table.data
        notes: List[str] = list(table.warnings)

        selected = arguments.get("columns")
        if selected:
            missing = [c for c in selected if c not in frame.columns]
            if missing:
                return tool_error(
                    f"no such column(s): {', '.join(missing)}. The table has: "
                    + ", ".join(str(c) for c in frame.columns), "INPUT_ERROR")
            frame = frame[list(selected)]

        query = str(arguments.get("query") or "").strip()
        if query:
            try:
                frame = frame.query(query)
            except Exception as exc:  # noqa: BLE001
                return tool_error(f"the filter did not run: {exc}",
                                  "INPUT_ERROR")

        sort_by = str(arguments.get("sort_by") or "").strip()
        if sort_by:
            descending = sort_by.startswith("-")
            column = sort_by.lstrip("-")
            if column not in frame.columns:
                return tool_error(f"cannot sort by '{column}': no such column",
                                  "INPUT_ERROR")
            frame = frame.sort_values(column, ascending=not descending)

        limit = arguments.get("limit")
        if isinstance(limit, int) and limit > 0 and len(frame) > limit:
            notes.append(f"kept the first {limit} of {len(frame)} rows")
            frame = frame.head(limit)

        if frame.empty:
            return tool_error(
                "nothing is left after the filter, so there is no file worth "
                "writing", "NOT_FOUND")

        stem = _safe_stem(arguments.get("filename") or table.name or path.stem,
                          "table")
        target = _output_dir(arguments) / f"{stem}.{fmt}"
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            self._write(frame, fmt, target)
        except ImportError as exc:
            return tool_error(f"writing {fmt} needs a library that is not "
                              f"installed: {exc}", "NOT_CONFIGURED")
        except Exception as exc:  # noqa: BLE001
            return tool_error(f"writing {fmt} failed: {type(exc).__name__}: "
                              f"{exc}", "EXECUTION_ERROR")

        return {
            "path": str(target),
            "absolute_path": str(target.resolve()),
            "format": fmt,
            "rows": int(len(frame)),
            "columns": [str(c) for c in frame.columns],
            "source_table": table.name,
            "tables_available": [t.name for t in tables],
            "bytes": target.stat().st_size if target.exists() else 0,
            "notes": notes,
        }

    @staticmethod
    def _write(frame, fmt: str, target: Path) -> None:
        if fmt == "csv":
            frame.to_csv(target, index=False)
        elif fmt == "tsv":
            frame.to_csv(target, index=False, sep="\t")
        elif fmt == "xlsx":
            frame.to_excel(target, index=False)
        elif fmt == "json":
            target.write_text(
                json.dumps(json.loads(frame.to_json(orient="records")),
                           indent=2, ensure_ascii=False),
                encoding="utf-8")
        elif fmt == "jsonl":
            frame.to_json(target, orient="records", lines=True)
        elif fmt == "md":
            target.write_text(frame.to_markdown(index=False) + "\n",
                              encoding="utf-8")
        else:  # pragma: no cover - guarded by the enum above
            raise ValueError(f"unsupported format: {fmt}")
