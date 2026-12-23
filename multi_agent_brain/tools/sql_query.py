# multi_agent_brain/tools/sql_query.py
"""Run SQL over CSV, JSON or a SQLite file.

The analysis agent profiles a dataset and computes statistics, which answers "what
does this data look like". It does not answer "which five regions had the highest
margin in Q3 among orders over 500", and neither does a language model reading a CSV
by eye. SQL answers that exactly and shows its working.

On stdlib ``sqlite3``, so nothing is installed for it. DuckDB would be nicer for
analytics but is a dependency, and this project pays for a dependency only when the
standard library genuinely cannot do the job.

Only read statements run. ``sqlite3``'s ``authorizer`` enforces that at the engine
level rather than by inspecting the query text: a blocklist of words is defeated by
a comment or a second statement, an authorizer is not.
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .base import BaseTool, tool_error

MAX_ROWS = 1000
TABULAR_SUFFIXES = {".csv", ".tsv", ".txt"}
JSON_SUFFIXES = {".json", ".jsonl", ".ndjson"}
SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}

#: Operations the authorizer permits. Everything else, including INSERT, UPDATE,
#: DELETE, DROP, ATTACH and PRAGMA, is denied by the engine.
_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def _authorizer(action, arg1, arg2, db_name, trigger):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _safe_table_name(path: Path, used: set) -> str:
    base = re.sub(r"\W+", "_", path.stem).strip("_").lower() or "data"
    if base[0].isdigit():
        base = f"t_{base}"
    name = base
    n = 2
    while name in used:
        name = f"{base}_{n}"
        n += 1
    used.add(name)
    return name


def table_name_for(path) -> str:
    """The table name one file is loaded as, when it is the only file.

    Public so a caller can write a query *before* running it, without copying the
    naming rule. A second file with the same stem gets a ``_2`` suffix, which only
    the tool knows about, so this answers for the single-file case.
    """
    return _safe_table_name(Path(path), set())


def loadable(path) -> bool:
    """Whether this file can be loaded as a table at all."""
    return Path(path).suffix.lower() in (TABULAR_SUFFIXES | JSON_SUFFIXES)


class SqlQueryTool(BaseTool):
    tool_id = "sql_query"
    name = "SQL Query"
    description = (
        "Runs a read-only SQL SELECT over CSV/TSV/JSON files or a SQLite database. "
        "Each file becomes a table named after it. Returns columns and rows. "
        "Use for filtering, joining, grouping and ranking that statistics cannot express."
    )

    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "A SELECT statement."},
            "files": {"type": "array",
                      "description": "Paths to CSV/TSV/JSON files to load as tables."},
            "database": {"type": "string",
                         "description": "Path to an existing SQLite database instead."},
            "limit": {"type": "integer",
                      "description": f"Maximum rows returned. Default 100, max {MAX_ROWS}."},
        },
        "required": ["query"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        query = str(arguments.get("query", "")).strip().rstrip(";")
        if not query:
            return tool_error("'query' must not be empty")

        files = arguments.get("files") or []
        if isinstance(files, str):
            files = [files]
        database = arguments.get("database")
        if not files and not database:
            return tool_error("give 'files' to load, or a 'database' to open")

        try:
            limit = int(arguments.get("limit") or 100)
        except (TypeError, ValueError):
            return tool_error("'limit' must be a whole number")
        limit = max(1, min(limit, MAX_ROWS))

        if database:
            source = Path(str(database))
            if not source.is_file():
                return tool_error(f"database not found: {database}", "NOT_FOUND")
            connection = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
            loaded: List[Dict[str, Any]] = [{"table": "(database)",
                                             "path": str(source), "rows": None}]
        else:
            connection = sqlite3.connect(":memory:")
            try:
                loaded = self._load_files(connection, files)
            except FileNotFoundError as exc:
                connection.close()
                return tool_error(str(exc), "NOT_FOUND")
            except ValueError as exc:
                connection.close()
                return tool_error(str(exc))

        try:
            connection.row_factory = sqlite3.Row
            # Set only after loading: the loader itself has to CREATE and INSERT.
            connection.set_authorizer(_authorizer)
            cursor = connection.execute(query)
            rows = cursor.fetchmany(limit)
            columns = [d[0] for d in (cursor.description or [])]
            more = cursor.fetchone() is not None
        except sqlite3.DatabaseError as exc:
            message = str(exc)
            if "not authorized" in message.lower():
                return tool_error(
                    "only read-only SELECT queries are allowed here", "BLOCKED",
                    query=query)
            return tool_error(f"SQL error: {message}", "EXECUTION_ERROR", query=query)
        finally:
            connection.close()

        return {
            "query": query,
            "columns": columns,
            "rows": [dict(r) for r in rows],
            "row_count": len(rows),
            "truncated": more,
            "tables": loaded,
        }

    @staticmethod
    def _load_files(connection: sqlite3.Connection,
                    files: List[str]) -> List[Dict[str, Any]]:
        used: set = set()
        loaded: List[Dict[str, Any]] = []
        for raw in files:
            path = Path(str(raw))
            if not path.is_file():
                raise FileNotFoundError(f"file not found: {raw}")
            suffix = path.suffix.lower()
            if suffix in TABULAR_SUFFIXES:
                header, records = _read_delimited(path)
            elif suffix in JSON_SUFFIXES:
                header, records = _read_json(path)
            elif suffix in SQLITE_SUFFIXES:
                raise ValueError(
                    f"{path.name} is a SQLite database; pass it as 'database', "
                    "not in 'files'")
            else:
                raise ValueError(
                    f"cannot load {path.name}: supported suffixes are "
                    f"{', '.join(sorted(TABULAR_SUFFIXES | JSON_SUFFIXES))}")

            if not header:
                raise ValueError(f"{path.name} has no columns")

            table = _safe_table_name(path, used)
            columns = ", ".join(f'"{c}"' for c in header)
            placeholders = ", ".join("?" * len(header))
            connection.execute(f'CREATE TABLE "{table}" ({columns})')
            connection.executemany(
                f'INSERT INTO "{table}" VALUES ({placeholders})', records)
            loaded.append({"table": table, "path": str(path),
                           "rows": len(records), "columns": header})
        connection.commit()
        return loaded


def _read_delimited(path: Path) -> Tuple[List[str], List[tuple]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
    reader = csv.reader(text.splitlines(), dialect)
    try:
        header = [h.strip() or f"col_{i}" for i, h in enumerate(next(reader))]
    except StopIteration:
        return [], []
    width = len(header)
    # Short rows are padded and long ones trimmed, so one ragged line cannot abort
    # the load; the analysis agent reports ragged rows the same way.
    records = [tuple((row + [None] * width)[:width]) for row in reader if row]
    return header, records


def _read_json(path: Path) -> Tuple[List[str], List[tuple]]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return [], []
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        items = parsed if isinstance(parsed, list) else [parsed]
    rows = [i for i in items if isinstance(i, dict)]
    if not rows:
        raise ValueError(f"{path.name} does not contain a list of JSON objects")
    header: List[str] = []
    for row in rows:
        for key in row:
            if key not in header:
                header.append(key)
    records = [
        tuple(
            json.dumps(row.get(k)) if isinstance(row.get(k), (dict, list))
            else row.get(k)
            for k in header
        )
        for row in rows
    ]
    return header, records
