# multi_agent_brain/tools/file_search.py
"""Find files by name, and optionally by what is inside them.

Several tools here take a path, and until now an agent had to be told the path
exactly. A task that says "analyse the sales data" or "read the quarterly report"
dies on a guessed filename -- and a wrong guess is how the data analysis agent ended
up reporting "No dataset was provided" on a run where the file was sitting in the
workspace all along.

Searching is confined to a root directory, and the root is resolved before use, so a
pattern cannot climb out of it with ``..``. Hidden directories and the usual heavy
ones are skipped; a search that walks ``venv`` returns ten thousand irrelevant hits
and takes a minute doing it.
"""
from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path
from typing import Any, Dict, List

from .base import BaseTool, tool_error

MAX_RESULTS = 200
MAX_SCAN_BYTES = 2_000_000

#: Never descended into. Searching these is always a mistake and always slow.
_SKIP_DIRS = {
    "venv", ".venv", "env", "__pycache__", ".git", "node_modules", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "site-packages", ".idea", ".vscode", "dist",
    "build", ".tox",
}

#: Extensions worth opening when 'contains' is given.
_TEXTUAL = {
    ".py", ".txt", ".md", ".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".yaml",
    ".yml", ".toml", ".ini", ".cfg", ".html", ".htm", ".css", ".js", ".ts", ".sql",
    ".log", ".xml", ".rst", ".env", ".sh", ".bat", ".ps1",
}


class FileSearchTool(BaseTool):
    tool_id = "file_search"
    name = "File Search"
    description = (
        "Finds files under a directory by glob pattern, and optionally by a regular "
        "expression matched against their text. Returns paths with size and "
        "modified time, and matching lines when 'contains' is used."
    )

    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string",
                        "description": "Glob such as '*.csv' or 'report*'. Default '*'."},
            "root": {"type": "string",
                     "description": "Directory to search. Defaults to the project."},
            "contains": {"type": "string",
                         "description": "Regular expression to find inside text files."},
            "recursive": {"type": "boolean", "description": "Default true."},
            "limit": {"type": "integer",
                      "description": f"Maximum files returned. Default 50, max {MAX_RESULTS}."},
            "extensions": {"type": "array",
                           "description": "Restrict to these suffixes, e.g. ['.csv']."},
        },
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        pattern = str(arguments.get("pattern") or "*")
        recursive = arguments.get("recursive")
        recursive = True if recursive is None else bool(recursive)

        try:
            limit = int(arguments.get("limit") or 50)
        except (TypeError, ValueError):
            return tool_error("'limit' must be a whole number")
        limit = max(1, min(limit, MAX_RESULTS))

        root_arg = arguments.get("root")
        root = Path(str(root_arg)) if root_arg else Path.cwd()
        try:
            root = root.expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            return tool_error(f"directory not found: {root_arg or root}", "NOT_FOUND")
        if not root.is_dir():
            return tool_error(f"not a directory: {root}", "INPUT_ERROR")

        needle = arguments.get("contains")
        matcher = None
        if needle:
            try:
                matcher = re.compile(str(needle), re.IGNORECASE | re.MULTILINE)
            except re.error as exc:
                return tool_error(f"'contains' is not a valid regular expression: {exc}")

        wanted = {str(e).lower() if str(e).startswith(".") else f".{e}".lower()
                  for e in (arguments.get("extensions") or [])}

        results: List[Dict[str, Any]] = []
        scanned = 0
        truncated = False

        for directory, subdirs, filenames in os.walk(root):
            # Pruning in place is what stops os.walk descending; filtering a copy
            # would walk them anyway.
            subdirs[:] = [d for d in sorted(subdirs)
                          if d not in _SKIP_DIRS and not d.startswith(".")]
            if not recursive:
                subdirs[:] = []

            for filename in sorted(filenames):
                if not fnmatch.fnmatch(filename, pattern):
                    continue
                path = Path(directory) / filename
                if wanted and path.suffix.lower() not in wanted:
                    continue
                scanned += 1
                try:
                    stat = path.stat()
                except OSError:
                    continue

                entry: Dict[str, Any] = {
                    "path": str(path),
                    "relative_path": str(path.relative_to(root)),
                    "name": filename,
                    "size": stat.st_size,
                    "modified": _iso(stat.st_mtime),
                    "suffix": path.suffix.lower(),
                }

                if matcher is not None:
                    hits = self._matching_lines(path, matcher, stat.st_size)
                    if not hits:
                        continue
                    entry["matches"] = hits
                    entry["match_count"] = len(hits)

                results.append(entry)
                if len(results) >= limit:
                    truncated = True
                    break
            if truncated:
                break

        return {
            "root": str(root),
            "pattern": pattern,
            "contains": needle or None,
            "count": len(results),
            "files_considered": scanned,
            "truncated": truncated,
            "results": results,
        }

    @staticmethod
    def _matching_lines(path: Path, matcher: re.Pattern, size: int,
                        max_hits: int = 5) -> List[Dict[str, Any]]:
        if size > MAX_SCAN_BYTES or (path.suffix.lower() and
                                     path.suffix.lower() not in _TEXTUAL):
            return []
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        hits: List[Dict[str, Any]] = []
        for number, line in enumerate(text.splitlines(), 1):
            if matcher.search(line):
                hits.append({"line": number, "text": line.strip()[:200]})
                if len(hits) >= max_hits:
                    break
        return hits


def _iso(timestamp: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")
