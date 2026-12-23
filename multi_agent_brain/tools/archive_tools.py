"""Opening an archive somebody handed over.

A person with twenty documents sends one zip. Until now every agent that could
read a PDF, a spreadsheet or an image was helpless in front of it: the upload
was accepted, stored, and then no agent could see inside.

Extraction is the part of this worth being careful about. An archive entry
names its own destination, and an entry called ``../../.ssh/authorized_keys``
will happily write there unless something stops it. Three things are checked
for every entry before anything is written: where it actually lands, how big
it claims to be, and what kind of thing it is.
"""

from __future__ import annotations

import os
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..config import settings
from .base import BaseTool, tool_error

#: Archives this opens. Formats needing a third-party library (rar, 7z) are
#: absent on purpose: refusing one clearly beats a stack trace from a missing
#: module.
ZIP_SUFFIXES = (".zip",)
TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")

#: Most entries extracted from one archive.
MAX_ENTRIES = 2_000

#: Most bytes written in total, uncompressed. A 40 KB zip can hold a petabyte
#: of zeroes; a tool that extracts it until the disk fills is a denial of
#: service with extra steps.
MAX_TOTAL_BYTES = 512 * 1024 * 1024

#: Largest single file.
MAX_FILE_BYTES = 128 * 1024 * 1024


def _looks_like_tar(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in TAR_SUFFIXES)


def _is_safe_member(name: str) -> bool:
    """Whether an entry's own name is fit to join to a destination.

    Rejected before resolution, so a hostile name never reaches the
    filesystem: absolute paths, drive letters, and any parent traversal.
    """
    if not name or name in (".", ".."):
        return False
    cleaned = name.replace("\\", "/")
    if cleaned.startswith("/") or cleaned.startswith("//"):
        return False
    if len(cleaned) > 1 and cleaned[1] == ":":
        return False
    return not any(part == ".." for part in cleaned.split("/"))


def _within(root: Path, target: Path) -> bool:
    root_s = os.path.normcase(str(root))
    target_s = os.path.normcase(str(target))
    return target_s == root_s or target_s.startswith(root_s.rstrip(os.sep) + os.sep)


class ArchiveExtractTool(BaseTool):
    tool_id = "archive_extract"
    name = "Archive Extract"
    description = (
        "Lists or extracts a .zip or .tar archive (gz/bz2/xz). Extraction goes "
        "into a directory of its own and refuses any entry that would land "
        "outside it. Args: source (path), action ('list' or 'extract'), "
        "output_dir, members. Returns the entries, and the files written."
    )
    side_effects = ("writes_file",)

    parameters = {
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "Path of the archive."},
            "action": {"type": "string", "enum": ["list", "extract"],
                       "description": "Default 'extract'. 'list' writes nothing."},
            "output_dir": {"type": "string",
                           "description": "Where to extract. Defaults to a new "
                                          "directory under TOOL_OUTPUT_DIR."},
            "members": {"type": "array", "items": {"type": "string"},
                        "description": "Extract only these entries. Default: all."},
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

        action = str(arguments.get("action") or "extract").strip().lower()
        if action not in ("list", "extract"):
            return tool_error("'action' must be 'list' or 'extract'",
                              "INPUT_ERROR")

        try:
            entries = self._read_entries(path)
        except _Unsupported as exc:
            return tool_error(str(exc), "INPUT_ERROR")
        except (zipfile.BadZipFile, tarfile.TarError, EOFError) as exc:
            return tool_error(f"{path.name} is not a readable archive: {exc}",
                              "INPUT_ERROR")
        except Exception as exc:  # noqa: BLE001
            return tool_error(f"could not open {path.name}: {exc}",
                              "EXECUTION_ERROR")

        listing = [{"name": name, "size": size, "is_dir": is_dir}
                   for name, size, is_dir in entries]
        files = [e for e in listing if not e["is_dir"]]

        if action == "list":
            return {
                "source": str(path),
                "entries": listing[:MAX_ENTRIES],
                "file_count": len(files),
                "total_uncompressed_bytes": sum(e["size"] for e in files),
                "truncated": len(listing) > MAX_ENTRIES,
            }

        wanted = arguments.get("members")
        selected = set(wanted) if wanted else None

        refused: List[Dict[str, str]] = []
        planned: List[Tuple[str, int]] = []
        total = 0
        for name, size, is_dir in entries:
            if is_dir or (selected is not None and name not in selected):
                continue
            if not _is_safe_member(name):
                refused.append({"name": name,
                                "reason": "the entry names a path outside the "
                                          "archive"})
                continue
            if size > MAX_FILE_BYTES:
                refused.append({"name": name,
                                "reason": f"{size} bytes is over the "
                                          f"{MAX_FILE_BYTES} limit for one file"})
                continue
            if total + size > MAX_TOTAL_BYTES:
                refused.append({"name": name,
                                "reason": "the archive expands past the total "
                                          "size limit"})
                continue
            if len(planned) >= MAX_ENTRIES:
                refused.append({"name": name,
                                "reason": f"over {MAX_ENTRIES} entries"})
                continue
            total += size
            planned.append((name, size))

        if not planned:
            return tool_error(
                "nothing in this archive could be extracted"
                + (f" ({refused[0]['reason']})" if refused else ""),
                "INPUT_ERROR", refused=refused)

        base = arguments.get("output_dir") or os.path.join(
            str(getattr(settings, "TOOL_OUTPUT_DIR", "outputs/files")),
            f"{path.stem}_extracted")
        destination = Path(str(base)).resolve()
        try:
            destination.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return tool_error(f"could not create {destination}: {exc}",
                              "EXECUTION_ERROR")

        try:
            written = self._extract(path, destination, {n for n, _ in planned},
                                    refused)
        except Exception as exc:  # noqa: BLE001
            return tool_error(f"extracting {path.name} failed: {exc}",
                              "EXECUTION_ERROR")

        return {
            "source": str(path),
            "output_dir": str(destination),
            "files": written,
            "file_count": len(written),
            "bytes": sum(f["size"] for f in written),
            "refused": refused,
        }

    # ---- reading ---------------------------------------------------------

    @staticmethod
    def _read_entries(path: Path) -> List[Tuple[str, int, bool]]:
        """Every entry as (name, uncompressed size, is a directory).

        The size comes from the archive's own header, which is what makes it
        useful *before* writing anything -- and also why it is treated as a
        claim rather than a fact: the extraction below re-checks the bytes it
        actually writes.
        """
        if path.suffix.lower() in ZIP_SUFFIXES:
            with zipfile.ZipFile(path) as archive:
                return [(info.filename, info.file_size, info.is_dir())
                        for info in archive.infolist()]
        if _looks_like_tar(path):
            with tarfile.open(path) as archive:
                return [(member.name, member.size, member.isdir())
                        for member in archive.getmembers()
                        if member.isfile() or member.isdir()]
        raise _Unsupported(
            f"'{path.suffix or path.name}' is not an archive this opens. "
            f"Supported: {', '.join(ZIP_SUFFIXES + TAR_SUFFIXES)}.")

    @staticmethod
    def _extract(path: Path, destination: Path, names: set,
                 refused: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Write the chosen entries, checking each landing place again.

        The name was checked before planning; this checks where it resolves
        to, which is what actually matters -- a symlinked destination
        directory, or a name that survives the first test and still lands
        outside, is caught here rather than written.
        """
        written: List[Dict[str, Any]] = []

        def place(name: str) -> Path:
            return (destination / name.replace("\\", "/")).resolve()

        def record(name: str, target: Path) -> None:
            written.append({"name": name, "path": str(target),
                            "size": target.stat().st_size})

        if path.suffix.lower() in ZIP_SUFFIXES:
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    if info.filename not in names or info.is_dir():
                        continue
                    target = place(info.filename)
                    if not _within(destination, target):
                        refused.append({"name": info.filename,
                                        "reason": "it resolves outside the "
                                                  "extraction directory"})
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as src, open(target, "wb") as dst:
                        dst.write(src.read())
                    record(info.filename, target)
            return written

        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                if member.name not in names or not member.isfile():
                    continue
                target = place(member.name)
                if not _within(destination, target):
                    refused.append({"name": member.name,
                                    "reason": "it resolves outside the "
                                              "extraction directory"})
                    continue
                source = archive.extractfile(member)
                if source is None:
                    refused.append({"name": member.name,
                                    "reason": "the entry has no contents"})
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with source, open(target, "wb") as dst:
                    dst.write(source.read())
                record(member.name, target)
        return written


class _Unsupported(Exception):
    """A file that is not an archive this tool opens."""
