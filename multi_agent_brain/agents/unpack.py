"""Opening an archive before an agent tries to read it as a document.

People hand over a zip. Not because they are being awkward -- because that is
what a mail client produces when you attach eleven invoices, and what a browser
produces when you download a folder. Until now the analysis agent met
``invoices.zip`` and said it could not read that format, which was true and
useless.

This is the small piece of plumbing that sits in front of both file-reading
agents: any archive among the inputs is expanded, and the files inside it that
the agent can actually use take its place. An archive with nothing usable in it
stays in the list, so the agent's own refusal -- which says which formats it
reads -- is still the one the person sees.

The safety of the expansion is the ``archive_extract`` tool's business, not
this module's: a hostile entry name never reaches the filesystem, and this
only ever sees the paths that were written.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, List, Sequence, Tuple

#: Suffixes worth handing to the tool. ``.tar.gz`` and friends are matched on
#: the whole name rather than ``Path.suffix``, which only sees ``.gz``.
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2",
                    ".tar.xz", ".txz")


def is_archive(path: Any) -> bool:
    name = str(path or "").lower()
    return any(name.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


def _usable(path: str, extensions: Sequence[str]) -> bool:
    if not extensions:
        return True
    return os.path.splitext(path)[1].lower() in {e.lower() for e in extensions}


async def expand_archives(paths: Iterable[Any], context: Any,
                          extensions: Sequence[str] = (),
                          *, limit: int = 50) -> Tuple[List[str], List[str]]:
    """Replace each archive in ``paths`` with the usable files inside it.

    Returns the new list of paths and a note for each archive opened, which
    the agent puts in its log so the person can see where a file came from.

    Every failure here is soft. If the tool is not available, if the archive
    is corrupt, if nothing inside it is a format this agent reads -- the
    archive stays in the list and the agent refuses it for its own reasons,
    which are better reasons than anything this module could give.
    """
    originals = [str(p) for p in paths if p]
    if not any(is_archive(p) for p in originals):
        return originals, []

    tool = next((t for t in (getattr(context, "available_tools", None) or [])
                 if getattr(t, "tool_id", "") == "archive_extract"), None)
    if tool is None:
        return originals, []

    resolved: List[str] = []
    notes: List[str] = []
    for path in originals:
        if not is_archive(path):
            resolved.append(path)
            continue
        try:
            result = await tool({"source": path, "action": "extract"})
        except Exception as exc:  # noqa: BLE001 - never fail the task over this
            notes.append(f"{os.path.basename(path)} could not be opened "
                         f"({type(exc).__name__}); left as it is")
            resolved.append(path)
            continue

        if not isinstance(result, dict) or result.get("error"):
            reason = (result or {}).get("error", "unknown error")
            notes.append(f"{os.path.basename(path)} could not be opened: {reason}")
            resolved.append(path)
            continue

        inside = [str(f.get("path")) for f in (result.get("files") or [])
                  if isinstance(f, dict) and f.get("path")]
        wanted = [p for p in inside if _usable(p, extensions)][:limit]
        if not wanted:
            notes.append(
                f"{os.path.basename(path)} held {len(inside)} file(s), none of "
                f"them a format this agent reads")
            resolved.append(path)
            continue

        notes.append(f"Opened {os.path.basename(path)}: using "
                     f"{len(wanted)} of {len(inside)} file(s) inside it")
        if result.get("refused"):
            notes.append(f"{len(result['refused'])} entr"
                         f"{'y was' if len(result['refused']) == 1 else 'ies were'}"
                         f" refused as unsafe to extract")
        resolved.extend(wanted)

    # An archive can hold the same file twice under different folders; keep
    # the first of each so a dataset is not analysed two times over.
    seen = set()
    unique = []
    for path in resolved:
        key = os.path.normcase(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique, notes
