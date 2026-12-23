"""The files a run produced, and whether the browser may have them.

An agent's ``artifacts`` list is not a list of deliverables. The vision agent
puts the documents it *read* in there, which may be any file the task pointed
it at, anywhere on the disk. So the list cannot be handed to a download
endpoint as-is: the question "did this run produce this file?" is not the same
question as "may this file be sent to the browser?".

The second question is answered here, by containment. A file is downloadable
when it resolves to a regular file inside one of the directories this system
writes its own output to. Everything else -- a dataset the user pointed at, an
upload, anything outside the output tree -- is listed on screen as a path and
nothing more. The user already has those files; they did not come from here.

Resolution goes through ``os.path.realpath`` before the check, so a symlink
planted inside ``outputs/`` that points somewhere else is refused on where it
actually lands rather than on how it is spelled.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..config import settings


class ArtifactError(Exception):
    """A path the browser asked for that it is not going to get."""


#: The settings that name a directory this system writes output into. Read by
#: name rather than hard-coded as "outputs" so that pointing an agent somewhere
#: else with an environment variable keeps its files downloadable.
_OUTPUT_SETTINGS = (
    "OUTPUT_DIR",
    "ANALYSIS_OUTPUT_DIR",
    "REASONING_OUTPUT_DIR",
    "RESEARCH_OUTPUT_DIR",
    "WRITING_OUTPUT_DIR",
    "CODING_WORKSPACE_DIR",
    "TOOL_OUTPUT_DIR",
)

#: What each kind of file is sent as. A type that is not here is sent as a
#: download of unknown type, which is the safe end of the guess.
_MEDIA_TYPES: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": ("application/vnd.openxmlformats-officedocument"
              ".wordprocessingml.document"),
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": ("application/vnd.openxmlformats-officedocument"
              ".presentationml.presentation"),
    ".md": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".json": "application/json",
    ".py": "text/plain; charset=utf-8",
    ".log": "text/plain; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

#: What the browser may render in a tab instead of saving. HTML is deliberately
#: absent: an exported document is built from model output, and rendering it
#: inline would run whatever script it contains in the dashboard's own origin.
#: It downloads like any other file, and opens from the disk, outside this
#: origin, where it can do no harm here.
_VIEWABLE = frozenset({
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp",
    ".md", ".txt", ".csv", ".json", ".py", ".log",
})

#: A name for each kind, for the screen. The extension alone reads as jargon
#: next to a filename that already ends in it.
_KINDS: Dict[str, str] = {
    ".pdf": "PDF", ".docx": "Word", ".xlsx": "Excel", ".pptx": "PowerPoint",
    ".md": "Markdown", ".txt": "Text", ".csv": "CSV", ".json": "JSON",
    ".html": "HTML", ".py": "Python", ".log": "Log",
    ".png": "Image", ".jpg": "Image", ".jpeg": "Image", ".gif": "Image",
    ".webp": "Image",
}


def _real(path: str | os.PathLike) -> str:
    """``path`` with symlinks followed and the case normalised for comparison."""
    return os.path.normcase(os.path.realpath(str(path)))


def artifact_roots() -> Tuple[Path, ...]:
    """The directories whose contents may be sent to the browser.

    Relative settings are taken against the process's working directory, which
    is where the scheduler writes them, so the two agree by construction.
    """
    roots: List[Path] = []
    seen = set()
    for name in _OUTPUT_SETTINGS:
        raw = getattr(settings, name, None)
        if not raw:
            continue
        resolved = _real(raw)
        if resolved not in seen:
            seen.add(resolved)
            roots.append(Path(os.path.realpath(str(raw))))
    return tuple(roots)


def _within(root: str, target: str) -> bool:
    """True when ``target`` is ``root`` itself or sits underneath it.

    Both are already real paths with the case normalised. The separator is
    appended before the prefix test so that ``outputs_old`` is not read as
    being inside ``outputs``.
    """
    return target == root or target.startswith(root.rstrip(os.sep) + os.sep)


def is_downloadable(path: str) -> bool:
    """Whether ``path`` is a regular file inside one of the output roots."""
    try:
        target = _real(path)
    except (OSError, ValueError):
        return False
    if not os.path.isfile(target):
        return False
    return any(_within(_real(root), target) for root in artifact_roots())


def resolve(path: str) -> Path:
    """The file ``path`` names, or raise ``ArtifactError`` saying why not.

    The browser is told what went wrong in the same words for a file that was
    never written and for a path outside the output tree. Which of the two it
    is only matters to someone probing the disk through this endpoint.
    """
    if not path:
        raise ArtifactError("no file was named")
    try:
        target = os.path.realpath(str(path))
    except (OSError, ValueError):
        raise ArtifactError("that is not a path this run produced")
    normalised = os.path.normcase(target)
    inside = any(_within(_real(root), normalised) for root in artifact_roots())
    if not inside or not os.path.isfile(target):
        raise ArtifactError("that is not a file this run produced")
    return Path(target)


def media_type(path: str | os.PathLike) -> str:
    """The content type ``path`` is served as."""
    return _MEDIA_TYPES.get(Path(str(path)).suffix.lower(),
                            "application/octet-stream")


def is_viewable(path: str | os.PathLike) -> bool:
    """Whether the browser may open ``path`` in a tab rather than save it."""
    return Path(str(path)).suffix.lower() in _VIEWABLE


def describe(path: str, *, is_document: bool = False) -> Dict[str, object]:
    """One artifact as the dashboard needs it.

    ``path`` is kept whatever the verdict: a file this system did not write is
    still worth naming on screen, because it says what the run read.

    ``is_document`` marks the file as one the request actually asked for,
    rather than a record the run happened to leave behind. A run that answered
    "generate a PDF report" and listed ten files called ``report.md`` and
    ``result.json`` has buried its own answer.
    """
    name = Path(path).name or path
    suffix = Path(path).suffix.lower()
    downloadable = is_downloadable(path)
    size: Optional[int] = None
    if downloadable:
        try:
            size = os.path.getsize(os.path.realpath(path))
        except OSError:
            size = None
    return {
        "path": path,
        "name": name,
        "kind": _KINDS.get(suffix, suffix.lstrip(".").upper() or "File"),
        "size": size,
        "downloadable": downloadable,
        "viewable": downloadable and is_viewable(path),
        "role": "document" if (is_document and downloadable) else "file",
    }


def describe_all(paths: Iterable[str],
                 documents: Iterable[str] = ()) -> List[Dict[str, object]]:
    """Every artifact described, in the order a person wants to see them.

    The files the request asked for come first, then anything else this run
    wrote, then the files it only read. A run that read six documents and wrote
    one PDF should not make the user hunt for the PDF.
    """
    wanted = {_real(path) for path in documents}

    def is_document(path: str) -> bool:
        try:
            return _real(path) in wanted
        except (OSError, ValueError):
            return False

    described = [describe(path, is_document=is_document(path)) for path in paths]
    return sorted(described, key=lambda item: (item["role"] != "document",
                                               not item["downloadable"],
                                               str(item["path"])))
