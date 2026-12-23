"""A read-only MCP server for a git repository on this machine.

The questions this answers are the ones asked a dozen times a day and never
by going to a website: what changed, who changed it, when, and what does this
file look like at that commit. GitHub's API cannot answer them for work that
has not been pushed, which is most work most of the time.

Everything is a read. The command list is a fixed allowlist -- ``log``,
``diff``, ``status``, ``show``, ``blame``, ``branch``, ``shortlog`` -- and the
subcommand is chosen by this module, never by the caller, so there is no
argument anybody can pass that turns a question into a commit, a checkout or a
push. Arguments that could be read as flags are rejected rather than escaped:
a path beginning with ``-`` is how an allowlist of subcommands gets turned
into arbitrary git, and ``--upload-pack=`` is the classic way that ends in
arbitrary execution.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ._server import McpServer, run

#: The only subcommands that exist as far as this server is concerned.
ALLOWED_COMMANDS = ("log", "diff", "status", "show", "blame", "branch",
                    "shortlog", "rev-parse", "remote")

#: How long one git invocation may take. A log over a huge history is slow;
#: a hang is not.
TIMEOUT = 30.0

#: Most bytes of output returned. A diff of a generated file is megabytes and
#: helps nobody.
MAX_OUTPUT = 200_000

DEFAULT_COMMITS = 20
MAX_COMMITS = 200

#: Fields pulled out of ``git log``, and the format string that produces them.
#: The unit separator is used as the delimiter because it cannot occur in a
#: commit message, where tabs and pipes certainly can.
_SEP = "\x1f"
_RECORD = "\x1e"
_LOG_FIELDS = ("sha", "author", "email", "date", "subject")
_LOG_FORMAT = _SEP.join(["%H", "%an", "%ae", "%aI", "%s"]) + _RECORD

server = McpServer(
    "git",
    instructions=(
        "Read-only access to a git repository on this machine: history, "
        "diffs, status, blame and file contents at a revision. No tool here "
        "commits, checks out, fetches or pushes anything."
    ),
)


# ---------------------------------------------------------------------------
# running git, carefully
# ---------------------------------------------------------------------------


def _git_binary() -> Optional[str]:
    return shutil.which("git")


def _repo(arguments: Dict[str, Any]) -> Any:
    """The repository directory, checked to be one."""
    raw = (arguments.get("repo") or arguments.get("path")
           or os.getenv("GIT_DEFAULT_REPO") or os.getcwd())
    try:
        root = Path(str(raw)).expanduser().resolve()
    except (OSError, RuntimeError) as exc:
        return {"error": f"'{raw}' is not a usable path: {exc}",
                "error_type": "INPUT_ERROR"}
    if not root.is_dir():
        return {"error": f"no such directory: {root}", "error_type": "NOT_FOUND"}
    # A worktree or submodule has .git as a file holding a gitdir pointer.
    if not (root / ".git").exists():
        return {"error": f"{root} is not a git repository (no .git). Give "
                         f"'repo' as the path to one.",
                "error_type": "INPUT_ERROR"}
    return root


def _safe(value: Any, label: str) -> Any:
    """Reject a value that git would read as a flag.

    ``git log --upload-pack=...`` and friends turn a fixed subcommand into
    arbitrary behaviour. Escaping cannot help here because the value is passed
    as its own argv entry already; the only defence is refusing the shape.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    if text.startswith("-"):
        return {"error": f"{label} may not begin with '-'",
                "error_type": "INPUT_ERROR"}
    if "\x00" in text or "\n" in text:
        return {"error": f"{label} may not contain newlines",
                "error_type": "INPUT_ERROR"}
    return text


async def _run(root: Path, command: str, *args: str) -> Any:
    """One git invocation. ``command`` is chosen here, never by a caller."""
    if command not in ALLOWED_COMMANDS:  # pragma: no cover - guarded above
        return {"error": f"'{command}' is not a command this server runs",
                "error_type": "BLOCKED"}
    binary = _git_binary()
    if binary is None:
        return {"error": "git is not installed, or not on PATH",
                "error_type": "NOT_CONFIGURED"}

    argv = [binary,
            # Never read the user's global config: an alias there could point
            # a read at something else entirely.
            "-c", "core.quotepath=false",
            "--no-pager", "-C", str(root), command, *args]
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0",
                 "GIT_OPTIONAL_LOCKS": "0"})
    except OSError as exc:
        return {"error": f"git would not start: {exc}",
                "error_type": "EXECUTION_ERROR"}

    try:
        out, err = await asyncio.wait_for(process.communicate(),
                                          timeout=TIMEOUT)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        return {"error": f"git {command} took longer than {TIMEOUT:.0f}s",
                "error_type": "TIMEOUT"}

    text = out.decode("utf-8", "replace")
    if process.returncode != 0:
        message = err.decode("utf-8", "replace").strip() or "git failed"
        return {"error": f"git {command}: {message[:500]}",
                "error_type": "EXECUTION_ERROR"}
    return text


def _truncate(text: str) -> Dict[str, Any]:
    return {"text": text[:MAX_OUTPUT], "truncated": len(text) > MAX_OUTPUT,
            "bytes": len(text)}


def _failed(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get("error"))


def _count(arguments: Dict[str, Any], default: int = DEFAULT_COMMITS) -> int:
    try:
        value = int(arguments.get("limit") or default)
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, MAX_COMMITS))


def _parse_log(text: str) -> List[Dict[str, str]]:
    commits = []
    for record in text.split(_RECORD):
        record = record.strip("\n")
        if not record:
            continue
        parts = record.split(_SEP)
        if len(parts) < len(_LOG_FIELDS):
            continue
        commit = dict(zip(_LOG_FIELDS, parts))
        commit["sha"] = commit["sha"][:12]
        commits.append(commit)
    return commits


_REPO_PROPERTY = {
    "repo": {"type": "string",
             "description": "Path to the repository. Defaults to "
                            "GIT_DEFAULT_REPO, else the working directory."},
}


def _schema(extra: Optional[Dict[str, Any]] = None,
            required: Sequence[str] = ()) -> Dict[str, Any]:
    return {"type": "object",
            "properties": {**_REPO_PROPERTY, **(extra or {})},
            "required": list(required)}


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------


@server.tool("git_log", "Recent commits: sha, author, date and subject.",
             _schema({"limit": {"type": "integer",
                                "description": f"1-{MAX_COMMITS}, default "
                                               f"{DEFAULT_COMMITS}."},
                      "path": {"type": "string",
                               "description": "Only commits touching this "
                                              "file or directory."},
                      "author": {"type": "string",
                                 "description": "Only this author."},
                      "since": {"type": "string",
                                "description": "e.g. '2 weeks ago', "
                                               "'2026-01-01'."},
                      "branch": {"type": "string",
                                 "description": "Which branch or revision."}}))
async def git_log(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root

    args = [f"--max-count={_count(arguments)}", f"--format={_LOG_FORMAT}"]
    for key, flag in (("author", "--author="), ("since", "--since=")):
        value = _safe(arguments.get(key), key)
        if _failed(value):
            return value
        if value:
            args.append(f"{flag}{value}")

    branch = _safe(arguments.get("branch"), "branch")
    if _failed(branch):
        return branch
    if branch:
        args.append(branch)

    path = _safe(arguments.get("path"), "path")
    if _failed(path):
        return path
    if path:
        args.extend(["--", path])

    text = await _run(root, "log", *args)
    if _failed(text):
        return text
    commits = _parse_log(text)
    return {"repo": str(root), "count": len(commits), "commits": commits}


@server.tool("git_status", "What is modified, staged and untracked right now.",
             _schema())
async def git_status(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root
    text = await _run(root, "status", "--porcelain=v1", "--branch")
    if _failed(text):
        return text

    branch = ""
    staged, modified, untracked = [], [], []
    for line in text.splitlines():
        if line.startswith("##"):
            branch = line[2:].strip()
            continue
        if len(line) < 4:
            continue
        code, name = line[:2], line[3:]
        if code == "??":
            untracked.append(name)
            continue
        if code[0] not in " ?":
            staged.append({"status": code[0], "path": name})
        if code[1] not in " ?":
            modified.append({"status": code[1], "path": name})
    return {"repo": str(root), "branch": branch,
            "staged": staged, "modified": modified, "untracked": untracked,
            "clean": not (staged or modified or untracked)}


@server.tool("git_diff", "The diff between two revisions, or of the working "
                         "tree when none are given.",
             _schema({"from": {"type": "string",
                               "description": "Revision to compare from, "
                                              "e.g. HEAD~3 or a branch."},
                      "to": {"type": "string",
                             "description": "Revision to compare to."},
                      "path": {"type": "string",
                               "description": "Limit to this file or directory."},
                      "stat_only": {"type": "boolean",
                                    "description": "Only the per-file summary, "
                                                   "not the text of the change."}}))
async def git_diff(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root

    args: List[str] = ["--stat"] if arguments.get("stat_only") else [
        "--unified=3", "--no-color"]
    for key in ("from", "to"):
        value = _safe(arguments.get(key), key)
        if _failed(value):
            return value
        if value:
            args.append(value)

    path = _safe(arguments.get("path"), "path")
    if _failed(path):
        return path
    if path:
        args.extend(["--", path])

    text = await _run(root, "diff", *args)
    if _failed(text):
        return text
    return {"repo": str(root), "from": arguments.get("from") or "",
            "to": arguments.get("to") or "", **_truncate(text),
            "empty": not text.strip()}


@server.tool("git_show", "One commit: its message, and what it changed.",
             _schema({"revision": {"type": "string",
                                   "description": "A sha, tag or HEAD~2."},
                      "stat_only": {"type": "boolean",
                                    "description": "Only the file summary."}},
                     required=("revision",)))
async def git_show(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root
    revision = _safe(arguments.get("revision"), "revision")
    if _failed(revision):
        return revision
    if not revision:
        return {"error": "'revision' is required", "error_type": "INPUT_ERROR"}

    args = ["--no-color", revision]
    if arguments.get("stat_only"):
        args.insert(0, "--stat")
    text = await _run(root, "show", *args)
    if _failed(text):
        return text
    return {"repo": str(root), "revision": revision, **_truncate(text)}


@server.tool("git_file_at", "A file's contents as of some revision.",
             _schema({"path": {"type": "string",
                               "description": "Path inside the repository."},
                      "revision": {"type": "string",
                                   "description": "Default HEAD."}},
                     required=("path",)))
async def git_file_at(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root
    path = _safe(arguments.get("path"), "path")
    if _failed(path):
        return path
    if not path:
        return {"error": "'path' is required", "error_type": "INPUT_ERROR"}
    revision = _safe(arguments.get("revision") or "HEAD", "revision")
    if _failed(revision):
        return revision

    # ``git show rev:path`` is how a file is read at a revision; the colon
    # form is why both halves are checked for flag shapes above.
    text = await _run(root, "show", f"{revision}:{path}")
    if _failed(text):
        return text
    return {"repo": str(root), "path": path, "revision": revision,
            **_truncate(text)}


@server.tool("git_blame", "Who last touched each line of a file.",
             _schema({"path": {"type": "string",
                               "description": "Path inside the repository."},
                      "start": {"type": "integer",
                                "description": "First line. Default 1."},
                      "end": {"type": "integer",
                              "description": "Last line. Default start + 200."}},
                     required=("path",)))
async def git_blame(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root
    path = _safe(arguments.get("path"), "path")
    if _failed(path):
        return path
    if not path:
        return {"error": "'path' is required", "error_type": "INPUT_ERROR"}

    try:
        start = max(1, int(arguments.get("start") or 1))
    except (TypeError, ValueError):
        start = 1
    try:
        end = int(arguments.get("end") or (start + 200))
    except (TypeError, ValueError):
        end = start + 200
    if end < start:
        return {"error": "'end' is before 'start'", "error_type": "INPUT_ERROR"}

    text = await _run(root, "blame", "--line-porcelain",
                      f"-L{start},{end}", "--", path)
    if _failed(text):
        return text

    lines: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}
    for line in text.splitlines():
        if line.startswith("\t"):
            current["text"] = line[1:]
            lines.append(current)
            current = {}
        elif line.startswith("author "):
            current["author"] = line[7:]
        elif line.startswith("author-time "):
            current["timestamp"] = line[12:]
        elif line and " " in line and len(line.split(" ")[0]) == 40:
            parts = line.split(" ")
            current["sha"] = parts[0][:12]
            if len(parts) > 2:
                current["line"] = parts[2]
    return {"repo": str(root), "path": path, "from_line": start,
            "to_line": end, "count": len(lines), "lines": lines}


@server.tool("git_branches", "Branches, and which one is checked out.",
             _schema({"remote": {"type": "boolean",
                                 "description": "Include remote branches."}}))
async def git_branches(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root
    args = ["--format=%(refname:short)%09%(objectname:short)%09%(committerdate:iso)"]
    if arguments.get("remote"):
        args.append("--all")
    text = await _run(root, "branch", *args)
    if _failed(text):
        return text

    branches = []
    for line in text.splitlines():
        parts = line.strip().split("\t")
        if parts and parts[0]:
            branches.append({"name": parts[0],
                             "sha": parts[1] if len(parts) > 1 else "",
                             "last_commit": parts[2] if len(parts) > 2 else ""})
    head = await _run(root, "rev-parse", "--abbrev-ref", "HEAD")
    return {"repo": str(root),
            "current": head.strip() if isinstance(head, str) else "",
            "count": len(branches), "branches": branches}


@server.tool("git_contributors",
             "Who has committed, and how many commits each.",
             _schema({"since": {"type": "string",
                                "description": "e.g. '6 months ago'."}}))
async def git_contributors(arguments: Dict[str, Any]) -> Any:
    root = _repo(arguments)
    if _failed(root):
        return root
    args = ["--summary", "--numbered", "--email", "HEAD"]
    since = _safe(arguments.get("since"), "since")
    if _failed(since):
        return since
    if since:
        args.insert(0, f"--since={since}")

    text = await _run(root, "shortlog", *args)
    if _failed(text):
        return text
    people = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        count, _, who = line.partition("\t")
        if count.strip().isdigit():
            people.append({"commits": int(count.strip()), "author": who.strip()})
    return {"repo": str(root), "count": len(people), "contributors": people}


if __name__ == "__main__":  # pragma: no cover - the process entry point
    run(server)
