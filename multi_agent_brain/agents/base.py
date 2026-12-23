# multi_agent_brain/agents/base.py
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional
from ..scheduler.execution_context import ExecutionContext
from ..models.execution_plan import TaskResult

class BaseAgent(ABC):
    agent_id: str
    agent_name: str
    capabilities: List[str]

    #: Tools this agent needs. The coding agent treats its own list as a hard
    #: requirement and fails without them, so only put a tool here if the agent
    #: genuinely cannot work without it.
    supported_tools: List[str]

    #: Tools this agent can drive but does not need. The agent selector counts
    #: these when deciding whether an agent can satisfy a task's required_tools,
    #: so a task asking for a chart can reach the agent that draws one without
    #: that agent refusing to start when no chart is wanted.
    optional_tools: List[str] = []

    max_concurrency: int = 1

    @property
    def usable_tools(self) -> List[str]:
        """Every tool this agent can be handed: required and optional."""
        return list(dict.fromkeys(
            list(self.supported_tools or []) + list(self.optional_tools or [])))

    @abstractmethod
    async def execute(self, context: ExecutionContext) -> TaskResult:
        pass


def directory_in(text: str) -> Optional[str]:
    """A directory the text names, if it names one that exists. Else None.

    Used to narrow a file_search: a task about ``data/sales`` should not turn up
    every CSV in the project. Shared by the agents that go looking for an input
    nobody handed them.
    """
    for match in re.finditer(r"[\w./\\:-]{3,200}", text or ""):
        candidate = Path(match.group(0).strip(".,;:"))
        try:
            if candidate.is_dir():
                return str(candidate)
        except OSError:
            continue
    return None


def named_among(paths: List[str], *texts: str) -> List[str]:
    """The paths whose file name one of these texts actually mentions.

    Searching for an input nobody handed over turns up everything of the right
    shape; the asker usually named the file even when they did not give its
    directory. A live run asked about ``'orders.csv'`` while the goal said
    ``test_outputs/analysis_fixtures/orders.csv``; the search returned 25 files and
    the agent refused to guess between them.

    This is a narrowing, never a guess. A candidate nobody mentioned is not
    promoted, and when nothing matches the caller keeps the full list and goes on
    asking rather than picking. Shared by the two agents that go looking for an
    input of their own.
    """
    haystack = " ".join(str(t or "").lower() for t in texts)
    if not haystack.strip():
        return []
    return [path for path in paths if Path(path).name.lower() in haystack]


def uploaded_files(context, extensions=None) -> List[str]:
    """Files the person handed to this run, newest-first as the store listed them.

    The dashboard takes the bytes and the run carries the resolved paths in its
    metadata (``runtime.build_system``), so an agent asked to "analyse the
    spreadsheet" does not need a path typed into the task -- which is the point of
    uploading at all, and the one thing a browser cannot sensibly supply.

    ``extensions`` filters to the kinds this agent reads, because one run may hold
    a PDF for the vision agent and a CSV for the analysis agent and neither should
    be handed the other's file.

    Only files that still exist are returned: an upload's day can run out
    mid-run, and a path to something already deleted is worse than no path.
    """
    raw = (getattr(context, "metadata", None) or {}).get("uploads")
    if not isinstance(raw, (list, tuple)):
        return []
    wanted = {str(e).lower() for e in extensions} if extensions else None
    found: List[str] = []
    for entry in raw:
        path = Path(str(entry))
        if wanted is not None and path.suffix.lower() not in wanted:
            continue
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        key = str(path)
        if key not in found:
            found.append(key)
    return found


# ---------------------------------------------------------------------------
# what the brain read before planning
# ---------------------------------------------------------------------------
#
# The brain reads every upload before it plans (understanding/file_reader.py)
# and restates the request (understanding/request.py). Both travel in the run
# metadata, so any agent can work from the file's content and the clarified
# request without a task of its own to fetch them. These helpers are how an
# agent reads them; each returns an empty value when there is nothing, so an
# agent run from a saved plan behaves exactly as it did before.


def file_context(context) -> List[dict]:
    """Every uploaded file as the file reader read it."""
    raw = (getattr(context, "metadata", None) or {}).get("file_context")
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, dict)]


def request_brief(context) -> dict:
    """The request as the brain understood it: original, restated, title."""
    raw = (getattr(context, "metadata", None) or {}).get("request_brief")
    return raw if isinstance(raw, dict) else {}


def file_context_text(context, budget: int = 12_000,
                      include_code: bool = True) -> str:
    """The uploaded files' content for a prompt, shared out within ``budget``.

    Each file gets its summary and then as much of its text as its share of
    the budget allows. ``include_code=False`` leaves the code out of the text,
    for an agent that is handed the code separately.
    """
    files = [f for f in file_context(context) if f.get("readable")]
    if not files:
        return ""
    share = max(1_200, budget // len(files))
    parts: List[str] = []
    for entry in files:
        name = str(entry.get("name") or "file")
        parts.append(f"=== {name} ===")
        summary = str(entry.get("summary") or entry.get("facts") or "").strip()
        if summary:
            parts.append(f"What it is: {summary}")
        text = str(entry.get("text") or "")
        if not include_code:
            text = re.sub(r"```[\w+#-]*\n.*?```", "[code shown separately]",
                          text, flags=re.S)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            if len(text) > share:
                text = text[:share] + "\n... (the rest of the file is not shown)"
            parts.append(text)
    return "\n".join(parts)


def uploaded_programs(context) -> List[dict]:
    """The program in each uploaded file: name, language and full source.

    A tutorial PDF shows its program in fragments and usually ends with the
    full listing; the file reader keeps both, and this returns the program
    as one piece (see ``understanding.file_reader.combined_program``).
    """
    from ..understanding.file_reader import CodeBlock, combined_program

    programs: List[dict] = []
    for entry in file_context(context):
        blocks = []
        for raw in entry.get("code_blocks") or []:
            if not isinstance(raw, dict) or not str(raw.get("source") or "").strip():
                continue
            blocks.append(CodeBlock(source=str(raw["source"]),
                                    language=raw.get("language"),
                                    names=list(raw.get("names") or []),
                                    where=str(raw.get("where") or "")))
        if not blocks:
            continue
        source = combined_program(blocks)
        if not source.strip():
            continue
        language = next((b.language for b in blocks
                         if b.language and b.source.strip() in source), None) \
            or blocks[0].language
        programs.append({"file": str(entry.get("name") or ""),
                         "path": str(entry.get("path") or ""),
                         "kind": str(entry.get("kind") or ""),
                         "language": language, "source": source})
    return programs
