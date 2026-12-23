"""The brain's planning step: one model call that assigns every task an agent.

What this replaces, and why
---------------------------
The old brain asked a 3B model to decompose a goal into free-form tasks, each
stamped with ``required_capabilities`` and ``required_tools`` chosen from a
vocabulary of about a hundred words. A keyword scorer then guessed which agent
should run each task from those words, and a second round of model calls --
one per *pair* of tasks -- guessed the dependencies.

Every stage was lossy and the losses multiplied. On the goal *"Write a code to
explain object oriented principles in python & also write a documentation
explaining each content & generate a pdf"* it produced:

    T1 writing_agent  "Generate code explaining object-oriented principles"
    T2 coding_agent   "Generate documentation for the Python code"
    T3 writing_agent  "Generate a PDF from the documentation"

The model labelled the code task ``["text_generation", "documentation"]``, the
scorer believed the labels, and the code task went to the writer while the
documentation went to the coder. Patching keyword lists after each failure
never converged, because the failure was the design: an agent was chosen by
inference from labels instead of being chosen.

What this does instead
----------------------
The model is shown the six agents -- what each does, and what each must *not*
be given -- and asked to name the agent for every task directly, together with
the tasks each one needs. The output schema is tiny (id, agent, instruction,
depends_on) and is enforced by Ollama's structured output: the ``agent`` field
is an ``enum``, so the model physically cannot emit an agent that does not
exist. Capabilities and tools are no longer the model's business at all; they
are read from the chosen agent.

Dependencies come from the same call. A model that has the whole plan in view
when it says "T2 needs T1" is far more reliable than one asked about T1 and T2
in isolation, which is how the old pairwise reasoner once scheduled the
documentation before the code it documented.

What the model gets wrong anyway is the plan doctor's job (``plan_doctor.py``),
and when the model produces nothing usable at all the heuristic planner
(``heuristic_planner.py``) builds the plan without it. The model is the first
opinion, never the only one.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# what the model is told about the agents
# ---------------------------------------------------------------------------

#: The agents, in the words the planner reads. Each entry says what the agent
#: produces and -- just as important for a small model -- what it is not for.
#: The "not for" lines are each there because the old brain made that mistake.
AGENT_CATALOGUE: Dict[str, Dict[str, str]] = {
    "coding_agent": {
        "does": "Writes a program, script, function or class -- in Python by "
                "default, or in Java, JavaScript, C, C++ or another language "
                "when asked -- and runs it. Converts code from one language "
                "to another, including code found inside an uploaded file.",
        "use_for": "Any request to write, implement, build, convert, fix or "
                   "debug code -- including code whose purpose is to "
                   "demonstrate, teach or explain a concept by example.",
        "not_for": "Prose documentation, explanations, reports or essays "
                   "(even about code).",
    },
    "writing_agent": {
        "does": "Writes documents people read -- documentation, explanations, "
                "tutorials, guides, reports, articles, essays, emails, "
                "summaries -- and saves them as PDF, Word (docx), Excel, "
                "Markdown, HTML or text files. Uses earlier tasks' results "
                "(code, research, analysis) as its material.",
        "use_for": "The final task whenever the user wants a document or a "
                   "file. It writes the content AND saves the file itself.",
        "not_for": "Writing code. Searching the web. Analysing a data file.",
    },
    "research_agent": {
        "does": "Searches the web and academic sources, reads the pages and "
                "answers a question with citations. Can read GitHub "
                "repositories, Jira issues and Slack channels when they are "
                "named.",
        "use_for": "Current or factual information from outside: news, "
                   "prices, papers, comparisons of real products, anything "
                   "that needs sources.",
        "not_for": "Writing the final document. Explaining well-known "
                   "concepts that need no sources.",
    },
    "reasoning_agent": {
        "does": "Thinks a problem through: compares options, decides or "
                "recommends, solves maths and logic, checks an argument. "
                "Uses no internet.",
        "use_for": "Decisions, recommendations, calculations, puzzles, "
                   "planning, pros and cons.",
        "not_for": "Writing long documents. Writing code. Facts that need "
                   "looking up.",
    },
    "data_analysis_agent": {
        "does": "Analyses a data file the user provided -- CSV, Excel, JSON, "
                "Parquet, or tables inside Word/PDF -- with statistics, "
                "grouping and charts.",
        "use_for": "Questions about a dataset the user uploaded or named.",
        "not_for": "Anything without a data file.",
    },
    "vision_agent": {
        "does": "Answers a question from the documents and images the user "
                "provided -- PDF, Word, PowerPoint, photos, scans, "
                "screenshots -- by searching them and citing the pages. Also "
                "splits, merges, rotates or extracts pages of PDFs.",
        "use_for": "A question whose answer is inside an uploaded file, when "
                   "the user wants the answer itself (not a new document or "
                   "program).",
        "not_for": "Merely reading or extracting a file so another agent can "
                   "use it: uploaded files are already read, and every agent "
                   "receives their content. Creating new documents. Anything "
                   "without an input file.",
    },
}

AGENT_NAMES: List[str] = list(AGENT_CATALOGUE)

#: Most tasks in one plan. Every task costs a model run on a CPU-only machine,
#: and the old brain's habit of splitting one deliverable into three tasks is
#: half of what made simple requests slow and fragile.
MAX_TASKS = 5


#: The JSON Schema handed to Ollama as ``format``. The ``enum`` on ``agent`` is
#: the single most valuable line in this module.
PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "tasks": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_TASKS,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "agent": {"type": "string", "enum": AGENT_NAMES},
                    "instruction": {"type": "string"},
                    "depends_on": {"type": "array",
                                   "items": {"type": "string"}},
                },
                "required": ["id", "agent", "instruction", "depends_on"],
            },
        },
    },
    "required": ["tasks"],
}


def _catalogue_text() -> str:
    lines = []
    for name, entry in AGENT_CATALOGUE.items():
        lines.append(f"- {name}: {entry['does']}\n"
                     f"    Use for: {entry['use_for']}\n"
                     f"    Not for: {entry['not_for']}")
    return "\n".join(lines)


#: Worked examples. A small model copies the shape of what it is shown far
#: more faithfully than it follows a rule, so each example *is* a rule: one
#: deliverable is one writing task, the file is saved by that task, code goes
#: to the coder even when it "explains", and a single-agent request is a
#: single task.
_EXAMPLES = """EXAMPLE 1
Request: Write a Python program that simulates a bank account and explain how it works in a Word document.
{"tasks": [
 {"id": "T1", "agent": "coding_agent", "instruction": "Write a Python program that simulates a bank account with deposit, withdraw and balance methods, with a short demo in main().", "depends_on": []},
 {"id": "T2", "agent": "writing_agent", "instruction": "Write documentation explaining how the bank account program from T1 works, section by section, including its code. Save it as a Word (docx) document.", "depends_on": ["T1"]}
]}

EXAMPLE 2
Request: Research the latest breakthroughs in solid-state batteries and give me a PDF report with citations.
{"tasks": [
 {"id": "T1", "agent": "research_agent", "instruction": "Find the latest breakthroughs in solid-state battery technology, with sources.", "depends_on": []},
 {"id": "T2", "agent": "writing_agent", "instruction": "Write a report on the latest solid-state battery breakthroughs from T1, citing its sources. Save it as a PDF.", "depends_on": ["T1"]}
]}

EXAMPLE 3
Request: Write a function that checks whether a string is a palindrome.
{"tasks": [
 {"id": "T1", "agent": "coding_agent", "instruction": "Write a Python function that checks whether a string is a palindrome, ignoring case and spaces, with a few examples.", "depends_on": []}
]}

EXAMPLE 4
Request: Should a five-person startup use PostgreSQL or MongoDB? Recommend one.
{"tasks": [
 {"id": "T1", "agent": "reasoning_agent", "instruction": "Compare PostgreSQL and MongoDB for a five-person startup and recommend one, with the reasons.", "depends_on": []}
]}

EXAMPLE 5
Uploaded: lesson.pdf -- a tutorial on Python loops; contains a Python program defining count_up and sum_list.
Request: Convert the Python program in lesson.pdf into JavaScript and write a short guide comparing the two versions as a Word document.
{"tasks": [
 {"id": "T1", "agent": "coding_agent", "instruction": "Convert the Python program from the uploaded file lesson.pdf (functions count_up and sum_list) into an equivalent JavaScript program with the same behaviour and the same demo output.", "depends_on": []},
 {"id": "T2", "agent": "writing_agent", "instruction": "Write a short guide comparing the original Python program in lesson.pdf with the JavaScript version from T1, explaining how each part maps across. Save it as a Word (docx) document.", "depends_on": ["T1"]}
]}

EXAMPLE 6
Uploaded: contract.pdf -- a 12-page services agreement between two companies.
Request: What are the payment terms in contract.pdf?
{"tasks": [
 {"id": "T1", "agent": "vision_agent", "instruction": "Find the payment terms in the uploaded contract.pdf: amounts, due dates and penalties, citing the pages.", "depends_on": []}
]}"""


PLAN_PROMPT = """You plan work for a team of AI agents. Split the user's request into the FEWEST tasks that get it done, and give each task to exactly one agent.

AGENTS
{catalogue}

RULES
1. Use as few tasks as possible. If one agent can do the whole request, use one task.
2. Code goes to coding_agent, even when the code is meant to explain or teach something. Prose about code goes to writing_agent.
3. If the user wants a document or a file (PDF, Word, docx, Excel, Markdown, text, report, documentation), exactly ONE writing_agent task produces it, and it is the LAST task. That task writes the content and saves the file itself. Never add a separate task to convert, format or save a document.
4. depends_on lists the ids of earlier tasks whose results this task needs.
5. Every instruction must stand on its own: name the subject in full, never just "it" or "the above". When a task works from an uploaded file, name the file and what in it is used.
6. Only use data_analysis_agent or vision_agent when the user has provided or named a file.
7. At most {max_tasks} tasks.
{files_note}
{examples}

Now plan this request. Reply with JSON only.
{files_block}Request: {goal}{original}"""


def _upload_names(uploads: Sequence[str]) -> List[str]:
    return [str(u).replace("\\", "/").rsplit("/", 1)[-1] for u in uploads]


def build_prompt(goal: str, uploads: Sequence[str] = (), *,
                 files_summary: str = "", original: str = "") -> str:
    """The planning prompt.

    ``files_summary`` is what the file reader found in each upload, one line
    per file; ``original`` is the person's own wording when ``goal`` is the
    clarified restatement of it. Both are optional, so the planner still works
    on a bare goal -- which is what it did before files were read up front.
    """
    names = _upload_names(uploads)
    if files_summary:
        files_note = ("8. The uploaded files below have ALREADY been read, and "
                      "every agent is given their full content. Never add a "
                      "task just to read, open or extract a file. Use "
                      "data_analysis_agent to analyse a data file, and "
                      "vision_agent only when the user wants an answer found "
                      "in a document or image.")
        files_block = "Uploaded files:\n" + files_summary.strip() + "\n"
    elif names:
        files_note = (f"8. The user has uploaded these files: {', '.join(names)}. "
                      f"Data files go to data_analysis_agent; questions about "
                      f"documents and images go to vision_agent.")
        files_block = ""
    else:
        files_note = "8. The user has not uploaded any files."
        files_block = ""
    original_line = ""
    if original and re.sub(r"\W+", " ", original.lower()).strip() != \
            re.sub(r"\W+", " ", goal.lower()).strip():
        original_line = f"\n(The user's own words: {original.strip()})"
    return PLAN_PROMPT.format(catalogue=_catalogue_text(),
                              max_tasks=MAX_TASKS,
                              files_note=files_note,
                              examples=_EXAMPLES,
                              files_block=files_block,
                              goal=goal.strip(),
                              original=original_line)


# ---------------------------------------------------------------------------
# what comes back
# ---------------------------------------------------------------------------


@dataclass
class DraftTask:
    """One task as the planner proposes it, before the doctor has seen it."""

    id: str
    agent: str
    instruction: str
    depends_on: List[str] = field(default_factory=list)
    #: Set by the doctor: why it changed something, for the log and the plan.
    notes: List[str] = field(default_factory=list)
    #: File formats this task must save, filled by the doctor.
    exports: List[str] = field(default_factory=list)


@dataclass
class DraftPlan:
    tasks: List[DraftTask]
    #: Which planner produced it: "model", "model+doctor", "heuristic".
    source: str = "model"
    notes: List[str] = field(default_factory=list)


def _first_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (ValueError, TypeError):
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else None
        except (ValueError, TypeError):
            return None
    return None


def parse_plan(raw: str) -> Optional[DraftPlan]:
    """The model's reply as a DraftPlan, or None if it is unusable.

    Tolerant of the shapes small models drift into -- a bare list, ``agent``
    spelled ``agent_type``, ``depends_on`` as a string -- because refusing a
    plan over a field name sends the whole request to the fallback for no
    reason. Intolerant of the one thing that matters: a task with no agent and
    no instruction is not a task.
    """
    data: Any = _first_json_object(raw)
    if data is None:
        try:
            data = json.loads((raw or "").strip())
        except (ValueError, TypeError):
            return None
    items = data.get("tasks") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        return None

    tasks: List[DraftTask] = []
    for index, item in enumerate(items[:MAX_TASKS + 3], start=1):
        if not isinstance(item, dict):
            continue
        instruction = str(item.get("instruction") or item.get("description")
                          or item.get("task") or "").strip()
        agent = str(item.get("agent") or item.get("agent_type")
                    or item.get("assigned_agent") or "").strip()
        if not instruction:
            continue
        raw_deps = item.get("depends_on", item.get("dependencies", []))
        if isinstance(raw_deps, str):
            raw_deps = [d for d in re.split(r"[,\s]+", raw_deps) if d]
        deps = [str(d).strip() for d in (raw_deps or []) if str(d).strip()]
        task_id = str(item.get("id") or item.get("task_id") or f"T{index}").strip()
        tasks.append(DraftTask(id=task_id, agent=agent,
                               instruction=instruction, depends_on=deps))
    return DraftPlan(tasks=tasks) if tasks else None


class LLMPlanner:
    """Asks the model for a plan, once, with the schema enforced."""

    def __init__(self, client=None, *, model: Optional[str] = None,
                 attempts: int = 2):
        if client is None:
            from ..config import settings
            from ..llm.ollama_client import OllamaClient
            client = OllamaClient(
                model=model or settings.BRAIN_MODEL,
                timeout=settings.BRAIN_LLM_TIMEOUT,
                temperature=0.1)
        self.client = client
        self.attempts = max(1, attempts)

    @property
    def model(self) -> str:
        return getattr(self.client, "model", "unknown")

    async def plan(self, goal: str, uploads: Sequence[str] = (), *,
                   files_summary: str = "",
                   original: str = "") -> Optional[DraftPlan]:
        prompt = build_prompt(goal, uploads, files_summary=files_summary,
                              original=original)
        for attempt in range(1, self.attempts + 1):
            try:
                raw = await self.client.generate(
                    prompt, json_schema=PLAN_SCHEMA, max_tokens=900)
            except Exception as exc:  # noqa: BLE001 - the fallback exists for this
                logger.warning("[PLANNER] model call failed (attempt %d): %s: %s",
                               attempt, type(exc).__name__, exc)
                continue
            draft = parse_plan(raw)
            if draft is not None:
                logger.info("[PLANNER] %s proposed %d task(s)", self.model,
                            len(draft.tasks))
                return draft
            logger.warning("[PLANNER] unusable reply (attempt %d): %.200s",
                           attempt, raw)
        return None
