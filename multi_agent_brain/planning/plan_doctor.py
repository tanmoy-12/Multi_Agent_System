"""Deterministic repairs to a proposed plan.

The planner is a small model and it will sometimes be wrong. Each repair here
is one specific way it has been wrong in a real run, fixed by a rule rather
than by asking it again:

1. **Unknown agent names** are mapped to a real one.
2. **Code on the writer, documentation on the coder.** A confident reading of
   the task's own grammar (``deliverable.classify``) overrides a planner that
   contradicts it. Only a contradiction is overridden; an unclear sentence
   keeps the planner's choice.
3. **A file reader with no file.** The data analysis and vision agents fail
   outright without an input file, so a task routed to them when nothing was
   uploaded or named goes to an agent that can do it.
3b. **A second reading of a file that has been read.** Uploads are read before
   planning and every agent gets their content, so a vision task that only
   "extracts the code from the PDF" is dropped; its dependents read the file
   context instead. A task that *asks* something of the file is kept.
4. **Separate "convert to PDF" tasks.** The writing agent saves its own file.
   A task that only saves what another task wrote is merged into that task --
   the old brain ran the writer twice over one document this way.
5. **Two writing tasks in a chain** become one. A document is written once.
6. **A requested file with no writer.** If the goal asks for a PDF and no task
   produces one, a writing task is added at the end.
7. **The writer goes last and reads everything.** The final writing task
   depends on every task that produces material, and nothing depends on it.
8. **Nothing waits on prose.** A coder or researcher depending on a writing
   task is an inverted edge; it is removed.
9. **Cycles** are broken by dropping the edge that points backwards.
10. **The file formats** the goal asks for are attached to the writing task, so
    the writing agent never has to guess them from its own sentence.

Every change is recorded on the task (``notes``) and in the plan, so a run
that went wrong can be read back and the decision traced.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Sequence, Set

from ..agents.deliverables import formats_wanted
from .deliverable import (CODE, DOCUMENT, classify, classify_goal,
                          document_formats, is_save_only, mentions_file)
from .planner import AGENT_NAMES, MAX_TASKS, DraftPlan, DraftTask

logger = logging.getLogger(__name__)

WRITER = "writing_agent"
CODER = "coding_agent"
READERS = ("data_analysis_agent", "vision_agent")

#: Names a model reaches for, and the agent each one means.
_AGENT_ALIASES: Dict[str, str] = {
    "writer": WRITER, "writing": WRITER, "writer_agent": WRITER,
    "documentation_agent": WRITER, "document_agent": WRITER,
    "report_agent": WRITER, "content_agent": WRITER, "author": WRITER,
    "coder": CODER, "coding": CODER, "code_agent": CODER,
    "programming_agent": CODER, "developer": CODER, "python_agent": CODER,
    "researcher": "research_agent", "research": "research_agent",
    "search_agent": "research_agent", "web_agent": "research_agent",
    "reasoner": "reasoning_agent", "reasoning": "reasoning_agent",
    "analysis_agent": "data_analysis_agent", "data_agent": "data_analysis_agent",
    "analyst": "data_analysis_agent", "data_analysis": "data_analysis_agent",
    "vision": "vision_agent", "document_reader": "vision_agent",
    "ocr_agent": "vision_agent", "reader_agent": "vision_agent",
}

_DATA_EXT = re.compile(r"\.(?:csv|tsv|xlsx|xls|json|jsonl|parquet)\b", re.I)
_DOC_EXT = re.compile(r"\.(?:pdf|docx|doc|pptx|png|jpe?g|gif|bmp|tiff?|webp|"
                      r"txt|md)\b", re.I)

#: Words that mean the task needs information from outside.
_NEEDS_LOOKUP = re.compile(
    r"\b(?:latest|current|recent|today|news|price|prices|market|trend|trends|"
    r"sources?|citations?|papers?|studies|statistics on|look up|find out|"
    r"search|research|github|repo|repository|jira|slack)\b", re.I)

#: A task that only opens a file and hands its content on. The file reader has
#: done that before planning, and every agent receives the content, so the
#: task is a second reading of the same file -- on the vision agent, a minute
#: of chunking, embedding and a model call -- that produces nothing new.
_READ_ONLY = re.compile(
    r"^\s*(?:please\s+|first\s+)?(?:read|open|load|extract|parse|scan|ingest|"
    r"retrieve|get|go through|look at|review|examine|access)\b", re.I)
#: Words that make a reading task a question, whose answer is new.
_ASKS_SOMETHING = re.compile(
    r"\b(?:what|which|who|whom|when|where|why|how many|how much|find|answer|"
    r"summari[sz]\w*|summary|list (?:the|all|every)|identify|compare|check "
    r"whether|verify|count|split|merge|rotate|translate|key points|main points|"
    r"page \d+|pages \d+)\b", re.I)


def _first_sentence(text: str) -> str:
    # The fallback planner appends "The request: <whole goal>"; only the task's
    # own sentence says what this task is for.
    return re.split(r"(?<=[.!?])\s+|\bThe request:", text or "", maxsplit=1)[0]


def is_read_only(instruction: str) -> bool:
    """Whether a task only reads a file, without being asked anything about it."""
    first = _first_sentence(instruction)
    return bool(_READ_ONLY.match(first)) and not _ASKS_SOMETHING.search(first)


#: A coding task that only tests, documents in docstrings, or comments the
#: program an earlier coding task wrote. The coding agent does that in the
#: same pass, so a separate task is a second multi-minute model run on a CPU
#: for one deliverable.
_CODE_FOLLOW_UP = re.compile(
    r"\b(?:unit tests?|tests?|test cases?|test suite|pytest|docstrings?|"
    r"comments?|type hints?)\b", re.I)


def _normalise_agent(name: str) -> Optional[str]:
    key = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if key in AGENT_NAMES:
        return key
    if key in _AGENT_ALIASES:
        return _AGENT_ALIASES[key]
    if key and not key.endswith("_agent") and f"{key}_agent" in AGENT_NAMES:
        return f"{key}_agent"
    return None


def _guess_agent(instruction: str, has_files: bool) -> str:
    """An agent for a task the planner left unassigned, by what it produces."""
    kind = classify(instruction)
    if kind == CODE:
        return CODER
    if kind == DOCUMENT or is_save_only(instruction):
        return WRITER
    if has_files and _DATA_EXT.search(instruction):
        return "data_analysis_agent"
    if has_files and _DOC_EXT.search(instruction):
        return "vision_agent"
    if _NEEDS_LOOKUP.search(instruction):
        return "research_agent"
    if re.match(r"^\s*(?:explain|describe|summari[sz]e|outline)\b",
                instruction, re.I):
        return WRITER
    return "reasoning_agent"


def _note(task: DraftTask, plan: DraftPlan, message: str) -> None:
    task.notes.append(message)
    plan.notes.append(f"{task.id}: {message}")
    logger.info("[PLAN_DOCTOR] %s: %s", task.id, message)


def _renumber(plan: DraftPlan) -> None:
    """Ids become T1..Tn in list order, and every reference follows."""
    mapping = {task.id: f"T{index}" for index, task in
               enumerate(plan.tasks, start=1)}
    for task in plan.tasks:
        task.id = mapping[task.id]
    for task in plan.tasks:
        task.depends_on = sorted(
            {mapping[d] for d in task.depends_on if d in mapping
             and mapping[d] != task.id},
            key=lambda d: int(d[1:]))


def _unique_ids(plan: DraftPlan) -> None:
    """Duplicate or empty ids are made unique before anything refers to them."""
    seen: Set[str] = set()
    for index, task in enumerate(plan.tasks, start=1):
        if not task.id or task.id in seen:
            task.id = f"_t{index}"
        seen.add(task.id)


def _merge_into(plan: DraftPlan, source: DraftTask, target: DraftTask,
                why: str) -> None:
    """Fold ``source`` into ``target`` and take it out of the plan."""
    if source.instruction.strip() and source.instruction.strip() not in \
            target.instruction:
        # The content instruction comes first: it says what to write, and the
        # save-only one only adds how to deliver it.
        if is_save_only(target.instruction):
            target.instruction = (f"{source.instruction.rstrip('.')}. "
                                  f"{target.instruction}")
        else:
            target.instruction = (f"{target.instruction.rstrip('.')}. "
                                  f"{source.instruction}")
    target.depends_on = [d for d in set(target.depends_on) | set(source.depends_on)
                         if d not in (target.id, source.id)]
    for other in plan.tasks:
        if other is source or other is target:
            continue
        if source.id in other.depends_on:
            other.depends_on = [d for d in other.depends_on if d != source.id]
            if other.agent == WRITER and target.id not in other.depends_on:
                other.depends_on.append(target.id)
    plan.tasks.remove(source)
    _note(target, plan, why)


def _break_cycles(plan: DraftPlan) -> None:
    """Drop any dependency on a task that comes later in the list.

    The list order is the planner's own statement of sequence, and the doctor
    has already moved writing to the end, so an edge pointing forward in the
    list is the one that is wrong.
    """
    position = {task.id: index for index, task in enumerate(plan.tasks)}
    for task in plan.tasks:
        kept = [d for d in task.depends_on
                if d in position and position[d] < position[task.id]]
        if len(kept) != len(task.depends_on):
            dropped = sorted(set(task.depends_on) - set(kept))
            _note(task, plan, f"dropped dependency on {', '.join(dropped)} "
                              f"(it would run later, or does not exist)")
            task.depends_on = kept


def has_files(goal: str, uploads: Sequence[str]) -> bool:
    return bool(uploads) or mentions_file(goal)


def _drop_read_only_tasks(plan: DraftPlan, files_read: Sequence[str]) -> None:
    """Remove vision tasks that only read a file the reader already read.

    Kept when the task asks something of the file (its answer is new), when
    it is the only task (it *is* the answer), and when a document the run was
    given was not read as text -- an image or a scan, where the vision agent's
    own transcription is better than the reader's quick look.
    """
    if not files_read:
        return
    others = [t for t in plan.tasks if t.agent not in READERS]
    if not others:
        return
    for task in list(plan.tasks):
        if task.agent != "vision_agent" or not is_read_only(task.instruction):
            continue
        for other in plan.tasks:
            if task.id in other.depends_on:
                other.depends_on = list(dict.fromkeys(
                    [d for d in other.depends_on if d != task.id]
                    + [d for d in task.depends_on if d != other.id]))
        plan.tasks.remove(task)
        plan.notes.append(f"{task.id}: dropped -- it only read "
                          f"{', '.join(files_read)}, which was read before "
                          f"planning; every agent is given its content")
        logger.info("[PLAN_DOCTOR] %s dropped: reading-only task", task.id)


def doctor(draft: DraftPlan, goal: str,
           uploads: Sequence[str] = (), *,
           files_read: Sequence[str] = (),
           formats: Optional[Sequence[str]] = None) -> DraftPlan:
    """Repair ``draft`` in place and return it.

    ``files_read`` names the uploads the file reader read as text before
    planning. ``formats`` are the document formats the person asked for, when
    the caller has already worked them out (from their own words, with file
    names masked); otherwise they are read from ``goal``.
    """
    plan = draft
    files = has_files(goal, uploads)
    _unique_ids(plan)

    # -- 1 + 2 + 3: every task on an agent that can do it ----------------------
    for task in plan.tasks:
        agent = _normalise_agent(task.agent)
        if agent is None:
            agent = _guess_agent(task.instruction, files)
            _note(task, plan, f"planner named no usable agent "
                              f"({task.agent or 'none'}); assigned {agent}")
        task.agent = agent

        kind = classify(task.instruction)
        if kind == CODE and task.agent != CODER:
            _note(task, plan, f"the task produces code, so it goes to "
                              f"{CODER}, not {task.agent}")
            task.agent = CODER
        elif (kind == DOCUMENT or is_save_only(task.instruction)) \
                and task.agent == CODER:
            _note(task, plan, f"the task produces a document, so it goes to "
                              f"{WRITER}, not {CODER}")
            task.agent = WRITER

        if task.agent in READERS and not (files or
                                          mentions_file(task.instruction)):
            replacement = _guess_agent(task.instruction, False)
            if replacement in READERS:
                replacement = "reasoning_agent"
            _note(task, plan, f"{task.agent} needs a file and none was "
                              f"provided; assigned {replacement}")
            task.agent = replacement

    # -- 3b: no second reading of a file that has been read -------------------
    _drop_read_only_tasks(plan, files_read)

    # -- 4: save-only tasks fold into the document they save ------------------
    for task in list(plan.tasks):
        if task.agent != WRITER or not is_save_only(task.instruction):
            continue
        earlier = [t for t in plan.tasks
                   if t is not task and t.agent == WRITER
                   and plan.tasks.index(t) < plan.tasks.index(task)]
        if earlier:
            _merge_into(plan, earlier[-1], task,
                        f"merged {earlier[-1].id} into this task: one writing "
                        f"task writes the document and saves the file")

    # -- 5: two writing tasks in a chain become one ----------------------------
    changed = True
    while changed:
        changed = False
        writers = [t for t in plan.tasks if t.agent == WRITER]
        for later in writers:
            upstream = [t for t in writers if t is not later
                        and t.id in later.depends_on]
            if upstream:
                _merge_into(plan, upstream[0], later,
                            f"merged {upstream[0].id} into this task: a "
                            f"document is written once")
                changed = True
                break

    # -- 5b: a coding task that only tests the code joins the code task --------
    changed = True
    while changed:
        changed = False
        coders = [t for t in plan.tasks if t.agent == CODER]
        for later in coders:
            upstream = [t for t in coders if t is not later
                        and t.id in later.depends_on]
            if upstream and _CODE_FOLLOW_UP.search(later.instruction) \
                    and classify(later.instruction) != DOCUMENT:
                first = upstream[0]
                first.instruction = (f"{first.instruction.rstrip('.')}. "
                                     f"Also: {later.instruction}")
                for other in plan.tasks:
                    if later.id in other.depends_on:
                        other.depends_on = [first.id if d == later.id else d
                                            for d in other.depends_on]
                        other.depends_on = list(dict.fromkeys(
                            d for d in other.depends_on if d != other.id))
                plan.tasks.remove(later)
                _note(first, plan, f"merged {later.id} into this task: the "
                                   f"coding agent writes the tests with the "
                                   f"code")
                changed = True
                break

    # -- 6: the requested file has a writer ------------------------------------
    formats = list(formats) if formats is not None else document_formats(goal)
    _, goal_wants_doc = classify_goal(goal)
    writers = [t for t in plan.tasks if t.agent == WRITER]
    if (formats or goal_wants_doc) and not writers:
        save = (f" Save it as {', '.join(f.upper() for f in formats)}."
                if formats else "")
        added = DraftTask(
            id=f"_w{len(plan.tasks) + 1}", agent=WRITER,
            instruction=(f"Write the document this request asks for, using "
                         f"the results of the earlier tasks: {goal.strip()}"
                         f"{save}"),
            depends_on=[t.id for t in plan.tasks])
        plan.tasks.append(added)
        _note(added, plan, "added: the request asks for a document and no "
                           "task produced one")
        writers = [added]

    # -- 7 + 8: writers go last, read everything, and nothing waits on them ----
    if writers:
        producers = [t for t in plan.tasks if t.agent != WRITER]
        plan.tasks = producers + writers
        for task in producers:
            inverted = [d for d in task.depends_on
                        if any(w.id == d for w in writers)]
            if inverted:
                task.depends_on = [d for d in task.depends_on
                                   if d not in inverted]
                _note(task, plan, f"removed dependency on writing task(s) "
                                  f"{', '.join(inverted)}: nothing waits on "
                                  f"the final document")
        final = writers[-1]
        missing = [t.id for t in producers if t.id not in final.depends_on]
        if missing:
            final.depends_on = list(final.depends_on) + missing
            _note(final, plan, f"now reads {', '.join(missing)}: the final "
                               f"document draws on every result")

    # -- 9: cycles, and anything else pointing the wrong way -------------------
    _break_cycles(plan)

    # -- size ------------------------------------------------------------------
    if len(plan.tasks) > MAX_TASKS:
        extra = plan.tasks[MAX_TASKS - 1:-1] if writers else plan.tasks[MAX_TASKS:]
        for task in extra:
            plan.tasks.remove(task)
            plan.notes.append(f"{task.id}: dropped, the plan had more than "
                              f"{MAX_TASKS} tasks")
        for task in plan.tasks:
            task.depends_on = [d for d in task.depends_on
                               if any(t.id == d for t in plan.tasks)]

    _renumber(plan)

    # -- 10: the formats travel with the writing task --------------------------
    writers = [t for t in plan.tasks if t.agent == WRITER]
    if writers and formats:
        final = writers[-1]
        final.exports = list(formats)
        named = formats_wanted(final.instruction)
        if not set(formats) <= set(named):
            final.instruction = (f"{final.instruction.rstrip('.')}. Save it as "
                                 f"{', '.join(f.upper() for f in formats)}.")

    if plan.notes:
        plan.source = f"{plan.source}+doctor"
    return plan
