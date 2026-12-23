"""A plan built from the goal's own words, with no model at all.

Used when the planning model is unreachable or returns nothing usable three
times running. It is not clever and it does not try to be: it reads which
kinds of work the goal asks for, puts them in the order work naturally flows
-- read the inputs, look things up, think, build, write -- and hands each one
the whole goal with a note saying which part is its job.

That order is the same one the doctor enforces on a model's plan, so a plan
from here and a repaired plan from the model have the same shape. A person
whose Ollama is down still gets their code and their document; they just get
a plan that was not tailored to their sentence.
"""

from __future__ import annotations

import re
from typing import List, Sequence

from ..agents.deliverables import formats_wanted
from .deliverable import (CODE, DOCUMENT, classify, clauses, document_formats,
                          is_save_only, mentions_file)
from .planner import DraftPlan, DraftTask

_DATA_EXT = re.compile(r"\.(?:csv|tsv|xlsx|xls|json|jsonl|parquet)\b", re.I)
_READ_EXT = re.compile(r"\.(?:pdf|docx|doc|pptx|png|jpe?g|gif|bmp|tiff?|webp)\b",
                       re.I)

_RESEARCH = re.compile(
    r"\b(?:research|latest|current|recent|news|sources?|citations?|papers?|"
    r"look up|find out|find information|search the web|what is happening|"
    r"price of|prices|market|github|jira|slack)\b|\b[\w-]+/[\w.-]+ (?:repo|"
    r"repository)\b", re.I)
_REASON = re.compile(
    r"\b(?:compare|recommend|decide|choose|which is better|pros and cons|"
    r"trade-?offs?|evaluate|solve|calculate|compute|work out|how many|"
    r"how much|when does|prove|should (?:i|we))\b", re.I)
_ANALYSE = re.compile(r"\b(?:analy[sz]e|statistics|average|totals?|trend|"
                      r"chart|plot|graph|group by|top \d+)\b", re.I)
_EXPLAIN = re.compile(r"^\s*(?:explain|describe|what is|what are|how does|"
                      r"how do|tell me about|summari[sz]e)\b", re.I)


def plan_from_goal(goal: str, uploads: Sequence[str] = (), *,
                   files_read: Sequence[str] = ()) -> DraftPlan:
    """A plan from the goal's wording.

    ``files_read`` names the uploads the file reader already read as text.
    Their content reaches every agent, so a request that turns a document into
    code or into another document needs no separate reading task; one that
    only asks a question about the document still goes to the vision agent,
    which finds and cites the answer.
    """
    text = goal.strip()
    names = " ".join(str(u) for u in uploads)
    blob = f"{text} {names}"

    wants_code = wants_doc = False
    for clause in clauses(text) or [text]:
        kind = classify(clause)
        wants_code |= kind == CODE
        wants_doc |= kind == DOCUMENT or is_save_only(clause)
    formats = document_formats(text)
    wants_doc |= bool(formats)

    has_data = bool(_DATA_EXT.search(blob))
    has_doc_input = bool(_READ_EXT.search(names)) or (
        bool(_READ_EXT.search(text)) and mentions_file(text)
        and not re.search(r"\b(?:generate|create|make|produce|save|export)\b"
                          r"[^.]*\bpdf\b", text, re.I))
    read_names = {str(n).lower() for n in files_read}
    doc_uploads = [str(u).replace("\\", "/").rsplit("/", 1)[-1].lower()
                   for u in uploads if _READ_EXT.search(str(u))]
    already_read = bool(doc_uploads) and all(n in read_names for n in doc_uploads)
    if has_doc_input and already_read and (wants_code or wants_doc):
        has_doc_input = False
    wants_research = bool(_RESEARCH.search(text)) and not (has_data or
                                                           has_doc_input
                                                           or already_read)
    wants_reasoning = bool(_REASON.search(text)) and not (wants_code or
                                                          has_data)

    tasks: List[DraftTask] = []

    def add(agent: str, role: str) -> DraftTask:
        task = DraftTask(id=f"T{len(tasks) + 1}", agent=agent,
                         instruction=f"{role} The request: {text}",
                         depends_on=[])
        tasks.append(task)
        return task

    if has_data:
        add("data_analysis_agent",
            "Analyse the provided data file as the request asks.")
    if has_doc_input:
        add("vision_agent",
            "Read the provided document and extract what the request needs.")
    if wants_research:
        add("research_agent",
            "Find the information this request needs, with sources.")
    if wants_reasoning:
        thinker = add("reasoning_agent",
                      "Work out the comparison, decision or answer the "
                      "request asks for.")
        thinker.depends_on = [t.id for t in tasks if t is not thinker]
    if wants_code:
        coder = add("coding_agent",
                    "Write the code this request asks for, in the language it "
                    "names (Python if it names none). Write only the code; "
                    "another agent writes any documentation.")
        coder.depends_on = [t.id for t in tasks
                            if t is not coder and t.agent == "research_agent"]

    if wants_doc or not tasks:
        if not tasks and not _EXPLAIN.search(text) and _REASON.search(text):
            add("reasoning_agent", "Answer this request.")
        else:
            save = (f" Save it as {', '.join(f.upper() for f in formats)}."
                    if formats else "")
            writer = add("writing_agent",
                         "Write the document this request asks for, using "
                         f"the results of the earlier tasks.{save}")
            writer.depends_on = [t.id for t in tasks if t is not writer]
            writer.exports = list(formats)

    return DraftPlan(tasks=tasks, source="heuristic",
                     notes=["planned from the goal's wording without a model"])
