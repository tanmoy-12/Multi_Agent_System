"""The capability vocabulary, read from the agents that publish it.

Every agent declares ``capabilities``. Three separate pieces of the system then
ask "can anything here do X?":

* the **decomposer**, which is told to pick ``required_capabilities`` only from a
  controlled vocabulary;
* the **planning selector**, which scores agents against those capabilities to
  choose an ``agent_type``;
* the **capability gate**, which marks a task UNSUPPORTED when *no* agent
  publishes *any* capability the task declares.

Until this module existed, the first two read a hand-written table in
``planning/agent_selector.py`` while the third read the agents themselves. The
two had drifted badly: 28 of the 49 words offered to the decomposer were
published by no agent at all, and 57 capabilities the agents really do publish
were never offered. The consequences were not cosmetic.

* The decomposer, obeying its instructions, stamped a photo task with
  ``["image_analysis", "computer_vision"]``. Neither word appears on any agent,
  so the gate declared the work impossible -- with the vision agent registered
  and idle. Five of six probe tasks over the old vocabulary came back
  "this system cannot do that".
* The scheduler's selector grew a layer of overrides to survive the same drift;
  its comments name ``algorithm_implementation`` as a word "no agent publishes".

So the vocabulary is derived here, from the agent classes, and the old words are
kept as **aliases** that resolve to a capability something really publishes. A
saved plan, a test, or a model that still says ``pandas`` keeps routing to the
data analysis agent; it no longer routes to nobody.

Capability lists are class attributes, so nothing is instantiated to read them
and this module stays cheap to import.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Set, Tuple

from .analysis.analysis_agent import DataAnalysisAgent
from .coding.coding_agent import CodingAgent
from .reasoning import ReasoningAgent
from .research import ResearchAgent
from .vision.vision_agent import VisionAgent
from .writing import WritingAgent

#: Every agent class the system builds. ``runtime.build_agent_registry`` registers
#: exactly these; a seventh agent added there and not here would be invisible to
#: the decomposer, so the test suite checks the two agree.
AGENT_CLASSES = (
    ResearchAgent,
    ReasoningAgent,
    WritingAgent,
    CodingAgent,
    VisionAgent,
    DataAnalysisAgent,
)


#: Looser words that mean a capability some agent does publish.
#:
#: The left-hand side is what a plan, a test or a language model might say; the
#: right-hand side must appear in ``all_capabilities()``, which the test suite
#: enforces. Every entry here was in the old hand-written vocabulary, where it
#: matched no agent and therefore routed nowhere.
CAPABILITY_ALIASES: Dict[str, str] = {
    # coding
    "coding": "code_generation",
    "programming": "code_generation",
    "scripting": "code_generation",
    "algorithm_implementation": "code_generation",
    "refactoring": "debugging",
    "code_review": "debugging",
    "unit_testing": "test_generation",
    # research
    "research": "web_research",
    "search": "web_search",
    "price_search": "web_search",
    "information_extraction": "fact_extraction",
    "news_lookup": "news_retrieval",
    "web_browsing": "web_research",
    # vision / documents
    "image_analysis": "image_understanding",
    "computer_vision": "vision",
    "photo_inspection": "image_understanding",
    "file_reading": "reading",
    "question_answering": "document_qa",
    # data analysis
    "pandas": "tabular_analysis",
    "data_processing": "data_analysis",
    "calculation": "descriptive_statistics",
    "compute": "descriptive_statistics",
    "analytics": "data_analysis",
    "csv_processing": "csv_analysis",
    "charting": "data_analysis",
    "chart_generation": "data_analysis",
    "visualization": "data_analysis",
    "visualisation": "data_analysis",
    # reasoning
    "math": "mathematical_reasoning",
    "logic": "logical_reasoning",
    "planning": "reasoning",
    "comparison": "analysis",
    "evaluation": "reasoning",
    "recommendation": "reasoning",
    "decision_making": "reasoning",
    "ranking": "reasoning",
    # writing
    "summarisation": "summarization",
    "text_summarization": "summarization",
}


#: The agent ids themselves. A decomposing model shown the vocabulary grouped by
#: agent will sometimes write the group label instead of a word from the group --
#: ``required_capabilities: ["reasoning_agent", "writing_agent"]``. That is a plain
#: routing instruction, not a capability nobody has, and the gate must not read it
#: as one: a live run was declared impossible ("cannot do anything needing
#: reasoning_agent, writing_agent") for a task the planner had already routed to
#: the data analysis agent.
AGENT_IDS = frozenset(cls.agent_id for cls in AGENT_CLASSES)


def named_agents(capabilities: Iterable[str]) -> Set[str]:
    """Any registered agent id appearing among these words, packed or not."""
    words = {str(c).strip().lower() for c in capabilities or []}
    for entry in capabilities or []:
        for part in re.split(r"[,;/|:]+", str(entry or "")):
            words.add(part.strip().lower())
    return words & AGENT_IDS


def published_capabilities() -> Dict[str, List[str]]:
    """``agent_id`` -> the capabilities that agent declares, lowercased."""
    return {
        cls.agent_id: [str(c).lower() for c in (cls.capabilities or [])]
        for cls in AGENT_CLASSES
    }


def all_capabilities() -> Set[str]:
    """Every capability any registered agent publishes."""
    covered: Set[str] = set()
    for caps in published_capabilities().values():
        covered.update(caps)
    return covered


def canonical(capability: str) -> str:
    """The published capability this word means, or the word itself.

    An unknown word is returned unchanged rather than dropped: the gate has to be
    able to tell "nobody publishes this" from "this resolved to something", and a
    silent drop would make an impossible task look like a capability-free one,
    which routes to the first agent with the right tools.
    """
    word = str(capability or "").strip().lower()
    return CAPABILITY_ALIASES.get(word, word)


def resolve(capabilities: Iterable[str]) -> Set[str]:
    """Canonical forms of the given capabilities, empties dropped.

    Entries are unpacked first (see ``split_capabilities``), so a plan that crams
    four capabilities into one string resolves to the same four words as a plan
    that listed them properly.
    """
    return {c for c in (canonical(x) for x in split_capabilities(capabilities)) if c}


def vocabulary_for_prompt() -> str:
    """The vocabulary as the decomposer sees it: capability words, nothing else.

    This was briefly grouped under the agent that publishes each word, on the
    reasoning that the vocabulary *is* a routing table. Two live runs showed why
    that is the wrong thing to put in front of a model filling a capability field:

    * one wrote the group labels as the values --
      ``required_capabilities: ["reasoning_agent", "writing_agent"]``;
    * the next copied a whole group line into a single string --
      ``["data_analysis_agent: aggregation, data_analysis, descriptive_statistics"]``.

    Both killed the task. A model shown an agent name beside the field will put
    the agent name in the field, so no agent name appears here at all. Which agent
    serves a word is the selector's job, and it reads the same table from code.

    The defences in the gate and the selector stay regardless: ``named_agents``
    and ``split_capabilities`` read either slip back into something routable,
    because the next model will find a new way to garble it.
    """
    return ", ".join(sorted(all_capabilities()))


#: Separators a model uses when it crams several capabilities into one string.
_CAPABILITY_SPLIT = re.compile(r"[,;/|]+")


def split_capabilities(capabilities: Iterable[str]) -> List[str]:
    """One word per entry, however the producer packed them.

    A decomposer emitted ``["data_analysis_agent: aggregation, data_analysis,
    descriptive_statistics, data_profiling"]`` -- four real capabilities and an
    agent name in a single string. Read whole it matched nothing and the task was
    declared impossible; split, every part is recognised.

    A label before a colon is dropped along with the colon, since that is how the
    packing happens, but only when what follows it is non-empty.
    """
    words: List[str] = []
    for entry in capabilities or []:
        for part in _CAPABILITY_SPLIT.split(str(entry or "")):
            part = part.strip()
            if ":" in part:
                head, _, tail = part.partition(":")
                part = tail.strip() or head.strip()
            part = part.strip().lower()
            if part and part not in words:
                words.append(part)
    return words


#: The tool that turns a document into a file somebody can open.
DOCUMENT_EXPORT_TOOL = "document_export"


def agents_that_write_documents() -> Tuple[str, ...]:
    """Agent ids that can hand over a PDF, Word file or spreadsheet.

    Read from the agents' own tool lists rather than named here, so that giving
    ``document_export`` to another agent routes document work to it without
    anybody remembering to update a second list.

    This exists because capability scoring could not settle the question. A task
    to "Generate a professionally formatted PDF report with citations" declares
    ``document_generation`` and ``citation``; the writing agent publishes the
    first and the research agent the second, so the two tied on capabilities and
    the tie was broken by a keyword. The research agent won, answered the
    instruction as though it were a research question, and the run finished with
    no PDF. Whether an agent can write a file is not a matter of degree.
    """
    able = []
    for cls in AGENT_CLASSES:
        tools = set(getattr(cls, "supported_tools", None) or [])
        tools |= set(getattr(cls, "optional_tools", None) or [])
        if DOCUMENT_EXPORT_TOOL in tools:
            able.append(cls.agent_id)
    return tuple(able)
