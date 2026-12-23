import re
from typing import Dict, List
from ..models.task import Task
import logging

logger = logging.getLogger(__name__)

from ..tools import TOOL_IDS
from ..config import settings
# The capability vocabulary is derived from the agents that publish it, so
# the planner, the gate and the scheduler cannot disagree about what exists.
from ..agents.capabilities import (
    CAPABILITY_ALIASES, agents_that_write_documents, canonical,
    published_capabilities)
from ..agents.deliverables import asks_for_a_file, formats_wanted


#: The decomposer stamps every task with the same 300s timeout, which is shorter
#: than what some agents are configured to spend on one task. The coding agent may
#: make one generation call, CODING_MAX_REPAIRS repair calls, one test-generation
#: call and CODING_MAX_TEST_REPAIRS test-repair calls, each bounded by
#: CODING_LLM_TIMEOUT, and then run the code in the sandbox. With the defaults that
#: is well over 300s of entirely legitimate work, so the scheduler killed the task
#: mid-repair, retried it, and killed it again -- "Execution timed out after 300s",
#: twice, with everything downstream blocked behind it.
#:
#: These are derived from the same settings the agents read, so raising a model
#: timeout in .env raises the task budget with it instead of silently guaranteeing
#: a timeout.
DEFAULT_TASK_TIMEOUT = 300


def _coding_budget() -> int:
    """Long enough for the coding agent's worst honest case, and no longer.

    Deliver mode makes one generation call and at most one repair, and never
    generates tests -- so the strict-mode budget of nineteen minutes would keep
    a wedged task alive for three times as long as it can usefully run.
    """
    if (settings.CODING_DELIVERY or "deliver").strip().lower() == "deliver":
        calls = 1 + settings.CODING_DELIVER_REPAIRS
        if settings.CODING_DELIVER_TESTS:
            calls += 1 + settings.CODING_MAX_TEST_REPAIRS
    else:
        calls = 2 + settings.CODING_MAX_REPAIRS + settings.CODING_MAX_TEST_REPAIRS
    sandbox = settings.SANDBOX_TIMEOUT * 2  # the program, then its tests
    budget = calls * settings.CODING_LLM_TIMEOUT + sandbox
    # A primary call that stalls is not retried on the same model; the
    # fallback coder takes over. That call needs room inside the task's
    # budget too, or the scheduler kills a task that is recovering.
    fallback = (getattr(settings, "CODING_FALLBACK_MODEL", "") or "").strip()
    if fallback and fallback != settings.CODING_LLM_MODEL:
        budget += max(settings.CODING_LLM_TIMEOUT, 480.0)
    return int(budget)


def timeout_for(agent_type: str) -> int:
    """A task timeout the named agent can actually finish inside."""
    budgets = {
        "coding_agent": _coding_budget(),
        # Searching, fetching pages and reading them, then answering.
        "research_agent": 900,
        # Rasterising pages and running the vision model over each one.
        "vision_agent": 900,
        "data_analysis_agent": 600,
        # Authoring a full document is one long generation (~2,000 tokens at
        # ~17 tokens/s on the 3B text model), possibly retried once, with the
        # reporter as a fallback behind it.
        "writing_agent": 900,
        "reasoning_agent": 600,
    }
    return max(DEFAULT_TASK_TIMEOUT, budgets.get(agent_type, DEFAULT_TASK_TIMEOUT))


def tools_for(agent_type: str, task: Task, user_goal: str = "") -> List[str]:
    """The task's required tools, plus any the task plainly cannot run without.

    Only ever adds; a tool the plan asked for is never taken away. The agent's own
    ``optional_tools`` still decide whether it is usable, so a grant the agent does
    not accept costs nothing.
    """
    granted = list(getattr(task, "required_tools", None) or [])

    # A task that names a file format needs the tool that writes one. The
    # decomposer is a language model deciding ``required_tools``, and it
    # routinely omits ``document_export`` from the one task that cannot do its
    # job without it -- the run that prompted this asked for ``python_executor``
    # and ``file_writer`` for a task whose whole description was "Generate a
    # professionally formatted PDF report". The grant is added deterministically
    # after the model has had its say, and only ever adds.
    #
    # The format words come from ``agents/deliverables`` rather than a pattern
    # written here, which listed pdf/docx/html and silently missed every request
    # for a spreadsheet.
    if agent_type in agents_that_write_documents():
        text = " ".join(filter(None, [task.description or "",
                                      getattr(task, "expected_output", "") or "",
                                      user_goal or ""]))
        if asks_for_a_file(text) and "document_export" not in granted:
            granted.append("document_export")

    return [tool for tool in granted if tool in TOOL_IDS]


#: The tools the decomposer offers the model. Taken from the tools that are actually
#: built, never written out by hand: this list used to include a ``webpage_reader``
#: that was never implemented, and a task that asked for it could not be routed to
#: any agent, because the scheduler gates routing on required tools. The run failed
#: with "No capable agent found" for work the research agent handles perfectly well.
CONTROLLED_TOOLS = list(TOOL_IDS)


class AgentCapabilityRegistry:
    """What each agent can do, read from the agents themselves.

    This used to be a table written out by hand beside the planner. It drifted:
    28 of its 49 words were published by no agent, so a task stamped with them
    matched nothing and the capability gate -- which reads the agents -- called
    perfectly ordinary work impossible. See ``agents/capabilities.py``.

    Each agent's entry is its published capabilities plus any alias that resolves
    to one of them, so the fuzzy scoring below still recognises the looser words a
    language model reaches for ("pandas", "image_analysis") and credits them to
    the agent that actually serves them.
    """

    def __init__(self):
        published = published_capabilities()
        registry: Dict[str, List[str]] = {}
        for agent_id, caps in published.items():
            registry[agent_id] = list(caps)
        # An alias is credited to whichever agent publishes what it resolves to.
        for alias, target in CAPABILITY_ALIASES.items():
            for agent_id, caps in published.items():
                if target in caps and alias not in registry[agent_id]:
                    registry[agent_id].append(alias)
        self.registry = registry

    def get_capabilities(self, agent_type: str) -> List[str]:
        return self.registry.get(agent_type, [])

    def all_agent_types(self) -> List[str]:
        return list(self.registry.keys())

    def controlled_vocabulary(self) -> List[str]:
        """The words the decomposer may choose from: published capabilities only.

        Aliases are understood on the way in but never offered on the way out.
        Offering them is what produced plans full of words no agent publishes.
        """
        vocab: List[str] = []
        for caps in published_capabilities().values():
            for c in caps:
                if c not in vocab:
                    vocab.append(c)
        return vocab


#: Keywords are matched as whole words, never as substrings.
#:
#: They used to be matched with ``in``, and it decided real runs. "description"
#: contains "script"; "implementation" contains "implement"; "codebase" and
#: "encoded" contain "code". Since a task's expected output is very often
#: written as "A description", almost any task whose capabilities the
#: decomposer omitted picked up the coding agent's +4 intent bonus -- which is
#: how writing tasks ended up on the coding agent.
def _keyword_pattern(words: List[str]) -> "re.Pattern":
    escaped = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)


class AgentSelector:
    #: What each agent's work sounds like in a person's own words.
    #:
    #: These are deliberately generous. A word missing here is not a small
    #: matter: a task matching nothing scores zero everywhere and falls through
    #: to the reasoning agent, which is how "Read the uploaded contract PDF"
    #: and "Draw a bar chart of revenue" were both handed to a reasoner.
    DESCRIPTION_KEYWORDS: Dict[str, List[str]] = {
        "coding_agent": [
            "program", "programme", "python", "script", "code", "function",
            "implement", "debug", "bug", "compile", "algorithm", "class",
            "module", "unit test", "refactor", "library", "snippet",
            "codebase", "runnable", "executable",
        ],
        "research_agent": [
            "research", "search", "look up", "find out", "news", "web",
            "internet", "price of", "latest", "sources", "citation",
            "citations", "paper", "papers", "study", "studies", "publication",
            "literature", "competitor", "competitors", "market", "online",
            "credible", "current", "recent",
        ],
        "data_analysis_agent": [
            "calculate", "compute", "statistics", "statistical", "dataset",
            "data set", "csv", "spreadsheet", "excel", "workbook",
            "percentage", "average", "mean", "median", "sum", "total",
            "correlation", "trend", "aggregate", "group by", "chart", "plot",
            "graph", "histogram", "distribution", "outlier", "outliers",
            "profile", "tabular", "rows", "columns", "analyse data",
            "analyze data", "analyse the data", "analyze the data",
        ],
        "vision_agent": [
            # Verbs and nouns of *reading* something. Bare "pdf" and "document"
            # are deliberately absent: "generate a PDF" is the writing agent's
            # work, and the two phrases differ only by the verb.
            "image", "photo", "picture", "screenshot", "scan", "scanned",
            "ocr", "read the", "extract from", "extract the text",
            "invoice", "receipt", "slide", "slides", "uploaded document",
            "uploaded pdf", "attached pdf", "attached document", "page",
            "pages", "diagram", "figure",
        ],
        "reasoning_agent": [
            "compare", "recommend", "decide", "evaluate", "rank", "choose",
            "choose the best", "prioritise", "prioritize", "trade-off",
            "tradeoff", "pros and cons", "explain", "explain why", "reason",
            "infer", "deduce", "justify", "assess", "weigh", "conclude",
            "consistent", "verify", "check whether", "solve", "prove",
        ],
        "writing_agent": [
            "report", "article", "blog", "summarize", "summarise", "summary",
            "document", "essay", "documentation", "readme", "release notes",
            "memo", "draft", "newsletter", "executive summary", "minutes",
            "proposal", "write up", "write-up", "writeup", "narrative",
            "compose", "rewrite", "edit",
        ],
    }

    # Deliverable-oriented words that strongly imply code must be produced.
    CODING_INTENT = ["program", "script", "code", "implement", "function",
                     "debug", "bug", "compile", "algorithm"]

    #: Verbs that put the task *about* its subject rather than making it.
    #:
    #: "Explain how the algorithm works" and "Summarise what the program does"
    #: both carry a coding noun, and the +4 intent bonus sent both to the
    #: coding agent -- which then writes code nobody asked for instead of the
    #: prose that was. The same distinction the capability gate draws between
    #: doing a thing and writing about it.
    FRAMING_VERBS = [
        "explain", "explains", "describe", "describes", "summarise",
        "summarize", "summarising", "summarizing", "document", "documenting",
        "documentation", "write up", "write-up", "report on", "outline",
        "discuss", "review", "comment on", "walk through", "overview",
        "introduce", "teach",
    ]

    #: Things that are written, not built.
    #:
    #: A verb is not always there to catch it: "Produce release notes for the
    #: parser" has no framing verb, and under the goal "Implement a parser and
    #: produce release notes" the goal's "implement" handed it to the coding
    #: agent. Naming the deliverable is just as clear a statement of what the
    #: task is as naming the act.
    PROSE_DELIVERABLES = [
        "readme", "release notes", "report", "article", "blog", "essay",
        "memo", "newsletter", "minutes", "proposal", "summary",
        "documentation", "write-up", "writeup", "narrative", "changelog",
        "user guide", "manual",
    ]

    CAP_WEIGHT = 2.0
    DESC_WEIGHT = 1.0
    CODING_INTENT_BONUS = 4.0

    #: Weight for keywords found in the user's overall goal rather than in the task.
    #:
    #: The goal is worth consulting -- "write a Python program that..." names the
    #: deliverable once, not in every subtask -- but it is the same text for every
    #: task in the plan, so scoring it at full weight stamps the goal's keyword
    #: profile onto all of them. Under "Write a code ... prepare a documentation ...
    #: save it as PDF", a task to read a spec and extract an API scored higher for
    #: coding_agent, on the strength of "code" and "python" in the goal, than for the
    #: vision agent whose declared capability it actually matched. A quarter weight
    #: keeps the goal as a tiebreak without letting it outvote the task itself.
    GOAL_DESC_WEIGHT = 0.25

    def __init__(self):
        self.registry = AgentCapabilityRegistry()

    @staticmethod
    def _tokens(text: str) -> set:
        return {t for t in re.split(r"[_\s]+", text.lower()) if len(t) >= 4}

    def _capability_score(self, required: set, caps: set) -> float:
        score = 0.0
        for r in required:
            if r in caps:
                score += 1.0
                continue
            matched = False
            for c in caps:
                if len(r) >= 4 and len(c) >= 4 and (r in c or c in r):
                    score += 0.75
                    matched = True
                    break
            if matched:
                continue
            r_tokens = self._tokens(r)
            for c in caps:
                if r_tokens & self._tokens(c):
                    score += 0.5
                    break
        return score

    @classmethod
    def _patterns(cls) -> Dict[str, "re.Pattern"]:
        """One compiled whole-word matcher per agent, built once."""
        cached = cls.__dict__.get("_KEYWORD_PATTERNS")
        if cached is None:
            cached = {agent: _keyword_pattern(words)
                      for agent, words in cls.DESCRIPTION_KEYWORDS.items()}
            cls._KEYWORD_PATTERNS = cached
        return cached

    @classmethod
    def _framing(cls) -> "re.Pattern":
        """Words saying the task produces prose about a thing, not the thing."""
        cached = cls.__dict__.get("_FRAMING_PATTERN")
        if cached is None:
            cached = _keyword_pattern(cls.FRAMING_VERBS + cls.PROSE_DELIVERABLES)
            cls._FRAMING_PATTERN = cached
        return cached

    @classmethod
    def _coding_intent(cls) -> "re.Pattern":
        cached = cls.__dict__.get("_CODING_INTENT_PATTERN")
        if cached is None:
            cached = _keyword_pattern(cls.CODING_INTENT)
            cls._CODING_INTENT_PATTERN = cached
        return cached

    def _description_score(self, text: str, agent_type: str) -> float:
        """How many of an agent's words appear in ``text``, counted once each.

        Distinct words, not occurrences: a description that says "report" three
        times is not three times more a writing task.
        """
        pattern = self._patterns().get(agent_type)
        if pattern is None:
            return 0.0
        return float(len({m.group(0).lower()
                          for m in pattern.finditer(text or "")}))

    def select_agent(self, task: Task, user_goal: str = "") -> str:
        """Select the best agent for a task.

        Scoring combines:
          1. fuzzy capability match (weight 2.0)
          2. keyword match over user goal + task text (weight 1.0)
          3. a coding-intent bonus when the goal/text promises code as a deliverable
        Falls back to reasoning_agent only when no signal exists at all.
        """
        required = {c.lower().strip() for c in task.required_capabilities if c and c.strip()}
        # The task's own wording and the user's overall goal are scored separately.
        # The goal is identical for every task in the plan, so it is a weak signal
        # about any one of them; see GOAL_DESC_WEIGHT.
        # `inputs` is deliberately absent. It describes what the task *consumes*,
        # which is a description of the work somebody else did. Scoring it as if
        # it described this task attributes the upstream agent's job to this one,
        # and it decided a real run: "Generate a professionally formatted PDF
        # report with citations", whose inputs included "Research gaps identified
        # in the AI field", scored research_agent 3.50 against writing_agent 3.25
        # -- on the word "Research" in a list of things it was being handed. The
        # research agent then answered the instruction as a research question and
        # the run produced no PDF at all. What a task does is said by its
        # description, its objective and what it is expected to produce.
        task_text = " ".join([task.description, task.objective,
                              task.expected_output]).lower()
        goal_text = (user_goal or "").lower()
        text = f"{goal_text} {task_text}"

        scores: Dict[str, float] = {}
        for agent_type in self.registry.all_agent_types():
            caps = {c.lower() for c in self.registry.get_capabilities(agent_type)}
            cap_score = self._capability_score(required, caps) if required else 0.0
            desc_score = (
                self.DESC_WEIGHT * self._description_score(task_text, agent_type)
                + self.GOAL_DESC_WEIGHT * self._description_score(goal_text, agent_type)
            )
            scores[agent_type] = self.CAP_WEIGHT * cap_score + desc_score

        # The coding bonus is large enough (4.0) to beat any capability match, so it
        # must be earned by the task, not inherited from the goal.
        #
        # `text` includes the user goal, which is what the bonus was written for:
        # "write a Python program that..." puts the intent in the goal and not in the
        # subtasks. But applying it from the goal unconditionally gave *every* subtask
        # of a coding-flavoured goal +4 to coding_agent. On "Write a code to design an
        # LRU cache, prepare a documentation on it & save it as PDF", the task "Write
        # a documentation on the LRU Cache" -- which declares the `writing` capability
        # -- scored 6.0 for coding_agent against 3.0 for writing_agent, so the coding
        # agent wrote the docs and the run produced no document at all.
        #
        # So: the task's own wording earns the bonus outright; the goal earns it only
        # for a task that declares no capabilities to judge it by, which is the case
        # the bonus was introduced to rescue.
        # ...and only for a task that is plausibly a coding task to begin with. The
        # keywords are matched as substrings, so "write documentation for the LRU
        # cache code" trips on "code" and the +4 sent a writing task to the coding
        # agent even though it declared the `writing` capability. A task that
        # declares capabilities has already said what kind of work it is; the bonus
        # exists for tasks that have not.
        coding_caps = {c.lower() for c in self.registry.get_capabilities("coding_agent")}
        eligible = (not required) or bool(required & coding_caps)
        if eligible:
            intent = self._coding_intent()
            framed = bool(self._framing().search(task_text))
            if intent.search(task_text) and not framed:
                scores["coding_agent"] += self.CODING_INTENT_BONUS
            elif intent.search(task_text) and framed:
                # The coding words are the subject, not the deliverable. The
                # agent's ordinary keyword score still stands, so a task that
                # really is both ("debug it and explain the fix") can still win
                # on its own words -- it just does not get a bonus that no
                # other agent can outscore.
                logger.info("[AGENT_SELECTOR] %s talks about code rather than "
                            "producing it; no coding bonus", task.task_id)
            elif not required and intent.search(goal_text) and not framed:
                # The goal is the same text for every task in the plan, so a
                # coding-flavoured goal would otherwise hand +4 to *every*
                # subtask that declared no capabilities -- "Write the README",
                # "Summarise what it does", "Explain how it works" all went to
                # the coding agent under "Write a Python LRU cache and document
                # it". The goal may only speak for a task that says nothing
                # about itself, which is the case the bonus was added for.
                scores["coding_agent"] += self.CODING_INTENT_BONUS

        best_agent = max(scores, key=lambda k: scores[k])
        if scores[best_agent] <= 0.0:
            best_agent = "reasoning_agent"
            logger.info(f"[AGENT_SELECTOR] {task.task_id}: no capability/keyword signal; "
                        f"defaulting to reasoning_agent")
        else:
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            logger.info(f"[AGENT_SELECTOR] {task.task_id} -> {best_agent} | " +
                        ", ".join(f"{k}={v:.2f}" for k, v in ranked if v > 0))

        return self._honour_the_deliverable(task, best_agent)

    def _honour_the_deliverable(self, task: Task, best_agent: str) -> str:
        """A task whose output is a file goes to an agent that can write one.

        Scoring cannot settle this. "Generate a professionally formatted PDF
        report with citations" declares ``document_generation`` and ``citation``;
        the writing agent publishes the first and the research agent the second,
        so they tie on capabilities and a stray keyword decides it. That is how a
        five-task run finished "done" having produced no PDF: the research agent
        read the instruction as a question and answered *"No, the evidence does
        not support generating a professionally formatted PDF report."*

        Whether an agent can write a file is not a matter of degree, so it is not
        scored. If the task asks for one and the winner cannot produce one, the
        work goes to an agent that can.
        """
        able = agents_that_write_documents()
        if not able or best_agent in able:
            return best_agent
        # Code that *produces* a PDF is still code; see the scheduler's copy.
        from .deliverable import CODE, classify
        if classify(task.description or "") == CODE:
            return best_agent
        wanted = formats_wanted(task.description or "",
                                getattr(task, "expected_output", "") or "")
        if not wanted:
            return best_agent
        logger.info(
            "[AGENT_SELECTOR] %s asks for %s, which %s cannot produce. "
            "Routing it to %s.", task.task_id, "/".join(wanted), best_agent,
            able[0])
        return able[0]