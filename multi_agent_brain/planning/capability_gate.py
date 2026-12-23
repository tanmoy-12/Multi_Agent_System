"""What this system cannot do, named before it pretends otherwise.

No set of agents covers everything a person might ask for. Six agents here can
search, read, reason, analyse, code and write. None of them can book a flight,
send an email, call a bank, or press a button in somebody's CRM.

Until now a task like that did not announce itself. The planner scores every
agent against the task, and when nothing scores it falls back to
``reasoning_agent`` -- which duly produces several paragraphs about booking a
flight and reports success. The run is green, the user has nothing, and nowhere
in the output does it say the thing they asked for was never possible. That is
worse than a failure, because a failure at least invites a second look.

The gate makes the absence explicit:

* A task nothing can do is marked **unsupported**, not failed. A failure means
  "it broke, a retry might help". Unsupported means "this was never possible",
  and retrying it is just a slower way of saying no.
* Everything else in the plan still runs. One impossible task does not entitle
  the system to abandon the five it can do.
* Tasks that depend on an unsupported one are marked unsupported in turn, naming
  the task that stopped them -- "blocked" would suggest something went wrong
  upstream rather than that it was out of scope from the start.
* The gap is stated in the final answer, so the user always learns which parts
  were done, which were not, and why.

The check runs over the whole plan before the first task starts, so the user
learns the full extent of the gap at once rather than discovering it one task at
a time over several minutes.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

from ..agents.capabilities import AGENT_IDS, named_agents, resolve

logger = logging.getLogger(__name__)

#: Things people reasonably ask for that no agent here can do. Matched against
#: the task's own wording. This is not a blocklist -- it is an honesty list: each
#: entry names work that requires acting in the world rather than reading,
#: reasoning or writing about it.
#:
#: A phrase here only *contributes*; it never decides on its own, because
#: "write a function that sends an email" is a coding task and the word "send"
#: must not make it unsupported.
OUT_OF_SCOPE: Dict[str, str] = {
    "book a flight": "making bookings or reservations",
    "book a hotel": "making bookings or reservations",
    "book a table": "making bookings or reservations",
    "make a reservation": "making bookings or reservations",
    "send an email": "sending email or messages",
    "send email": "sending email or messages",
    "send a message": "sending email or messages",
    "send a text": "sending email or messages",
    # The decomposer's own `required_capabilities` caught "Send the PDF
    # documentation to the team via email", but only because it happened to
    # declare an `email` capability. The wording should catch it too, so the
    # gate does not depend on the decomposer getting the declaration right.
    "via email": "sending email or messages",
    "by email": "sending email or messages",
    "email it": "sending email or messages",
    "email them": "sending email or messages",
    "email the": "sending email or messages",
    "post to": "posting to social media or external services",
    "post on": "posting to social media or external services",
    "tweet": "posting to social media or external services",
    "transfer money": "making purchases or payments",
    "text message": "sending email or messages",
    "schedule a meeting": "writing to a calendar",
    "to my calendar": "writing to a calendar",
    "to the calendar": "writing to a calendar",
    "calendar event": "writing to a calendar",
    "set a reminder": "writing to a calendar",
    "install ": "installing or configuring software on this machine",
    "deploy ": "deploying to a server or cloud service",
    "log in to": "signing in to an account on someone's behalf",
    "log into": "signing in to an account on someone's behalf",
    "sign in to": "signing in to an account on someone's behalf",
    "upload to": "uploading to an external service",
}

#: Acts that a bare word cannot distinguish from ordinary work.
#:
#: ``"order "`` as a substring matched "average order value", "descending order of
#: revenue", "purchase order numbers" and "in order to". ``"print "`` matched
#: "print the first ten rows of the dataframe" -- a task for the coding agent, which
#: the gate declared impossible. ``"call "`` matched "call the API endpoint". Eight
#: of thirteen ordinary tasks in a probe came back out of scope.
#:
#: These words only name an out-of-scope act when something real follows them, so
#: they are matched as patterns rather than substrings. Each still only
#: *contributes*: the framing guard below can still overrule it.
OUT_OF_SCOPE_PATTERNS: List[tuple] = [
    # Buying. "Buy the cheapest option you find" is an instruction to buy; "the
    # buy-side of the market" and "buy back shares in the simulation" are not.
    (re.compile(r"\bbuy\s+(?:a|an|the|me|us|some|this|that|\d)\b"),
     "making purchases or payments"),
    (re.compile(r"\bpurchase\s+(?:a|an|the|me|us|some|this|that|\d)\b"),
     "making purchases or payments"),
    (re.compile(r"\bplace\s+(?:an|the|my|our)\s+order\b"),
     "making purchases or payments"),
    # "Order a pizza" / "order 3 units", never "order value" or "order of".
    (re.compile(r"\border\s+(?:a|an|me|us|\d+)\s+\w"),
     "making purchases or payments"),
    (re.compile(r"\b(?:check\s*out|checkout)\s+(?:the\s+)?(?:cart|basket)\b"),
     "making purchases or payments"),
    # Paying. "Pay the invoice" yes; "pay attention to the nulls" no.
    (re.compile(r"\bpay\s+(?:the|my|our|for|a|an|off|\$|\d)\b"),
     "making purchases or payments"),
    # Phoning. "Call the bank" yes; "call the API endpoint", "call stack",
    # "call records" no.
    (re.compile(r"\bcall\s+(?:up\s+)?(?:the\s+|my\s+|our\s+)?"
                r"(?:bank|hotel|restaurant|shop|store|supplier|vendor|clinic|"
                r"doctor|office|helpline|hotline|number|them|him|her|me|us|"
                r"customer\s+support|support\s+line|\+?\d)"),
     "placing phone calls"),
    (re.compile(r"\bplace\s+(?:a|the)\s+(?:phone\s+)?call\b"),
     "placing phone calls"),
    (re.compile(r"\bgive\s+(?:them|him|her|us|\w+)\s+a\s+call\b"),
     "placing phone calls"),
    (re.compile(r"\bphone\s+(?:the|my|our|them|him|her|\+?\d)\b"),
     "placing phone calls"),
    # Printing on paper. "Print the rows" is stdout; a printer must be named.
    (re.compile(r"\bprint\s+(?:\w+\s+){0,4}?on\s+(?:the|my|our|a)\s+"
                r"(?:\w+\s+)?printer\b"),
     "printing to a physical printer"),
    (re.compile(r"\bprint\s+(?:it|this|them|the\s+\w+)?\s*out\b"),
     "printing to a physical printer"),
    (re.compile(r"\bprint\s+(?:a|the)?\s*(?:hard\s*cop(?:y|ies)|physical\s+cop(?:y|ies))\b"),
     "printing to a physical printer"),
    (re.compile(r"\bsend\s+(?:it|this|them|the\s+\w+)\s+to\s+(?:the|my|our)\s+printer\b"),
     "printing to a physical printer"),
]

#: Words that turn an out-of-scope phrase back into ordinary work: the task is
#: about the thing, not doing the thing. Only counted when one appears *before*
#: the phrase, because it has to be the governing verb. "Send an email to the
#: team with the summary" is a request to send an email; the "summary" at the
#: end of it is the thing being sent, not what the task is.
_ABOUT_IT_NOT_DOING_IT = re.compile(
    r"\b(?:write|writing|draft|drafting|compose|generate|generating|code|coding|"
    r"implement|implementing|function|script|program|explain|explaining|"
    r"describe|describing|document|documenting|compare|comparing|research|"
    r"researching|analyse|analyze|analysing|analyzing|summar\w+|review\w*|"
    r"plan|planning|design|designing|template|example|how\s+to|guide|"
    # The verbs of ordinary analysis and debugging. Without them "Compute the
    # average order value" was read as an instruction to buy something.
    r"comput\w+|calculat\w+|count|counting|measur\w+|averag\w+|total|sum|"
    r"extract\w*|identif\w+|parse|parsing|sort|sorting|rank\w*|plot\w*|"
    r"chart\w*|trace|debug\w*|refactor\w*|test|testing|validat\w+|"
    r"verif\w+|list|listing|read|reading|find)\b",
    re.IGNORECASE)


@dataclass
class CapabilityGap:
    """One task this system cannot do, and why."""
    task_id: str
    reason: str
    #: The unsupported task this one waits on, when it is a knock-on.
    caused_by: Optional[str] = None

    @property
    def is_knock_on(self) -> bool:
        return self.caused_by is not None

    def as_dict(self) -> Dict[str, Any]:
        return {"task_id": self.task_id, "reason": self.reason,
                "caused_by": self.caused_by}

    def sentence(self, description: str = "") -> str:
        what = f"{self.task_id}" + (f" ({description})" if description else "")
        if self.caused_by:
            return (f"{what} was not attempted: it needs the result of "
                    f"{self.caused_by}, which this system cannot produce.")
        return f"{what} was not attempted: this system cannot do {self.reason}."


def _task_text(task: Any) -> str:
    parts = [getattr(task, "description", "") or ""]
    for attribute in ("objective", "expected_output"):
        value = getattr(task, attribute, "")
        if isinstance(value, str):
            parts.append(value)
    outputs = getattr(task, "outputs", None)
    if isinstance(outputs, (list, tuple)):
        parts.extend(str(item) for item in outputs)
    return " ".join(p for p in parts if p).lower()


def out_of_scope_reason(task: Any) -> Optional[str]:
    """What the task asks for that nothing here can do, or None.

    A task that merely *mentions* one of these is left alone: writing a script
    that sends an email is a coding task, and describing how to book a flight is
    a writing task. Only a task that asks for the act itself is out of scope.
    """
    text = _task_text(task)
    if not text:
        return None
    hits = [(text.index(phrase), reason)
            for phrase, reason in OUT_OF_SCOPE.items() if phrase in text]
    for pattern, reason in OUT_OF_SCOPE_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            hits.append((match.start(), reason))
    if not hits:
        return None
    hits.sort()
    position, reason = hits[0]

    framing = _ABOUT_IT_NOT_DOING_IT.search(text)
    if framing is not None and framing.start() < position:
        return None
    return reason


def covered_capabilities(agents: Iterable[Any]) -> Set[str]:
    """Every capability word the registered agents publish, lowercased."""
    covered: Set[str] = set()
    for agent in agents:
        for capability in getattr(agent, "capabilities", None) or []:
            covered.add(str(capability).lower())
    return covered


class CapabilityGate:
    """Decides which tasks in a plan this system cannot do.

    Constructed from the agents that actually exist, never from a hand-written
    vocabulary: a list of what the system can do, maintained separately from the
    agents that do it, drifts and then lies in whichever direction is worse.
    """

    def __init__(self, agents: Sequence[Any], agent_selector: Any = None):
        self.agents = list(agents)
        self.agent_selector = agent_selector
        self.covered = covered_capabilities(self.agents)

    # ---- one task ---------------------------------------------------------

    def assess(self, task: Any) -> Optional[str]:
        """Why this task cannot be done, or None if it can be.

        Two independent reasons, checked in order of certainty:

        1. It asks for an act no agent performs -- booking, sending, paying.
        2. It declares capabilities and **not one** of them is published by any
           agent. One match is enough: a task wanting ``["web_search",
           "price_comparison"]`` is served by the research agent even though
           nothing publishes ``price_comparison``.
        """
        reason = out_of_scope_reason(task)
        if reason is not None:
            return reason

        declared = [str(c).lower()
                    for c in (getattr(task, "required_capabilities", None) or [])]
        # Resolved through the alias table first. A plan that says "image_analysis"
        # means the vision agent's `image_understanding`; before aliases were
        # resolved here, five of six probe tasks written in the planner's own
        # vocabulary were declared impossible with the agent for them registered
        # and idle.
        required = resolve(declared)
        # A word naming a registered agent is a routing instruction the decomposer
        # wrote where a capability belonged. It is the opposite of a capability
        # nobody has, so it is set aside rather than counted against the task.
        requested = named_agents(declared)
        required -= AGENT_IDS
        if requested:
            # Naming an agent is a positive routing signal, and it outranks the
            # capability words beside it -- which are exactly the thing the model
            # got wrong when it wrote a name there. Whether this can be done is
            # now purely a routing question, answered by the selector below.
            logger.info("capability gate: %s names %s in required_capabilities; "
                        "judging it on routing rather than on capability words",
                        getattr(task, "task_id", "?"), sorted(requested))
        elif required and not (required & self.covered):
            listed = ", ".join(sorted(required))
            return f"anything needing {listed}"

        # The runtime selector is the final authority on whether anything can be
        # routed this task at all. Asked here rather than at dispatch so the whole
        # gap is known before the first task runs.
        if self.agent_selector is not None:
            try:
                if self.agent_selector.select_agent(task) is None:
                    return "this work; no registered agent can be routed it"
            except Exception:  # noqa: BLE001 - a selector fault is not a verdict
                logger.debug("capability gate: selector raised for %s",
                             getattr(task, "task_id", "?"), exc_info=True)
        return None

    # ---- a whole plan -----------------------------------------------------

    def assess_plan(self, tasks: Sequence[Any],
                    dependents_of=None) -> Dict[str, CapabilityGap]:
        """Every task in the plan that cannot be done, direct and knock-on.

        ``dependents_of(task_id)`` returns the tasks that wait on it, directly or
        transitively. Without it only direct gaps are reported.
        """
        gaps: Dict[str, CapabilityGap] = {}
        for task in tasks:
            reason = self.assess(task)
            if reason is not None:
                task_id = getattr(task, "task_id", "")
                gaps[task_id] = CapabilityGap(task_id=task_id, reason=reason)

        if dependents_of is None or not gaps:
            return gaps

        # A task waiting on something impossible is itself not going to happen.
        # Reported as unsupported rather than blocked: nothing went wrong
        # upstream, the work was out of scope from the start.
        for root in list(gaps):
            if gaps[root].is_knock_on:
                continue
            for dependent in dependents_of(root) or []:
                if dependent in gaps:
                    continue
                gaps[dependent] = CapabilityGap(
                    task_id=dependent,
                    reason=gaps[root].reason,
                    caused_by=root)
        return gaps


def summarise(gaps: Dict[str, CapabilityGap],
              descriptions: Optional[Dict[str, str]] = None) -> str:
    """The gap in plain words, for the user. Empty string when there is none."""
    if not gaps:
        return ""
    descriptions = descriptions or {}
    direct = [g for g in gaps.values() if not g.is_knock_on]
    knock_on = [g for g in gaps.values() if g.is_knock_on]

    lines = ["## What this system could not do", ""]
    for gap in sorted(direct, key=lambda g: g.task_id):
        lines.append(f"- {gap.sentence(descriptions.get(gap.task_id, ''))}")
    for gap in sorted(knock_on, key=lambda g: g.task_id):
        lines.append(f"- {gap.sentence(descriptions.get(gap.task_id, ''))}")
    lines.append("")
    lines.append("Everything else in the plan was attempted. "
                 "These parts need a capability this system does not have, so no "
                 "amount of retrying would produce them.")
    return "\n".join(lines)
