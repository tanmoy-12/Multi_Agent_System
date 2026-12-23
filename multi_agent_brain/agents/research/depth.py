"""How much research to do.

Three depths, defined by what they *spend* rather than by an adjective. The budget that
matters on this hardware is model calls: one Ollama daemon serves every agent, and the
scheduler runs agents in parallel, so a research run that makes twelve calls starves the
other three agents for minutes.

The same vocabulary as the reasoning agent's effort modes, for the same reason: a plan
should be able to say "quick" to any agent and get a predictable cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

DEFAULT_DEPTH = "standard"
VALID_DEPTHS: Tuple[str, ...] = ("quick", "standard", "deep")

#: Words a planner or a user might use for each depth.
_ALIASES: Dict[str, str] = {
    "quick": "quick", "fast": "quick", "low": "quick", "shallow": "quick",
    "brief": "quick", "minimal": "quick", "summary": "quick", "skim": "quick",
    "standard": "standard", "medium": "standard", "normal": "standard",
    "default": "standard", "moderate": "standard", "balanced": "standard",
    "deep": "deep", "high": "deep", "thorough": "deep", "exhaustive": "deep",
    "comprehensive": "deep", "detailed": "deep", "extensive": "deep",
    "literature_review": "deep", "systematic": "deep",
}


@dataclass(frozen=True)
class DepthProfile:
    name: str

    #: Hard ceiling on Ollama calls for the whole run, planning included.
    max_model_calls: int
    #: Sub-questions the final report answers separately.
    max_subquestions: int
    #: Distinct search queries issued.
    max_queries: int
    #: Sources kept after deduplication and ranking. Also the citation numbering range.
    max_sources: int
    #: Pages actually downloaded and read. Fetching is the slow part, not searching.
    max_fetches: int
    #: Passages put in front of the model per question.
    top_k: int
    #: Whether the model is asked to plan the sub-questions, or they are derived.
    model_planning: bool
    #: Whether to pad with template sub-questions ("What evidence is reported
    #: about X?") when the user's own question has only one part. Each one costs a
    #: model call and, on a plain factual question, returns filler -- so only the
    #: depth that is paying for breadth does it.
    pad_subquestions: bool
    #: Whether a second search round runs when the first leaves questions unanswered.
    follow_up_round: bool
    #: Characters of evidence per prompt.
    evidence_budget: int

    def describe(self) -> str:
        return (f"{self.name}: up to {self.max_model_calls} model call(s), "
                f"{self.max_queries} search(es), {self.max_sources} source(s), "
                f"{self.max_fetches} page(s) read")


PROFILES: Dict[str, DepthProfile] = {
    # No model call at all. Searches, reads pages, and returns ranked sources with
    # verbatim extracts and full citations. Nothing is written by a model, so nothing
    # can be hallucinated -- and it is the depth to use when agents run concurrently.
    "quick": DepthProfile(
        name="quick", max_model_calls=0, max_subquestions=1, max_queries=2,
        max_sources=6, max_fetches=4, top_k=6, model_planning=False,
        pad_subquestions=False, follow_up_round=False, evidence_budget=6000),

    # One call to answer the question from the evidence, one held in reserve to
    # regenerate it if the first answer fails citation checking.
    "standard": DepthProfile(
        name="standard", max_model_calls=3, max_subquestions=2, max_queries=4,
        max_sources=10, max_fetches=7, top_k=8, model_planning=False,
        pad_subquestions=False, follow_up_round=False, evidence_budget=9000),

    # Model-written plan, several sub-questions answered separately, and a follow-up
    # search round aimed at whatever the first round left uncovered.
    "deep": DepthProfile(
        name="deep", max_model_calls=8, max_subquestions=4, max_queries=7,
        max_sources=16, max_fetches=12, top_k=10, model_planning=True,
        pad_subquestions=True, follow_up_round=True, evidence_budget=11000),
}


def normalize_depth(value, default: str = DEFAULT_DEPTH) -> str:
    if value is None:
        return default
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return _ALIASES.get(key, default if default in VALID_DEPTHS else DEFAULT_DEPTH)


def profile_for(depth) -> DepthProfile:
    return PROFILES[normalize_depth(depth)]
