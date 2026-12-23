"""Reasoning effort profiles: low, medium and high.

The three modes trade latency and local-model load against how much explanation and
self-checking the agent does. What they never trade is correctness: the deterministic
engines run identically in all three, and every answer is recomputed by the verifier
before it is returned. Raising the effort buys more words, more alternatives considered
and more adversarial checking -- never a different arithmetic result.

Why effort is defined by *model calls* rather than by "think harder"
-------------------------------------------------------------------
This system runs its agents in parallel against one local Ollama server on a machine
with 16.9 GB of RAM, of which roughly 4 GB is free in practice. The coding agent holds
qwen2.5-coder:7b (4.7 GB), the vision agent llama3.2 (2.0 GB) plus moondream (1.7 GB).
Those already exceed the free memory when they overlap, and Ollama responds by evicting
and reloading models, which costs far more than any prompt.

So the only honest knob is how many model calls a mode makes:

  low     0 calls. Pure deterministic reasoning. Adds no load at all, so it is always
          safe to run alongside the other three agents, and it still answers correctly
          because the engines -- not the model -- produce the answer.
  medium  up to 2: one to put the computed result into prose, and one more only if that
          prose stated a figure the engines never produced, to write it again from the
          real values. The correction is not extra deliberation -- it is the cost of
          getting one usable narration -- so budgeting a single call would throw the
          narration away whenever the fix was cheap.
  high    up to 4: the same two, plus a self-critique pass whose objections are
          re-tested against the engines, and headroom for planning advice.

A mode is a budget, not a promise: a question the engines settle outright uses no model
call even on high, because there is nothing left to deliberate about.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

#: The mode used when a plan asks for nothing in particular. Medium gives a readable
#: answer for one model call; low is the right choice when agents run concurrently.
DEFAULT_EFFORT = "medium"

VALID_EFFORTS: Tuple[str, ...] = ("low", "medium", "high")

#: Words a task description may use to ask for a mode, beyond the mode names.
_ALIASES: Dict[str, str] = {
    "minimal": "low", "fast": "low", "quick": "low", "cheap": "low",
    "shallow": "low", "none": "low", "off": "low", "deterministic": "low",
    "normal": "medium", "default": "medium", "standard": "medium",
    "balanced": "medium", "moderate": "medium", "mid": "medium",
    "deep": "high", "thorough": "high", "max": "high", "maximum": "high",
    "careful": "high", "rigorous": "high", "exhaustive": "high", "full": "high",
}


@dataclass(frozen=True)
class EffortProfile:
    """What one effort mode is allowed to spend."""

    name: str
    #: Hard ceiling on calls to the language model for the whole task.
    max_model_calls: int
    #: Ceiling on subtasks the planner may produce, so a vague question cannot
    #: expand into an unbounded plan.
    max_subtasks: int
    #: Ask the model to suggest a decomposition before the deterministic planner runs.
    model_planning: bool
    #: Put the computed result into prose.
    narrate: bool
    #: Ask the model to attack its own answer, then re-test each objection.
    self_critique: bool
    #: Tokens the narration may use.
    answer_tokens: int
    #: Alternative readings of an ambiguous question to record, not just the first.
    max_alternatives: int
    #: Seconds any single model call may take.
    llm_timeout: int

    @property
    def uses_model(self) -> bool:
        return self.max_model_calls > 0

    def describe(self) -> str:
        if not self.uses_model:
            return (f"{self.name}: deterministic engines only, no model calls "
                    f"(up to {self.max_subtasks} subtasks)")
        parts = []
        if self.model_planning:
            parts.append("model-assisted planning")
        if self.narrate:
            parts.append("narration")
        if self.self_critique:
            parts.append("self-critique")
        return (f"{self.name}: deterministic engines + {', '.join(parts)}; "
                f"at most {self.max_model_calls} model call(s) including corrections, "
                f"{self.max_subtasks} subtasks")


PROFILES: Dict[str, EffortProfile] = {
    "low": EffortProfile(
        name="low",
        max_model_calls=0,
        max_subtasks=3,
        model_planning=False,
        narrate=False,
        self_critique=False,
        answer_tokens=0,
        max_alternatives=0,
        llm_timeout=0,
    ),
    "medium": EffortProfile(
        name="medium",
        max_model_calls=2,
        max_subtasks=6,
        model_planning=False,
        narrate=True,
        self_critique=False,
        answer_tokens=700,
        max_alternatives=1,
        llm_timeout=180,
    ),
    "high": EffortProfile(
        name="high",
        max_model_calls=4,
        max_subtasks=12,
        model_planning=True,
        narrate=True,
        self_critique=True,
        answer_tokens=1200,
        max_alternatives=3,
        llm_timeout=300,
    ),
}


def normalize_effort(value: object, default: str = DEFAULT_EFFORT) -> str:
    """Map whatever a plan supplied onto one of the three mode names."""
    if value is None:
        return default
    text = str(value).strip().lower()
    if not text:
        return default
    if text in PROFILES:
        return text
    if text in _ALIASES:
        return _ALIASES[text]
    # "effort=high", "reasoning: low", "high effort"
    for token in reversed(text.replace(":", " ").replace("=", " ").split()):
        if token in PROFILES:
            return token
        if token in _ALIASES:
            return _ALIASES[token]
    return default


def profile_for(value: object, default: str = DEFAULT_EFFORT) -> EffortProfile:
    return PROFILES[normalize_effort(value, default)]
