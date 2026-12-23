"""How much writing to do, and in what shape.

Two independent settings, because they answer different questions.

``mode`` decides how much the **model** writes. The deterministic report is produced
either way: what ran, what each agent concluded, what failed and what is outstanding
are read out of the upstream contracts and are never a model's opinion. The model
only adds connective prose, so losing it costs readability, not content.

``format`` decides the **shape** of the document -- a full report, a short summary, or
a status brief. That is a presentation choice and costs nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

DEFAULT_MODE = "standard"
VALID_MODES: Tuple[str, ...] = ("plain", "standard", "full")

DEFAULT_FORMAT = "report"
VALID_FORMATS: Tuple[str, ...] = ("report", "summary", "brief")

_MODE_ALIASES: Dict[str, str] = {
    "plain": "plain", "none": "plain", "off": "plain", "deterministic": "plain",
    "quick": "plain", "low": "plain", "raw": "plain", "fast": "plain",
    "standard": "standard", "medium": "standard", "normal": "standard",
    "default": "standard", "prose": "standard",
    "full": "full", "high": "full", "deep": "full", "thorough": "full",
    "polished": "full", "detailed": "full", "publication": "full",
}

_FORMAT_ALIASES: Dict[str, str] = {
    "report": "report", "full_report": "report", "document": "report",
    "markdown": "report", "md": "report", "long": "report",
    "summary": "summary", "executive_summary": "summary", "short": "summary",
    "digest": "summary", "abstract": "summary",
    "brief": "brief", "status": "brief", "bullets": "brief", "checklist": "brief",
    "standup": "brief", "update": "brief",
}


@dataclass(frozen=True)
class WritingStyle:
    mode: str
    format: str

    #: Ollama calls allowed for the whole run.
    max_model_calls: int
    #: Whether the model writes the overall narrative at all.
    narrate: bool
    #: Whether each finding gets its own written paragraph, rather than being
    #: presented as the producing agent returned it.
    narrate_sections: bool
    #: Whether a second pass checks the first for claims the contracts do not carry.
    self_check: bool
    answer_tokens: int
    #: Characters of upstream material offered to the model per call.
    evidence_budget: int

    def describe(self) -> str:
        return (f"{self.mode}/{self.format}: up to {self.max_model_calls} model "
                f"call(s), narration {'on' if self.narrate else 'off'}")


MODES: Dict[str, WritingStyle] = {
    # No model at all. Assembles the whole document from the contracts, so every
    # sentence in it is either a fixed heading or something an agent actually
    # published. Nothing here can be hallucinated, and it works with Ollama stopped.
    "plain": WritingStyle(
        mode="plain", format=DEFAULT_FORMAT, max_model_calls=0, narrate=False,
        narrate_sections=False, self_check=False, answer_tokens=0,
        evidence_budget=0),

    # One call for the overall narrative, one held back to rewrite it if the first
    # draft states something the contracts do not support.
    "standard": WritingStyle(
        mode="standard", format=DEFAULT_FORMAT, max_model_calls=2, narrate=True,
        narrate_sections=False, self_check=False, answer_tokens=1100,
        evidence_budget=9000),

    # Narrative, a written paragraph per finding, and a check pass over the result.
    "full": WritingStyle(
        mode="full", format=DEFAULT_FORMAT, max_model_calls=6, narrate=True,
        narrate_sections=True, self_check=True, answer_tokens=1400,
        evidence_budget=11000),
}


def normalize_mode(value, default: str = DEFAULT_MODE) -> str:
    if value is None:
        return default
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return _MODE_ALIASES.get(key, default if default in VALID_MODES else DEFAULT_MODE)


def normalize_format(value, default: str = DEFAULT_FORMAT) -> str:
    if value is None:
        return default
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return _FORMAT_ALIASES.get(key,
                               default if default in VALID_FORMATS else DEFAULT_FORMAT)


def style_for(mode, output_format=None) -> WritingStyle:
    """The style for a mode, with the document shape applied.

    A ``brief`` needs no written narrative -- it is a status list, and prose would
    only pad it -- so asking for one turns narration off whatever the mode says.
    """
    base = MODES[normalize_mode(mode)]
    shape = normalize_format(output_format)
    if shape == "brief":
        return WritingStyle(mode=base.mode, format=shape, max_model_calls=0,
                            narrate=False, narrate_sections=False, self_check=False,
                            answer_tokens=0, evidence_budget=0)
    if shape == "summary":
        # A summary is one paragraph; per-section prose would contradict the shape.
        return WritingStyle(mode=base.mode, format=shape,
                            max_model_calls=min(base.max_model_calls, 2),
                            narrate=base.narrate, narrate_sections=False,
                            self_check=base.self_check,
                            answer_tokens=min(base.answer_tokens or 0, 700) or 0,
                            evidence_budget=base.evidence_budget)
    return WritingStyle(mode=base.mode, format=shape,
                        max_model_calls=base.max_model_calls, narrate=base.narrate,
                        narrate_sections=base.narrate_sections,
                        self_check=base.self_check,
                        answer_tokens=base.answer_tokens,
                        evidence_budget=base.evidence_budget)
