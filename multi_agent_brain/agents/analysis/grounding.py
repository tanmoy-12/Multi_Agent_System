"""Numeric verification of generated narrative against computed statistics.

For a data analysis agent this check can be exact, which makes it stronger than the
quote-matching used for documents. Every number in the model's narrative must correspond
to a value this system actually computed. A fabricated mean or an invented correlation is
the one failure mode that matters here, because a reader cannot tell a wrong figure from a
right one by looking at it, and a plausible number carries more authority than prose.

Rounding is respected rather than fought: a model that writes 1234.57 for a computed
1234.5678 is quoting correctly at lower precision, so a claim matches if any computed
value agrees once both are rounded to the precision the model chose.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pydantic import BaseModel, Field, field_validator

# Numbers as they appear in prose: 1,234.5  -12%  0.87  3
_NUMBER_RE = re.compile(r"(?<![\w.])([-+]?\d[\d,]*(?:\.\d+)?)\s*(%?)(?![\w])")

# Figures that carry no analytical claim and would create noise if verified.
_TRIVIAL = {0.0, 1.0, 2.0, 100.0}


class NarrativePayload(BaseModel):
    """The JSON shape the narrating model must return."""
    summary: str = ""
    findings: List[str] = Field(default_factory=list)
    answer: str = ""
    caveats: List[str] = Field(default_factory=list)

    @field_validator("findings", "caveats", mode="before")
    @classmethod
    def _as_list(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        return [str(item) for item in v if str(item).strip()]

    @field_validator("summary", "answer", mode="before")
    @classmethod
    def _as_text(cls, v):
        if v is None:
            return ""
        if isinstance(v, (list, tuple)):
            return " ".join(str(item) for item in v)
        return str(v)

    def all_text(self) -> str:
        return "\n".join([self.summary, self.answer, *self.findings, *self.caveats])


@dataclass
class NumericCheck:
    grounded: bool
    verified: List[str] = field(default_factory=list)
    unsupported: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)

    def problem_summary(self) -> str:
        return "; ".join(self.problems)


def collect_numbers(payload: Any, into: Optional[Set[float]] = None) -> Set[float]:
    """Gather every numeric value appearing anywhere in the computed statistics."""
    values: Set[float] = into if into is not None else set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            # Keys can be numeric too, e.g. value-count labels for a numeric column.
            _add_scalar(key, values)
            collect_numbers(value, values)
    elif isinstance(payload, (list, tuple, set)):
        for item in payload:
            collect_numbers(item, values)
    else:
        _add_scalar(payload, values)
    return values


def _add_scalar(value: Any, values: Set[float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            values.add(number)
            # Proportions are routinely reported as percentages.
            if -1.0 <= number <= 1.0:
                values.add(number * 100.0)
        return
    if isinstance(value, str):
        for match in _NUMBER_RE.finditer(value):
            try:
                number = float(match.group(1).replace(",", ""))
            except ValueError:
                continue
            if math.isfinite(number):
                values.add(number)


def _claimed_numbers(text: str) -> List[Tuple[str, float, int]]:
    """Extract (as written, value, decimal places) for each number in the narrative."""
    claims: List[Tuple[str, float, int]] = []
    for match in _NUMBER_RE.finditer(text or ""):
        raw, percent = match.group(1), match.group(2)
        try:
            number = float(raw.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(number):
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        written = f"{raw}{percent}"
        claims.append((written, number, decimals))
        if percent:
            # A percentage may have been computed as a fraction.
            claims.append((written, number / 100.0, decimals + 2))
    return claims


class NumericGuard:
    """Checks that each figure in a narrative was actually computed.

    ``mode``:
      strict - an unsupported figure makes the narrative ungrounded, and the agent
               regenerates or falls back to the computed report
      warn   - unsupported figures are recorded but the narrative is kept
      off     - no checking
    """

    def __init__(self, mode: str = "strict", max_unsupported: int = 0):
        self.mode = mode if mode in ("strict", "warn", "off") else "strict"
        self.max_unsupported = max_unsupported

    def verify(self, text: str, statistics: Any) -> NumericCheck:
        result = NumericCheck(grounded=True)
        if self.mode == "off":
            return result

        computed = collect_numbers(statistics)
        if not computed:
            result.problems.append("no computed statistics to verify against")
            result.grounded = False
            return result

        # Group claims by their written form: a percentage yields two candidate readings
        # and either one matching is enough.
        by_written: Dict[str, List[Tuple[float, int]]] = {}
        for written, value, decimals in _claimed_numbers(text):
            by_written.setdefault(written, []).append((value, decimals))

        for written, readings in by_written.items():
            if any(abs(value) in _TRIVIAL for value, _ in readings):
                continue
            if any(self._matches(value, decimals, computed) for value, decimals in readings):
                result.verified.append(written)
            else:
                result.unsupported.append(written)

        if len(result.unsupported) > self.max_unsupported:
            result.problems.append(
                "figures not found in the computed statistics: "
                f"{sorted(set(result.unsupported))[:8]}")
            # In warn mode the unsupported figures are recorded and the narrative is
            # kept; only strict mode treats them as disqualifying.
            if self.mode == "strict":
                result.grounded = False
        return result

    @staticmethod
    def _matches(value: float, decimals: int, computed: Iterable[float]) -> bool:
        """True when some computed value equals the claim at the claim's precision."""
        target = round(value, decimals)
        tolerance = 0.5 * (10 ** -decimals) if decimals else 0.5
        for candidate in computed:
            if round(candidate, decimals) == target:
                return True
            # Guard against float representation drift at high precision.
            if abs(candidate - value) < max(tolerance * 1e-6, 1e-9):
                return True
        return False


def strip_numbers_from(text: str) -> str:
    """Remove numeric claims, leaving qualitative prose that needs no verification."""
    return _NUMBER_RE.sub("[figure removed]", text or "")
