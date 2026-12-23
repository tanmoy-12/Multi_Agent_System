"""Checking the written narrative against what the agents actually reported.

The other four agents each verify their own output: the research agent matches quotes
against source text, the analysis agent checks figures against pandas, the reasoning
agent recomputes its results. By the time material reaches this agent it has already
been checked once.

That is exactly why this check is needed. The writing agent's model is handed verified
material and asked to write it up, and the failure mode is that it writes up something
slightly different -- a rounded figure, a total that was never computed, a confident
"all five tasks succeeded" when one failed. A verified finding restated wrongly is
worse than an unverified one, because the document carries the authority of everything
that was checked.

Two guards, matching the pattern the other agents use:

* **figures** -- a number in the narrative must appear among the values the producing
  agents computed or quoted;
* **status claims** -- a sentence asserting that everything succeeded, or that nothing
  failed, is checked against the ledger.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from .ledger import Ledger

#: Figures worth checking. Citation markers are excluded before matching.
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?\s?%?(?![\w])")
_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")

#: Small integers that appear in any prose as counts and ordinals ("the first two
#: findings", "both of the three tasks"). Demanding evidence for these produces
#: nothing but noise, and the status claims below cover the counts that matter.
_FREE_NUMBERS = frozenset({"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"})

#: Sentences claiming a clean run. Checked against the ledger, because this is the
#: one claim a reader acts on without reading further.
_ALL_SUCCEEDED_RE = re.compile(
    r"\b(?:all|every|each)\s+(?:of\s+the\s+)?(?:\w+\s+){0,2}"
    r"(?:tasks?|agents?|steps?|findings?)\s+(?:\w+\s+){0,2}"
    r"(?:succeeded|completed|passed|were\s+completed|was\s+completed)\b"
    r"|\bno\s+(?:tasks?|steps?|agents?)\s+(?:failed|were\s+blocked)\b"
    r"|\bnothing\s+(?:failed|went\s+wrong)\b"
    r"|\bwithout\s+(?:any\s+)?(?:failures?|errors?|issues?)\b",
    re.IGNORECASE)

#: Sentences claiming everything was verified.
_ALL_VERIFIED_RE = re.compile(
    r"\b(?:all|every|each)\s+(?:of\s+the\s+)?(?:\w+\s+){0,2}"
    r"(?:findings?|answers?|claims?|figures?)\s+(?:\w+\s+){0,2}"
    r"(?:verified|substantiated|confirmed|grounded|checked)\b"
    r"|\bfully\s+(?:verified|substantiated|grounded)\b",
    re.IGNORECASE)


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub(" ", text or "")


def figures_in(text: str) -> List[str]:
    found: List[str] = []
    for match in _NUMBER_RE.finditer(strip_citations(text)):
        token = match.group(0).strip().replace(" ", "")
        normalized = token.replace(",", "").rstrip("%").lstrip("+")
        if normalized not in ("", "-", "."):
            found.append(normalized)
    return found


def figure_forms(value: str) -> Set[str]:
    """Equivalent spellings of one figure, so 1200 matches '1,200' and '1200.00'."""
    forms = {value}
    try:
        number = float(value)
    except ValueError:
        return forms
    if number.is_integer():
        as_int = int(number)
        forms.update({str(as_int), f"{as_int:,}", f"{as_int}.0", f"{as_int}.00"})
    else:
        forms.update({str(number), f"{number:,}"})
        trimmed = f"{number:.2f}".rstrip("0").rstrip(".")
        forms.add(trimmed)
    return forms


def _present(figure: str, haystack: str) -> bool:
    """Is the figure in the text as a figure, not as part of a longer one?

    Substring matching would accept "4" because the evidence mentions 2024. Matched
    on digit boundaries instead, which is the difference between a check and the
    appearance of one.
    """
    for form in figure_forms(figure):
        if re.search(r"(?<![\d.,])" + re.escape(form) + r"(?![\d])", haystack):
            return True
    return False


@dataclass
class NarrativeCheck:
    grounded: bool = True
    unsupported_figures: List[str] = field(default_factory=list)
    false_claims: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        return "; ".join(self.problems) or "none"

    def as_dict(self) -> Dict[str, Any]:
        return {"grounded": self.grounded,
                "unsupported_figures": sorted(set(self.unsupported_figures)),
                "false_claims": self.false_claims,
                "problems": self.problems}


class NarrativeGuard:
    """Checks written prose against the findings and the ledger."""

    def __init__(self, mode: str = "strict"):
        self.mode = mode if mode in ("strict", "warn", "off") else "strict"

    def check(self, narrative: str, supported_values: Sequence[str],
              ledger: Optional[Ledger] = None,
              evidence_text: str = "") -> NarrativeCheck:
        result = NarrativeCheck()
        if self.mode == "off" or not (narrative or "").strip():
            return result

        # A figure is supported if an agent computed it, quoted it, or it appears in
        # the material the model was shown -- that material is itself verified
        # output, so restating a figure from it is quotation, not invention.
        haystack = " | ".join([" ".join(str(v) for v in supported_values),
                               evidence_text])
        for figure in dict.fromkeys(figures_in(narrative)):
            if figure in _FREE_NUMBERS:
                continue
            if not _present(figure, haystack):
                result.unsupported_figures.append(figure)
        if result.unsupported_figures:
            result.problems.append(
                "figures the agents did not report: "
                f"{sorted(set(result.unsupported_figures))[:8]}")

        if ledger is not None:
            self._check_status_claims(narrative, ledger, result)

        result.grounded = not (result.unsupported_figures or result.false_claims)
        return result

    @staticmethod
    def _check_status_claims(narrative: str, ledger: Ledger,
                             result: NarrativeCheck) -> None:
        """Catch a clean bill of health the run did not earn."""
        match = _ALL_SUCCEEDED_RE.search(narrative)
        if match and (ledger.failed or ledger.blocked):
            result.false_claims.append(
                f"claimed a clean run ({match.group(0).strip()!r}) while "
                f"{len(ledger.failed)} task(s) failed and "
                f"{len(ledger.blocked)} were blocked")

        match = _ALL_VERIFIED_RE.search(narrative)
        unverified = [item for item in ledger.outstanding
                      if item.severity == "unverified"]
        if match and unverified:
            result.false_claims.append(
                f"claimed everything was verified ({match.group(0).strip()!r}) while "
                f"{len(unverified)} finding(s) failed their own checks")

        if result.false_claims:
            result.problems.append("; ".join(result.false_claims))


def collect_supported_values(findings) -> List[str]:
    """Every figure the producing agents computed, quoted or printed."""
    values: List[str] = []
    for finding in findings:
        values.extend(finding.supported_values)
        # The agent's own answer text is verified output in its own right.
        values.extend(figures_in(finding.answer))
    return values
