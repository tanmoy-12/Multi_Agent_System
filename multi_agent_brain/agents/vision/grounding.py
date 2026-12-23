"""Verification of model answers against the retrieved evidence.

A prompt asking a model not to hallucinate reduces hallucination; it does not prevent it.
So every answer is checked mechanically after generation:

* each citation must refer to an excerpt that was actually supplied;
* each quoted span must occur verbatim (whitespace-normalised) in a cited excerpt;
* a numeric value appearing in the answer must appear somewhere in the cited evidence.

The last check is the one that catches the dangerous failures. Invented totals, dates and
identifiers are exactly what a reader will act on, and unlike prose they can be verified
exactly.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, field_validator

from .chunker import Chunk
from .retriever import RetrievedChunk


class AnswerPayload(BaseModel):
    """The JSON shape the answering model must return."""
    answer: str = ""
    citations: List[int] = Field(default_factory=list)
    quotes: List[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing: str = ""

    @field_validator("citations", mode="before")
    @classmethod
    def _citations(cls, v):
        if v is None:
            return []
        if isinstance(v, (int, str)):
            v = [v]
        cleaned: List[int] = []
        for item in v:
            # Models return citations as 3, "3", "[3]" or "excerpt 3" interchangeably.
            match = re.search(r"\d+", str(item))
            if match:
                cleaned.append(int(match.group(0)))
        return cleaned

    @field_validator("quotes", mode="before")
    @classmethod
    def _quotes(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        return [str(q) for q in v if str(q).strip()]

    @field_validator("answer", "missing", mode="before")
    @classmethod
    def _text(cls, v):
        if v is None:
            return ""
        if isinstance(v, (list, tuple)):
            return "\n".join(str(item) for item in v)
        return str(v)

    @field_validator("insufficient_evidence", mode="before")
    @classmethod
    def _flag(cls, v):
        if isinstance(v, str):
            return v.strip().lower() in ("true", "yes", "1")
        return bool(v)


@dataclass
class GroundingResult:
    grounded: bool
    verified_quotes: List[str] = field(default_factory=list)
    unverified_quotes: List[str] = field(default_factory=list)
    valid_citations: List[int] = field(default_factory=list)
    invalid_citations: List[int] = field(default_factory=list)
    unsupported_numbers: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)

    def problem_summary(self) -> str:
        return "; ".join(self.problems)


def normalize_for_match(text: str) -> str:
    """Collapse the differences that make a true quote look false.

    PDF extraction routinely yields non-breaking spaces, ligatures, soft hyphens and
    curly quotes where the model echoes plain ASCII. Comparing raw strings would reject
    quotes that are in fact correct, which is worse than useless: it would push the agent
    to discard good answers.
    """
    text = unicodedata.normalize("NFKC", text or "")
    text = (text.replace("­", "")
                .replace("‘", "'").replace("’", "'")
                .replace("“", '"').replace("”", '"')
                .replace("–", "-").replace("—", "-")
                .replace("−", "-"))
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


# Numbers worth verifying: integers, decimals, percentages, currency, years, identifiers.
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])")

# Citation markers the model is told to emit. They are references, not claims, and
# counting them as numeric facts would flag every well-formed answer as unsupported.
_CITATION_MARKER_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


def strip_citation_markers(text: str) -> str:
    return _CITATION_MARKER_RE.sub(" ", text or "")


def _numbers_in(text: str) -> List[str]:
    found = []
    for match in _NUMBER_RE.finditer(text or ""):
        token = match.group(0).strip()
        normalized = token.replace(",", "").rstrip("%").lstrip("+")
        if normalized in ("", "-"):
            continue
        found.append(normalized)
    return found


def _number_forms(value: str) -> List[str]:
    """Equivalent spellings of one number, so 1200 matches '1,200' and '1200.00'."""
    forms = {value}
    try:
        number = float(value)
    except ValueError:
        return list(forms)
    if number.is_integer():
        as_int = int(number)
        forms.add(str(as_int))
        forms.add(f"{as_int:,}")
        forms.add(f"{as_int}.0")
        forms.add(f"{as_int}.00")
    else:
        forms.add(str(number))
        forms.add(f"{number:,}")
    return list(forms)


class GroundingVerifier:
    def __init__(self, mode: str = "strict",
                 min_quote_chars: int = 12,
                 require_quote_for_numbers: bool = True,
                 strict_numeric: bool = True):
        self.mode = mode if mode in ("strict", "warn", "off") else "strict"
        self.min_quote_chars = min_quote_chars
        self.require_quote_for_numbers = require_quote_for_numbers
        # When true, a figure in the answer must appear inside a quote that verified
        # against the document, not merely somewhere in the retrieved evidence.
        #
        # Presence-anywhere is far too weak to be useful: asked "how many permission
        # tests passed" against a page holding both "Permissions 8 tests" and
        # "14 December", a model answering "4" passes a presence check, because "4"
        # occurs inside "14". Requiring the figure to sit inside verified quoted text
        # ties it to the sentence it was actually read from.
        self.strict_numeric = strict_numeric

    def verify(self, payload: AnswerPayload,
               excerpts: Sequence[RetrievedChunk]) -> GroundingResult:
        result = GroundingResult(grounded=True)
        if self.mode == "off":
            result.valid_citations = list(payload.citations)
            return result

        count = len(excerpts)
        # Excerpts are presented to the model as 1..N.
        valid_numbers = set(range(1, count + 1))
        for citation in payload.citations:
            (result.valid_citations if citation in valid_numbers
             else result.invalid_citations).append(citation)
        if result.invalid_citations:
            result.problems.append(
                f"cited excerpts that do not exist: {sorted(set(result.invalid_citations))} "
                f"(only 1-{count} were supplied)")

        # Quotes are checked against the cited excerpts first, then against all supplied
        # evidence: a correct quote attributed to the wrong excerpt is a citation error,
        # not an invented fact, and must not be treated as a hallucination.
        cited_text = self._joined_text(excerpts, result.valid_citations or valid_numbers)
        all_text = self._joined_text(excerpts, valid_numbers)

        for quote in payload.quotes:
            normalized = normalize_for_match(quote)
            if len(normalized) < self.min_quote_chars:
                # Too short to verify meaningfully; ignore rather than fail the answer.
                continue
            if normalized in cited_text:
                result.verified_quotes.append(quote)
            elif normalized in all_text:
                result.verified_quotes.append(quote)
                result.problems.append("a quote was attributed to the wrong excerpt")
            else:
                result.unverified_quotes.append(quote)

        if result.unverified_quotes:
            result.problems.append(
                f"{len(result.unverified_quotes)} quote(s) do not appear in the document")

        if self.require_quote_for_numbers and not payload.insufficient_evidence:
            claimed = _numbers_in(strip_citation_markers(payload.answer))
            if claimed:
                if self.strict_numeric:
                    supporting = normalize_for_match(" | ".join(result.verified_quotes))
                    for number in claimed:
                        if not any(form.lower() in supporting
                                   for form in _number_forms(number)):
                            result.unsupported_numbers.append(number)
                    if result.unsupported_numbers:
                        result.problems.append(
                            "figures not backed by a verified quote: "
                            f"{sorted(set(result.unsupported_numbers))[:8]}")
                else:
                    evidence_numbers: set = set()
                    for chunk in excerpts:
                        for number in _numbers_in(chunk.chunk.text):
                            evidence_numbers.update(_number_forms(number))
                    for number in claimed:
                        if not any(form in evidence_numbers
                                   for form in _number_forms(number)):
                            result.unsupported_numbers.append(number)
                    if result.unsupported_numbers:
                        result.problems.append(
                            "numbers not found in the evidence: "
                            f"{sorted(set(result.unsupported_numbers))[:8]}")

        result.grounded = not (result.unverified_quotes or result.invalid_citations
                               or result.unsupported_numbers)
        return result

    @staticmethod
    def _joined_text(excerpts: Sequence[RetrievedChunk], numbers) -> str:
        wanted = set(numbers)
        parts = [normalize_for_match(item.chunk.text)
                 for index, item in enumerate(excerpts, start=1) if index in wanted]
        return "\n".join(parts)


def build_context(excerpts: Sequence[RetrievedChunk], max_chars: int = 14000) -> str:
    """Render retrieved chunks as numbered excerpts with their provenance.

    The page marker is what makes a citation checkable by a human afterwards, and the
    [OCR] marker tells the model (and the reader) that the text came from pixels.
    """
    lines: List[str] = []
    used = 0
    for index, item in enumerate(excerpts, start=1):
        chunk = item.chunk
        header = chunk.context_header or chunk.source_file
        marker = " [OCR]" if chunk.from_ocr else ""
        body = chunk.text.strip()
        entry = f"[{index}] ({header}){marker}\n{body}"
        if used + len(entry) > max_chars:
            remaining = max_chars - used
            if remaining > 400:
                lines.append(entry[:remaining] + "\n...[excerpt truncated]")
            break
        lines.append(entry)
        used += len(entry)
    return "\n\n".join(lines)


def parse_answer(raw: str) -> AnswerPayload:
    """Parse the model's JSON answer, tolerating the usual local-model deviations."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("empty response")

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            # Truncated JSON (the model was cut off mid-string) must never be handed back
            # as prose: the user would be shown a raw '{"answer": ...' blob as the answer.
            # Salvage the answer field if it is intact, otherwise fail loudly.
            if text.lstrip().startswith("{") or '"answer"' in text:
                salvaged = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
                if salvaged:
                    try:
                        recovered = json.loads(f'"{salvaged.group(1)}"')
                    except json.JSONDecodeError:
                        recovered = salvaged.group(1)
                    return AnswerPayload(answer=recovered, citations=[], quotes=[])
                raise ValueError(
                    "the model returned truncated JSON with no recoverable answer")
            # A model that ignored the JSON instruction entirely still produced prose
            # worth keeping; it simply carries no verifiable citations.
            return AnswerPayload(answer=text, citations=[], quotes=[])
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f"response was not valid JSON: {exc}") from exc

    if isinstance(data, list):
        data = data[0] if data and isinstance(data[0], dict) else {"answer": str(data)}
    if not isinstance(data, dict):
        return AnswerPayload(answer=str(data))
    return AnswerPayload.model_validate(data)


def citation_labels(payload: AnswerPayload,
                    excerpts: Sequence[RetrievedChunk]) -> List[Dict[str, Any]]:
    """Map excerpt numbers the model used back to real document locations."""
    labels: List[Dict[str, Any]] = []
    for number in sorted(set(payload.citations)):
        if 1 <= number <= len(excerpts):
            chunk = excerpts[number - 1].chunk
            labels.append({
                "excerpt": number,
                "chunk_id": chunk.chunk_id,
                "pages": chunk.pages,
                "location": chunk.citation(),
                "section": " > ".join(chunk.section_path),
                "from_ocr": chunk.from_ocr,
            })
    return labels


# Values models return in "answer" when they mean "I have no answer". Surfacing these
# verbatim shows the user an internal field name instead of a sentence.
_PLACEHOLDER_ANSWERS = frozenset({
    "insufficient_evidence", "insufficient evidence", "missing", "none", "null",
    "n/a", "na", "unknown", "true", "false", "", "-", "not found", "no answer",
})

NOT_IN_DOCUMENT = "The document does not contain this information."


def clean_answer_text(answer: str, insufficient: bool) -> str:
    """Replace a placeholder answer with a sentence a reader can act on."""
    stripped = (answer or "").strip()
    if stripped.strip(" .\"'").lower() in _PLACEHOLDER_ANSWERS:
        return NOT_IN_DOCUMENT if insufficient or not stripped else stripped
    return stripped
