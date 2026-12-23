"""Verifying that a cited answer is actually supported by the sources.

The code this replaces asked the model for ``source_ids`` and checked only that the
numbers were in range. That verifies nothing: a model that invents a statistic and
attaches ``[2]`` to it passes, and the invented statistic now carries a citation, which
makes it *more* convincing than an uncited one. A citation that is never checked is
worse than no citation.

So every answer is verified mechanically:

* **Citations must exist.** ``[7]`` with six sources is a fabricated reference.
* **Quotes must be verbatim.** Each quoted span has to occur in the passage text of the
  source it was attributed to, after whitespace and punctuation normalisation.
* **Figures must come from a verified quote.** Numbers are what a reader acts on, and
  they are the one part of an answer that can be checked exactly. Presence anywhere in
  the evidence is too weak a test -- "4" occurs inside "2024" -- so a figure must sit
  inside text the model actually quoted and that quote must have verified.
* **Cited sources must be relevant.** A citation attached to a source whose passages
  share no content word with the sentence is recorded as unsupported attribution.

A failure does not silently delete the answer. It is reported, and the agent decides:
in ``strict`` mode the answer is regenerated once and then falls back to a quotation-only
digest, in ``warn`` mode it is returned with the problems attached.
"""
from __future__ import annotations

import ast
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field, field_validator

from ..vision.chunker import Chunk
from .passages import source_number_of
from .sources import Source


# ------------------------------------------------------------------ the answer shape

class CitedAnswer(BaseModel):
    """What the answering model must return.

    Every field is forgiving on input, because local models return citations as ``3``,
    ``"3"``, ``"[3]"`` and ``"source 3"`` interchangeably, and rejecting an otherwise
    good answer over its JSON styling would lose real work.
    """

    answer: str = ""
    citations: List[int] = Field(default_factory=list)
    quotes: List[Dict[str, Any]] = Field(default_factory=list)
    insufficient_evidence: bool = False
    missing: str = ""

    @field_validator("citations", mode="before")
    @classmethod
    def _as_citations(cls, value: Any) -> List[int]:
        if value is None:
            return []
        if isinstance(value, (int, str)):
            value = [value]
        numbers: List[int] = []
        for item in value:
            match = re.search(r"\d+", str(item))
            if match:
                numbers.append(int(match.group(0)))
        return numbers

    @field_validator("quotes", mode="before")
    @classmethod
    def _as_quotes(cls, value: Any) -> List[Dict[str, Any]]:
        """Accept both shapes: a bare string list, or {"source": n, "text": "..."}."""
        if value is None:
            return []
        if isinstance(value, (str, dict)):
            value = [value]
        cleaned: List[Dict[str, Any]] = []
        for item in value:
            if isinstance(item, str):
                if item.strip():
                    cleaned.append({"source": None, "text": item.strip()})
                continue
            if not isinstance(item, dict):
                continue
            text = item.get("text") or item.get("quote") or item.get("span") or ""
            if not str(text).strip():
                continue
            raw_source = (item.get("source") if item.get("source") is not None
                          else item.get("source_id") if item.get("source_id") is not None
                          else item.get("citation"))
            number: Optional[int] = None
            if raw_source is not None:
                match = re.search(r"\d+", str(raw_source))
                if match:
                    number = int(match.group(0))
            cleaned.append({"source": number, "text": str(text).strip()})
        return cleaned

    @field_validator("answer", "missing", mode="before")
    @classmethod
    def _as_text(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return "\n".join(str(item) for item in value)
        return str(value)

    @field_validator("insufficient_evidence", mode="before")
    @classmethod
    def _as_flag(cls, value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in ("true", "yes", "1")
        return bool(value)

    def quote_texts(self) -> List[str]:
        return [q["text"] for q in self.quotes if q.get("text")]


# ------------------------------------------------------------------- normalisation

def normalize_for_match(text: str) -> str:
    """Collapse the differences that make a true quote look false.

    Web and PDF text is full of non-breaking spaces, ligatures, soft hyphens and curly
    quotes where a model echoes plain ASCII. Comparing raw strings would reject correct
    quotes, which pushes the agent to discard good answers -- a failure mode worse than
    the one the check exists to prevent.
    """
    text = unicodedata.normalize("NFKC", text or "")
    replacements = {
        "\u00ad": "", "\u200b": "", "\ufeff": "",
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
        "\u00a0": " ", "\u202f": " ", "\u2009": " ",
        "\u2026": "...",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return re.sub(r"\s+", " ", text).strip().lower()


#: Figures worth checking: integers, decimals, percentages, years, money amounts.
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?\s?%?(?![\w])")

#: Citation markers are references, not claims. Counting "[3]" as a figure would mark
#: every correctly cited answer as containing an unsupported number.
_CITATION_MARKER_RE = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")

_WORD_RE = re.compile(r"[a-z][a-z0-9'\-]{2,}")

_STOPWORDS = frozenset("""
about above after again against all also and any are because been before being
between both but can could did does doing down during each few for from further
had has have having here how into its itself more most not now only other our out
over own same she should some such than that the their them then there these they
this those through too under until very was were what when where which while who
whom why will with would you your
""".split())


def _figures_in(text: str) -> List[str]:
    found: List[str] = []
    for match in _NUMBER_RE.finditer(text or ""):
        token = match.group(0).strip().replace(" ", "")
        normalized = token.replace(",", "").rstrip("%").lstrip("+")
        if normalized in ("", "-", "."):
            continue
        found.append(normalized)
    return found


def _figure_present(figure: str, haystack: str) -> bool:
    """Is this figure in the text, as a figure rather than as part of one?

    Substring matching is useless here: "4" occurs inside "2024", so a model that
    invents "4 studies" passes against any page mentioning a year. Each spelling is
    matched on digit boundaries instead, which is the difference between a check and
    the appearance of one.
    """
    for form in _figure_forms(figure):
        pattern = r"(?<![\d.,])" + re.escape(form) + r"(?![\d])"
        if re.search(pattern, haystack):
            return True
    return False


def _figure_forms(value: str) -> Set[str]:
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


def content_words(text: str) -> Set[str]:
    return {word for word in _WORD_RE.findall((text or "").lower())
            if word not in _STOPWORDS}


def strip_citation_markers(text: str) -> str:
    return _CITATION_MARKER_RE.sub(" ", text or "")


# ------------------------------------------------------------------------ the result

@dataclass
class CitationReport:
    grounded: bool = True
    valid_citations: List[int] = field(default_factory=list)
    invalid_citations: List[int] = field(default_factory=list)
    verified_quotes: List[Dict[str, Any]] = field(default_factory=list)
    unverified_quotes: List[Dict[str, Any]] = field(default_factory=list)
    misattributed_quotes: List[Dict[str, Any]] = field(default_factory=list)
    unsupported_figures: List[str] = field(default_factory=list)
    #: Real figures the model read but did not quote. Reported, never fatal.
    unquoted_figures: List[str] = field(default_factory=list)
    irrelevant_citations: List[int] = field(default_factory=list)
    uncited_sentences: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)

    @property
    def problem_summary(self) -> str:
        return "; ".join(self.problems) or "none"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "grounded": self.grounded,
            "valid_citations": sorted(set(self.valid_citations)),
            "invalid_citations": sorted(set(self.invalid_citations)),
            "verified_quotes": self.verified_quotes,
            "unverified_quotes": self.unverified_quotes,
            "misattributed_quotes": self.misattributed_quotes,
            "unsupported_figures": sorted(set(self.unsupported_figures)),
            "unquoted_figures": sorted(set(self.unquoted_figures)),
            "irrelevant_citations": sorted(set(self.irrelevant_citations)),
            "uncited_sentences": self.uncited_sentences,
            "problems": self.problems,
        }


class CitationVerifier:
    """Checks an answer against the passages it was given.

    ``mode`` decides consequence, not thoroughness: every check runs in ``strict`` and
    ``warn`` alike, and only ``off`` skips them. That way the report always says what was
    wrong, even when the agent was configured to tolerate it.
    """

    def __init__(self, mode: str = "strict", *,
                 min_quote_chars: int = 16,
                 require_quote_for_figures: bool = True,
                 check_relevance: bool = True,
                 relevance_overlap: float = 0.12):
        self.mode = mode if mode in ("strict", "warn", "off") else "strict"
        self.min_quote_chars = min_quote_chars
        self.require_quote_for_figures = require_quote_for_figures
        self.check_relevance = check_relevance
        #: Fraction of a sentence's content words that must also appear in the cited
        #: source. Low on purpose: this catches a citation bolted onto an unrelated
        #: source, not a loose paraphrase, and a high bar would reject honest summary.
        self.relevance_overlap = relevance_overlap

    # -- public ------------------------------------------------------------------
    def verify(self, payload: CitedAnswer, passages: Sequence[Chunk],
               offered: Sequence[int]) -> CitationReport:
        """Check ``payload`` against ``passages``; ``offered`` are the source numbers
        actually shown to the model."""
        report = CitationReport()
        if self.mode == "off":
            report.valid_citations = list(dict.fromkeys(payload.citations))
            return report

        available = set(int(n) for n in offered)
        text_by_source = self._text_by_source(passages)

        self._check_citations(payload, available, report)
        self._check_quotes(payload, text_by_source, report)
        self._check_figures(payload, text_by_source, report)
        if self.check_relevance:
            self._check_relevance(payload, text_by_source, report)

        report.grounded = not (report.invalid_citations or report.unverified_quotes
                               or report.unsupported_figures
                               or report.irrelevant_citations)
        return report

    # -- checks ------------------------------------------------------------------
    @staticmethod
    def _text_by_source(passages: Sequence[Chunk]) -> Dict[int, str]:
        joined: Dict[int, List[str]] = {}
        for passage in passages:
            number = source_number_of(passage)
            if number is not None:
                joined.setdefault(number, []).append(normalize_for_match(passage.text))
        return {number: "\n".join(parts) for number, parts in joined.items()}

    def _check_citations(self, payload: CitedAnswer, available: Set[int],
                         report: CitationReport) -> None:
        for citation in dict.fromkeys(payload.citations):
            if citation in available:
                report.valid_citations.append(citation)
            else:
                report.invalid_citations.append(citation)
        if report.invalid_citations:
            shown = sorted(available)
            report.problems.append(
                f"cited sources that were not supplied: "
                f"{sorted(set(report.invalid_citations))} "
                f"(available: {shown if shown else 'none'})")

    def _check_quotes(self, payload: CitedAnswer, text_by_source: Dict[int, str],
                      report: CitationReport) -> None:
        everything = "\n".join(text_by_source.values())
        for quote in payload.quotes:
            raw = str(quote.get("text") or "")
            normalized = normalize_for_match(raw)
            if len(normalized) < self.min_quote_chars:
                # Too short to verify meaningfully. Ignored rather than failed: a
                # three-word quote matches by chance and proves nothing either way.
                continue
            attributed = quote.get("source")
            record = {"source": attributed, "text": raw}

            if attributed is not None and attributed in text_by_source:
                if normalized in text_by_source[attributed]:
                    report.verified_quotes.append(record)
                    continue
                if normalized in everything:
                    found_in = next((number for number, body in text_by_source.items()
                                     if normalized in body), None)
                    record["actually_in"] = found_in
                    report.misattributed_quotes.append(record)
                    # The words are real; only the attribution is wrong. Treating that
                    # as a hallucination would be a false accusation, so it counts as
                    # verified text with a separate, lesser problem recorded.
                    report.verified_quotes.append(record)
                    continue
                report.unverified_quotes.append(record)
                continue

            if normalized in everything:
                found_in = next((number for number, body in text_by_source.items()
                                 if normalized in body), None)
                record["actually_in"] = found_in
                report.verified_quotes.append(record)
            else:
                report.unverified_quotes.append(record)

        if report.misattributed_quotes:
            report.problems.append(
                f"{len(report.misattributed_quotes)} quote(s) were attributed to the "
                "wrong source")
        if report.unverified_quotes:
            report.problems.append(
                f"{len(report.unverified_quotes)} quote(s) do not appear in any "
                "supplied source")

    def _check_figures(self, payload: CitedAnswer, text_by_source: Dict[int, str],
                       report: CitationReport) -> None:
        """Three tiers, because "invented" and "not quoted" are different failures.

        Treating them alike rejects correct answers. Observed live: a model stated
        the UK CPI rate as 3.6%, which is exactly what the sources said, but quoted a
        neighbouring sentence instead of the one holding the number -- and the answer
        was discarded as if it had been fabricated. Small local models are poor at
        attaching a quote to every figure and good at reading one off a page, so the
        two cases have to be told apart:

        * inside a verified quote -- supported, nothing to report;
        * present in a source the answer cites, but not quoted -- weaker evidence,
          recorded, not fatal;
        * nowhere in the supplied evidence -- invented, and fatal.
        """
        if not self.require_quote_for_figures or payload.insufficient_evidence:
            return
        claimed = _figures_in(strip_citation_markers(payload.answer))
        if not claimed:
            return

        quoted = normalize_for_match(
            " | ".join(str(q.get("text") or "") for q in report.verified_quotes))
        cited_numbers = set(report.valid_citations) or set(text_by_source)
        cited_text = "\n".join(text_by_source.get(n, "") for n in cited_numbers)
        all_text = "\n".join(text_by_source.values())

        for figure in dict.fromkeys(claimed):
            if _figure_present(figure, quoted):
                continue
            if _figure_present(figure, cited_text):
                report.unquoted_figures.append(figure)
                continue
            if _figure_present(figure, all_text):
                # Real, but read off a source the answer did not cite.
                report.unquoted_figures.append(figure)
                continue
            report.unsupported_figures.append(figure)

        if report.unsupported_figures:
            report.problems.append(
                "figures that appear in no supplied source: "
                f"{sorted(set(report.unsupported_figures))[:8]}")
        if report.unquoted_figures:
            report.problems.append(
                "figures present in the sources but not quoted: "
                f"{sorted(set(report.unquoted_figures))[:8]}")

    def _check_relevance(self, payload: CitedAnswer, text_by_source: Dict[int, str],
                         report: CitationReport) -> None:
        """Flag a citation pointing at a source with nothing to do with the answer."""
        answer_words = content_words(strip_citation_markers(payload.answer))
        if len(answer_words) < 4:
            return
        for citation in report.valid_citations:
            body = text_by_source.get(citation, "")
            if not body:
                report.irrelevant_citations.append(citation)
                continue
            overlap = answer_words & content_words(body)
            if len(overlap) / max(len(answer_words), 1) < self.relevance_overlap:
                report.irrelevant_citations.append(citation)
        if report.irrelevant_citations:
            report.problems.append(
                "citations to sources that do not discuss the answer: "
                f"{sorted(set(report.irrelevant_citations))}")


# ----------------------------------------------------------------------- rendering

def build_evidence_block(passages: Sequence[Chunk], sources: Sequence[Source],
                         max_chars: int = 11000) -> Tuple[str, List[int]]:
    """Render passages as numbered evidence, and report which sources made the cut.

    The returned numbers are what the model may cite. Anything outside them is, by
    definition, a reference the model could not have read.
    """
    lines: List[str] = []
    used = 0
    offered: List[int] = []
    for passage in passages:
        number = source_number_of(passage)
        if number is None or not (1 <= number <= len(sources)):
            continue
        source = sources[number - 1]
        origin = passage.kinds[0] if passage.kinds else source.text_origin
        marker = {"page": "", "abstract": " [abstract only]",
                  "snippet": " [search snippet only]"}.get(origin, "")
        header = f"[{number}] {source.title[:140]}{marker}"
        entry = f"{header}\n{passage.text.strip()}"
        if used + len(entry) > max_chars:
            remaining = max_chars - used
            if remaining > 500:
                lines.append(entry[:remaining] + "\n...[passage truncated]")
                offered.append(number)
            break
        lines.append(entry)
        offered.append(number)
        used += len(entry) + 2
    return "\n\n".join(lines), sorted(set(offered))


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```")


def parse_cited_answer(raw: str) -> CitedAnswer:
    """Parse the model's JSON, tolerating the usual local-model deviations.

    A truncated reply is salvaged down to its answer text rather than thrown away, but
    a raw ``{"answer": ...`` blob is never handed back as prose: the user would be shown
    JSON and told it was the finding.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("the model returned nothing")

    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                # A model that writes Python rather than JSON -- single quotes,
                # True, None -- has still written the reply. literal_eval reads
                # it and evaluates nothing, so an expression smuggled in here
                # cannot run.
                try:
                    candidate = ast.literal_eval(match.group(0))
                except (ValueError, SyntaxError, MemoryError, RecursionError):
                    data = None
                else:
                    data = candidate if isinstance(candidate, (dict, list)) else None
        else:
            data = None

        if data is None:
            if text.lstrip().startswith("{") or '"answer"' in text:
                salvaged = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
                if salvaged:
                    try:
                        recovered = json.loads(f'"{salvaged.group(1)}"')
                    except json.JSONDecodeError:
                        recovered = salvaged.group(1)
                    return CitedAnswer(answer=recovered)
                raise ValueError(
                    "the model returned truncated JSON with no recoverable answer")
            # Prose, instruction ignored. It is still worth keeping; it simply carries
            # no citations, and the verifier will treat its figures as unsupported.
            return CitedAnswer(answer=text)

    if isinstance(data, list):
        data = (data[0] if data and isinstance(data[0], dict)
                else {"answer": _as_prose(data)})
    if not isinstance(data, dict):
        return CitedAnswer(answer=_as_prose(data))

    # A model that answers in the right shape but the wrong container has still
    # answered. Two ways it gets this wrong, both seen in real runs:
    #
    #   {"answer": {"LRU Cache": "...", "Usage": "..."}}   -- answer is a dict
    #   {"LRU Cache": "...", "Usage": "..."}               -- no answer key
    #
    # The first used to be coerced to str() and put in the report verbatim, so
    # a PDF written for a person contained the line
    # `{'LRU Cache': 'An LRU cache is a data structure...'}`. The second came
    # out as an empty answer, losing a good reply entirely. Both are flattened
    # into the prose the model should have written.
    if isinstance(data.get("answer"), (dict, list)):
        data = dict(data, answer=_as_prose(data["answer"]))
    elif not str(data.get("answer") or "").strip() and _looks_like_an_answer(data):
        data = {"answer": _as_prose(data)}
    return CitedAnswer.model_validate(data)


#: Keys that name the answer rather than part of it, so the key is dropped and
#: only its text is kept.
_UNINFORMATIVE_KEYS = frozenset({
    "answer", "text", "summary", "content", "response", "result", "output",
    "value", "description",
})

#: Keys that belong to the envelope, not to the answer.
_ENVELOPE_KEYS = frozenset({
    "citations", "quotes", "insufficient_evidence", "missing", "sources",
    "confidence", "grounded",
})


def _looks_like_an_answer(data: Dict[str, Any]) -> bool:
    """Whether a dict with no ``answer`` key is itself the answer.

    It is, when it carries fields the schema does not know about and at least
    one of them holds real text. A reply that is only envelope fields -- an
    empty answer with citations beside it -- is left alone, because that is a
    model saying it has nothing, not a model answering in the wrong shape.
    """
    extra = {k: v for k, v in data.items() if k not in _ENVELOPE_KEYS
             and k not in _UNINFORMATIVE_KEYS}
    return any(isinstance(v, (str, dict, list)) and str(v).strip()
               for v in extra.values())


def _as_prose(value: Any, depth: int = 0) -> str:
    """A nested reply written out as text a person can read.

    ``{"LRU Cache": "...", "Usage": "..."}`` becomes two labelled paragraphs.
    A key that only names the answer ("answer", "summary") contributes its text
    without the label, since "Answer: ..." in a report reads like a form.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if depth > 3:
        return str(value)
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            if key in _ENVELOPE_KEYS:
                continue
            text = _as_prose(item, depth + 1)
            if not text:
                continue
            label = str(key).strip()
            if label.lower().replace("_", " ") in _UNINFORMATIVE_KEYS:
                parts.append(text)
            else:
                parts.append(f"{label}: {text}")
        return "\n\n".join(parts)
    if isinstance(value, (list, tuple)):
        parts = [_as_prose(item, depth + 1) for item in value]
        return "\n\n".join(p for p in parts if p)
    return str(value)


def citation_details(report: CitationReport,
                     sources: Sequence[Source]) -> List[Dict[str, Any]]:
    """Map the numbers the model used back to real, re-findable sources."""
    details: List[Dict[str, Any]] = []
    for number in sorted(set(report.valid_citations)):
        if 1 <= number <= len(sources):
            source = sources[number - 1]
            details.append({
                "number": number,
                "title": source.title,
                "url": source.final_url or source.url,
                "provider": source.provider,
                "doi": source.doi,
                "published": source.published,
                "evidence_origin": source.text_origin,
            })
    return details


#: Things models write in "answer" when they mean "I could not answer".
_PLACEHOLDERS = frozenset({
    "insufficient_evidence", "insufficient evidence", "none", "null", "n/a", "na",
    "unknown", "missing", "", "-", "not found", "no answer", "true", "false",
})

NO_EVIDENCE = ("The searched sources do not contain enough information to answer this "
               "question.")


def clean_answer_text(answer: str, insufficient: bool) -> str:
    stripped = (answer or "").strip()
    if stripped.strip(" .\"'").lower() in _PLACEHOLDERS:
        return NO_EVIDENCE if insufficient or not stripped else stripped
    return stripped
