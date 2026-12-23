"""The source record, and the deduplication, dating and ranking applied to it.

Everything a provider returns becomes a :class:`Source`. The agent cites sources by
number, so the list's order and membership are part of the contract: a source removed
after the numbering is fixed would silently renumber every citation. Ordering therefore
happens once, before the evidence is built, and never again.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

from .netguard import canonical_url, registrable_host

#: Source kinds, roughly ordered by how much a claim drawn from one can be relied on.
SOURCE_TYPES = ("academic", "preprint", "reference", "news", "web", "unknown")

#: A DOI, as registered: "10." then a registrant code, then anything.
_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")

#: A four-digit year anywhere in a date string. The submission wrote this pattern as
#: r"(\\d{4})", which in a raw string means a literal backslash followed by "d{4}" and
#: so matched nothing; every dated filter then discarded every result.
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b")

#: Domains whose material is published under editorial or peer review. Used only to
#: explain a score to the reader, never to decide whether a claim is true.
_REPUTABLE_SUFFIXES = (".edu", ".ac.uk", ".gov", ".gov.uk", ".int", ".mil")
_REPUTABLE_HOSTS = frozenset({
    "nature.com", "science.org", "sciencedirect.com", "springer.com", "wiley.com",
    "tandfonline.com", "cambridge.org", "oup.com", "jamanetwork.com", "bmj.com",
    "thelancet.com", "nejm.org", "plos.org", "acm.org", "ieee.org", "arxiv.org",
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "who.int", "oecd.org",
    "worldbank.org", "imf.org", "europa.eu", "un.org", "nasa.gov", "nist.gov",
    "reuters.com", "apnews.com", "bbc.co.uk", "bbc.com", "ft.com", "economist.com",
    "wikipedia.org",
})

#: Sites that aggregate or republish. Not untrustworthy, but a claim resting only on one
#: of these has not been corroborated by a primary source.
_AGGREGATOR_HOSTS = frozenset({
    "medium.com", "substack.com", "blogspot.com", "wordpress.com", "quora.com",
    "reddit.com", "pinterest.com", "slideshare.net", "scribd.com", "coursehero.com",
})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Source(BaseModel):
    """One discovered source, with everything needed to cite and re-find it."""

    title: str = "Untitled"
    url: str = ""
    provider: str = "Unknown"
    source_type: str = "web"
    published: str = ""
    doi: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    snippet: str = ""
    abstract: str = ""
    journal: Optional[str] = None
    publisher: Optional[str] = None
    citation_count: Optional[int] = None
    pdf_url: Optional[str] = None

    #: Filled in by the fetcher. Empty until (and unless) the page is actually read.
    content: str = ""
    fetch_status: str = "not_fetched"  # not_fetched | fetched | skipped | failed
    fetch_detail: str = ""
    final_url: str = ""

    retrieved_at: str = Field(default_factory=_now)

    @field_validator("title", "provider", "snippet", "abstract", "published",
                     "content", mode="before")
    @classmethod
    def _as_text(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return " ".join(str(v) for v in value if v)
        return str(value)

    @field_validator("authors", mode="before")
    @classmethod
    def _as_authors(cls, value: Any) -> List[str]:
        if not value:
            return []
        if isinstance(value, str):
            return [value]
        return [str(v).strip() for v in value if v and str(v).strip()]

    @field_validator("doi", mode="before")
    @classmethod
    def _clean_doi(cls, value: Any) -> Optional[str]:
        """Normalise the three shapes providers return: bare, https://doi.org/, doi:."""
        if not value:
            return None
        text = str(value).strip()
        for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/",
                       "doi:", "DOI:"):
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix):]
                break
        return text.strip() or None

    # -- derived ------------------------------------------------------------------
    @property
    def doi_valid(self) -> bool:
        return bool(self.doi and _DOI_RE.match(self.doi))

    @property
    def year(self) -> Optional[int]:
        match = _YEAR_RE.search(self.published or "")
        return int(match.group(1)) if match else None

    @property
    def host(self) -> str:
        return registrable_host(self.final_url or self.url)

    @property
    def evidence_text(self) -> str:
        """The best text available for this source, longest first.

        Fetched page content beats an abstract, which beats a search snippet. A snippet
        is a provider's summary, not the source's own words, so a quote verified only
        against a snippet is weaker evidence -- see ``text_origin``.
        """
        for candidate in (self.content, self.abstract, self.snippet):
            if candidate and candidate.strip():
                return candidate.strip()
        return ""

    @property
    def text_origin(self) -> str:
        if self.content.strip():
            return "page"
        if self.abstract.strip():
            return "abstract"
        if self.snippet.strip():
            return "snippet"
        return "none"

    def reference(self, number: int) -> str:
        """One bibliography line."""
        bits: List[str] = [f"[{number}] {self.title.strip() or 'Untitled'}"]
        if self.authors:
            shown = ", ".join(self.authors[:3])
            if len(self.authors) > 3:
                shown += " et al."
            bits.append(shown)
        if self.journal:
            bits.append(str(self.journal))
        if self.published:
            bits.append(str(self.published))
        if self.doi:
            bits.append(f"doi:{self.doi}")
        if self.url:
            bits.append(self.url)
        bits.append(f"accessed {self.retrieved_at[:10]}")
        return ". ".join(b for b in bits if b)


def credibility(source: Source) -> Dict[str, Any]:
    """A transparent, rule-based score with its reasons attached.

    This is a sorting aid and a disclosure, not a probability that a claim is true. Every
    contribution is listed so a reader can disagree with the weighting, and the returned
    dict says plainly that it is not a scientific measure.
    """
    score = 0.0
    reasons: List[str] = []

    if source.source_type == "academic":
        score += 0.30
        reasons.append("peer-reviewed venue (+0.30)")
    elif source.source_type == "preprint":
        score += 0.12
        reasons.append("preprint, not peer reviewed (+0.12)")
    elif source.source_type == "reference":
        score += 0.15
        reasons.append("reference work (+0.15)")

    if source.doi_valid:
        score += 0.20
        reasons.append("registered DOI (+0.20)")

    host = source.host
    if host:
        if host in _REPUTABLE_HOSTS or host.endswith(_REPUTABLE_SUFFIXES):
            score += 0.20
            reasons.append(f"recognised publisher {host} (+0.20)")
        elif host in _AGGREGATOR_HOSTS or any(
                host.endswith("." + a) for a in _AGGREGATOR_HOSTS):
            score -= 0.10
            reasons.append(f"user-published platform {host} (-0.10)")

    origin = source.text_origin
    if origin == "page":
        score += 0.20
        reasons.append("full page text was read (+0.20)")
    elif origin == "abstract":
        score += 0.12
        reasons.append("abstract available (+0.12)")
    elif origin == "snippet":
        score += 0.04
        reasons.append("search snippet only (+0.04)")
    else:
        reasons.append("no text could be read (0.00)")

    if source.authors:
        score += 0.05
        reasons.append("named authors (+0.05)")
    if source.year:
        score += 0.05
        reasons.append(f"dated {source.year} (+0.05)")
    if (source.citation_count or 0) >= 50:
        score += 0.05
        reasons.append(f"cited {source.citation_count} times (+0.05)")

    score = round(max(0.0, min(score, 1.0)), 2)
    label = "high" if score >= 0.70 else "medium" if score >= 0.40 else "low"
    return {
        "score": score,
        "label": label,
        "reasons": reasons,
        "note": "Rule-based disclosure of provenance, not a probability that the "
                "source is correct.",
    }


def _dedupe_keys(source: Source) -> List[str]:
    """Every identity this record could share with another."""
    keys: List[str] = []
    if source.doi_valid:
        keys.append(f"doi:{source.doi.lower()}")
    canonical = canonical_url(source.url)
    if canonical:
        keys.append(f"url:{canonical}")
    title_key = re.sub(r"[^a-z0-9]+", " ", (source.title or "").lower()).strip()
    # Short titles collide by accident ("Introduction", "Abstract"), so only a title
    # long enough to identify a document is used as an identity.
    if len(title_key) > 20:
        keys.append(f"title:{title_key}")
    return keys


def dedupe_sources(sources: Iterable[Source]) -> List[Source]:
    """Collapse the same document reached by different routes, keeping first order.

    Matched on DOI first (authoritative across publishers and mirrors), then on the
    canonical URL, then on a normalised title. When two records describe one document
    they are merged rather than one being thrown away, so an OpenAlex entry carrying an
    abstract is not lost to a bare web hit for the same paper that happened to arrive
    first.
    """
    groups: List[Source] = []
    index_of: Dict[str, int] = {}

    for source in sources:
        keys = _dedupe_keys(source)
        if not keys:
            continue

        hit = next((index_of[k] for k in keys if k in index_of), None)
        if hit is None:
            groups.append(source)
            position = len(groups) - 1
        else:
            incumbent = groups[hit]
            groups[hit] = (_merge(incumbent, source)
                           if _richness(source) > _richness(incumbent)
                           else _merge(source, incumbent))
            position = hit

        for key in keys:
            index_of.setdefault(key, position)

    return groups


def _richness(source: Source) -> int:
    """How much this record tells us, used to pick a winner among duplicates."""
    return (len(source.content) // 500 * 4
            + (3 if source.abstract else 0)
            + (2 if source.doi_valid else 0)
            + (1 if source.authors else 0)
            + (1 if source.published else 0)
            + (1 if source.snippet else 0))


def _merge(poorer: Source, richer: Source) -> Source:
    """Fill the richer record's gaps from the poorer one; never overwrite."""
    data = richer.model_dump()
    for field_name, value in poorer.model_dump().items():
        if not data.get(field_name) and value:
            data[field_name] = value
    # Both providers found it, which is itself worth recording.
    if poorer.provider and poorer.provider not in data["provider"]:
        data["provider"] = f"{data['provider']}, {poorer.provider}"
    return Source.model_validate(data)


def filter_by_year(sources: Sequence[Source], year_from: Optional[int],
                   year_to: Optional[int]) -> tuple[List[Source], List[Source]]:
    """Split sources into those inside the date window and those excluded.

    Undated sources are **kept**, and reported. Dropping them would quietly discard most
    web pages, which rarely publish a machine-readable date, and leave the user believing
    a filter had been applied cleanly when it had in fact removed good evidence.
    """
    if year_from is None and year_to is None:
        return list(sources), []

    kept: List[Source] = []
    dropped: List[Source] = []
    for source in sources:
        year = source.year
        if year is None:
            kept.append(source)
            continue
        if year_from is not None and year < year_from:
            dropped.append(source)
            continue
        if year_to is not None and year > year_to:
            dropped.append(source)
            continue
        kept.append(source)
    return kept, dropped


_TYPE_RANK = {kind: index for index, kind in enumerate(SOURCE_TYPES)}

#: Two characters is the floor, not three. "UK", "US", "AI", "EU", "UN", "5G" and
#: "Q3" are among the most discriminating terms a question can contain, and a
#: three-character minimum silently drops every one of them -- which is how a search
#: for the current UK inflation rate came back ranking US sources first.
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\-]{1,}")

_RANK_STOPWORDS = frozenset("""
about after also and any are as at be because been being both but by can could did
do does for from had has have he how if in into is it its me my no not now of on
only or other our out over own same she should so some such than that the their
them then there these they this those through to too up us was we were what when
where which while who why will with would you your
""".split())


#: Acronyms, read from the original casing. Needed because folding case first makes
#: "US" the country indistinguishable from "us" the pronoun; the pronoun must stay a
#: stopword, and the country must not.
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,5}\b")


def _terms(text: str) -> set:
    raw = text or ""
    found = {word for word in _WORD_RE.findall(raw.lower())
             if word not in _RANK_STOPWORDS}
    found |= {acronym.lower() for acronym in _ACRONYM_RE.findall(raw)}
    return found


def _source_terms(source: Source) -> set:
    return _terms(f"{source.title} {source.snippet} {source.abstract} "
                  f"{source.journal or ''} {source.content[:4000]}")


def relevance(source: Source, question: str,
              weights: Optional[Dict[str, float]] = None) -> float:
    """How much of the question this source actually covers, 0.0 to 1.0.

    Ranking without this is how a search for the current UK inflation rate returns a
    gravitational-wave preprint at position two: the preprint has a DOI and a journal,
    so it wins on provenance alone. Provenance says a source is *trustworthy*, never
    that it is *about the question*, and a trustworthy answer to a different question
    is still the wrong source.

    ``weights`` makes the measure discriminating rather than merely present. Counting
    terms equally, a US page matching "current/inflation/rate" ties a UK page matching
    "inflation/rate/UK" -- three of four either way -- even though "UK" is the only
    term that decides which page answers the question. Weighting each term by how rare
    it is across the candidate pool puts the weight on exactly the terms that separate
    the candidates, which is what :func:`term_weights` computes.
    """
    wanted = _terms(question)
    if not wanted:
        return 1.0
    haystack = _source_terms(source)
    if weights is None:
        return len(wanted & haystack) / len(wanted)
    total = sum(weights.get(term, 1.0) for term in wanted)
    if total <= 0:
        return 0.0
    matched = sum(weights.get(term, 1.0) for term in wanted & haystack)
    return matched / total


def term_weights(question: str, sources: Sequence[Source]) -> Dict[str, float]:
    """Inverse document frequency of each question term across the candidates.

    The candidate pool is a real corpus and it is already in memory, so no external
    statistics are needed. A term in every candidate carries no information about
    which to prefer and sinks towards zero weight; a term in one or two carries almost
    all of it.
    """
    wanted = _terms(question)
    if not wanted or not sources:
        return {term: 1.0 for term in wanted}
    corpus = [_source_terms(source) for source in sources]
    total = len(corpus)
    weights: Dict[str, float] = {}
    for term in wanted:
        appearances = sum(1 for document in corpus if term in document)
        # Smoothed IDF, floored so a universal term still counts for something: a
        # source missing it entirely should not be treated as equally on-topic.
        weights[term] = max(0.15, math.log((total + 1) / (appearances + 1)) + 0.2)
    return weights


def rank_sources(sources: Sequence[Source], *, question: str = "",
                 prefer_recent: bool = False,
                 min_relevance: float = 0.0) -> List[Source]:
    """Order sources so the numbering a reader sees is the useful one.

    Relevance to the question leads, because an off-topic source is useless however
    well published it is. Credibility breaks ties, then whether the full text was
    read -- only a source that was read can support a verified quote.

    Relevance is banded rather than used raw so that a 0.52 does not outrank a 0.50 on
    noise; within a band the ordering is by provenance, which is the stable signal.
    """
    pool = list(sources)
    weights = term_weights(question, pool) if question else None

    def key(source: Source):
        match = relevance(source, question, weights) if question else 1.0
        # Bands of 0.2: clearly relevant, partly, barely, not.
        band = -int(match * 5)
        score = credibility(source)["score"]
        has_text = {"page": 2, "abstract": 1}.get(source.text_origin, 0)
        recency = (source.year or 0) if prefer_recent else 0
        return (band, -score, -has_text, -recency,
                _TYPE_RANK.get(source.source_type, len(SOURCE_TYPES)),
                source.title.lower())

    ordered = sorted(pool, key=key)
    if question and min_relevance > 0:
        kept = [s for s in ordered if relevance(s, question, weights) >= min_relevance]
        # Never return nothing on a strict threshold: a thin result beats no result,
        # and the report records how little was found.
        return kept or ordered
    return ordered
