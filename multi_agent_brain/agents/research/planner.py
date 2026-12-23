"""Deciding what to search for, and whether to search at all.

Two judgements happen here.

**Does this need the live web?** The user's own framing: some questions need current
information and must be answered from sources with citations; others are general
knowledge the model can answer directly. Getting this wrong in either direction is
costly -- searching for "explain what recursion is" wastes a minute and cites a tutorial
for a definition, while answering "who won yesterday's match" from model weights
produces a confident, cited-looking lie. The detector is deliberately biased towards
searching: a needless search is slow, a needless hallucination is wrong.

**What to search for?** A question is not a good query. "What are the health effects of
intermittent fasting for people with type 2 diabetes?" returns forum posts; the terms
alone return studies. Queries are derived deterministically and, at ``deep`` depth, the
model is asked to improve them -- but its output is validated and merged with the
deterministic set rather than replacing it, so a bad plan degrades the run instead of
wrecking it.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: Words that carry no search signal. Short list on purpose: aggressive stop-wording
#: destroys phrases like "World Health Organization" that matter as a unit.
_STOP = frozenset("""
a about above after again against all also am an and any are aren as at be because
been before being below between both but by can cannot could did do does doing done
down during each few for from further had has have having he her here hers him his
how however i if in into is it its itself just latest like me more most much must my
no nor not now of off on once only or other ought our out over own please same shall
she should since so some such tell than that the their them then there these they
this those through to too under until up us very was we were what whats when where
which while who whom why will with within would you your yours
research study studies paper papers article articles information find give show
""".split())

#: Signals that the answer changes over time and must come from live sources.
_LIVE_MARKERS = (
    "latest", "current", "currently", "right now", "today", "tonight", "yesterday",
    "this week", "this month", "this year", "recent", "recently", "newest", "new",
    "up to date", "up-to-date", "as of", "so far", "news", "breaking", "update",
    "updates", "upcoming", "trending", "live", "ongoing", "still",
    "price", "prices", "pricing", "cost", "costs", "stock", "share price", "market cap",
    "exchange rate", "weather", "forecast", "schedule", "fixture", "score", "scores",
    "release date", "released", "launch", "launched", "announced", "announcement",
    "who is the", "who are the", "how many", "how much", "statistics", "figures",
    "state of the art", "benchmark", "leaderboard", "version", "deprecated",
)

#: Signals the question is about durable knowledge a model can answer unaided.
_STATIC_MARKERS = (
    "explain", "what is the difference", "how does", "how do", "why does", "why do",
    "define", "definition of", "meaning of", "concept of", "intuition", "analogy",
    "example of", "write", "derive", "prove", "summarise", "summarize",
    "pros and cons", "advantages and disadvantages", "compare the concepts",
)

#: Verbs that open an instruction rather than name a subject. "Research what the
#: current UK rate is" is a request to go and look, not a request for scholarship;
#: counting the imperative as a scholarly marker switched the academic indexes on
#: for a question about today's figures and filled the results with papers.
_LEADING_IMPERATIVE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:research|study|review|survey|investigate|look\s+up|"
    r"find\s+out|search\s+for|tell\s+me|check)\b[:,]?\s*", re.IGNORECASE)

#: Signals the question wants published scholarship rather than today's facts.
_SCHOLARLY_MARKERS = (
    "research", "study", "studies", "paper", "papers", "literature", "evidence",
    "trial", "trials", "meta-analysis", "meta analysis", "systematic review",
    "peer-reviewed", "peer reviewed", "findings", "methodology", "experiment",
    "hypothesis", "theory", "scholarly", "academic", "journal", "publication",
    "state of the art", "benchmark", "survey of", "review of the",
)

#: Signals the question wants a current fact, where a 2009 journal article is simply
#: the wrong kind of source however well published it is.
_CURRENT_FACT_MARKERS = (
    "price", "prices", "pricing", "cost of", "rate", "stock", "share price",
    "market cap", "exchange rate", "weather", "forecast", "schedule", "fixture",
    "score", "scores", "release date", "released", "launch", "launched",
    "announced", "announcement", "news", "breaking", "today", "yesterday",
    "this week", "right now", "currently", "who is the", "who won", "when did",
    "version", "deprecated", "available", "in stock",
)

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
#: One character is enough to start a term, because "UK", "US", "AI", "EU", "5G"
#: and "Q3" are among the most discriminating things a question can contain. The
#: length filter below keeps them while still dropping single letters.
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*")

#: An acronym is always a keyword, whatever the frequency count says. Both shapes
#: matter: letter-leading ("UK", "LTE", "GDPR") and digit-leading ("5G", "3D", "4K").
_ACRONYM_RE = re.compile(r"\b(?:[A-Z][A-Z0-9]{1,5}|\d[A-Z]{1,4})\b")

#: Phrases that tell the agent how hard to work rather than what to look for.
#: Left in, they become search terms: "What is the current UK inflation rate? Do a
#: quick search." searched for "current inflation rate quick search".
_DIRECTIVE_RE = re.compile(
    r"\s*(?:please\s+)?(?:do|run|perform|make|conduct|carry out)?\s*"
    r"\ba?\s*(?:quick|brief|fast|thorough|exhaustive|comprehensive|in-depth|deep|"
    r"detailed|standard)\s+"
    r"(?:search|research|review|investigation|look|analysis|study)\b[.!]?",
    re.IGNORECASE)


def strip_directives(question: str) -> str:
    """Remove "do a quick search"-style instructions from the question text.

    The depth they ask for is read separately, by the agent. What is left here is the
    question itself, which is what should reach a search engine.
    """
    cleaned = _DIRECTIVE_RE.sub(" ", question or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .,;:")
    # If the directive was the whole message, keep the original rather than nothing.
    return cleaned if len(cleaned) >= 8 else (question or "").strip()
_QUOTED_RE = re.compile(r'"([^"]{3,80})"')


@dataclass
class ResearchPlan:
    objective: str
    subquestions: List[str] = field(default_factory=list)
    search_queries: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    needs_live_information: bool = True
    live_reason: str = ""
    domain: str = "general"
    include_web: bool = True
    include_academic: bool = True
    source: str = "deterministic"      # deterministic | model | model+deterministic
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "objective": self.objective,
            "subquestions": list(self.subquestions),
            "search_queries": list(self.search_queries),
            "keywords": list(self.keywords),
            "needs_live_information": self.needs_live_information,
            "live_reason": self.live_reason,
            "domain": self.domain,
            "include_web": self.include_web,
            "include_academic": self.include_academic,
            "planner": self.source,
            "note": self.note,
        }


# ------------------------------------------------------------------------ keywords

def keywords(text: str, limit: int = 10) -> List[str]:
    """Content terms for building search queries, most useful first.

    Order of preference: quoted phrases the user wrote, acronyms, multi-word proper
    nouns, then the remaining content words by frequency.

    Two details matter and both were wrong at first. A capitalised word at the start
    of a sentence is not a proper noun -- treating it as one turned "Compare 5G and
    LTE latency" into a query for the phrase "Compare LTE". And a term already
    covered by a longer phrase is not added again, or the query repeats itself.
    """
    phrases = [p.strip() for p in _QUOTED_RE.findall(text or "") if p.strip()]
    remainder = _QUOTED_RE.sub(" ", text or "")

    acronyms: List[str] = []
    for acronym in _ACRONYM_RE.findall(remainder):
        if acronym.lower() not in _STOP and acronym not in acronyms:
            acronyms.append(acronym)

    # Sentence-initial position, so capitalisation there carries no information.
    sentence_starts = {
        match.group(1) for match in
        re.finditer(r"(?:^|[.!?]\s+)([A-Z][a-zA-Z]*)", remainder.strip())}

    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(remainder):
        token = raw.strip(".,;:!?-")
        if not token or token.lower() in _STOP:
            continue
        if len(token) > 2 or token in acronyms:
            tokens.append(token)

    # Runs of two or more capitalised words: "World Health Organization".
    proper: List[str] = []
    run: List[str] = []
    for token in tokens:
        looks_proper = (token[0].isupper() and len(token) > 2
                        and token not in acronyms
                        and token not in sentence_starts)
        if looks_proper:
            run.append(token)
            continue
        if len(run) > 1:
            proper.append(" ".join(run))
        run = []
    if len(run) > 1:
        proper.append(" ".join(run))

    counted = Counter(token.lower() for token in tokens)
    casing: Dict[str, str] = {}
    for token in tokens:
        casing.setdefault(token.lower(), token)
    singles = [casing[word] for word, _ in counted.most_common(limit * 2)
               if word in casing]

    out: List[str] = []
    for candidate in phrases + acronyms + proper + singles:
        lowered = candidate.lower()
        if lowered in {existing.lower() for existing in out}:
            continue
        # A single word already inside a phrase or proper noun adds nothing to a
        # query but length, and repeating it skews the engine's term weighting.
        if " " not in candidate and any(
                re.search(rf"\b{re.escape(lowered)}\b", existing.lower())
                for existing in out if " " in existing):
            continue
        out.append(candidate)
    return out[:limit]


# ---------------------------------------------------------------- live-information

def needs_live_information(question: str) -> tuple[bool, str]:
    """Decide whether the question requires sources rather than model knowledge."""
    text = (question or "").strip().lower()
    if not text:
        return False, "no question was given"

    for marker in _LIVE_MARKERS:
        if marker in text:
            return True, f"the question asks for information that changes over time ('{marker}')"

    current_year = datetime.now(timezone.utc).year
    for match in _YEAR_RE.finditer(text):
        # A recent or future year means the answer post-dates most training data.
        if int(match.group(1)) >= current_year - 1:
            return True, f"the question refers to {match.group(1)}"

    # A proper noun the model may not know -- a product, a company, a person -- is
    # worth checking against sources even when nothing else flags the question.
    if re.search(r"\b(?:who|where|when)\b", text):
        return True, "the question asks for a fact about a specific entity"

    for marker in _STATIC_MARKERS:
        if text.startswith(marker) or f" {marker}" in text:
            return (False,
                    f"the question asks for an explanation of durable knowledge "
                    f"('{marker}'), which does not require live sources")

    return True, "no signal that the answer is stable over time, so sources are used"


# ------------------------------------------------------------------- query building

def derive_queries(question: str, terms: Sequence[str], profile) -> List[str]:
    """Deterministic query set: the question, then progressively term-only variants."""
    queries: List[str] = []

    def add(candidate: str) -> None:
        candidate = re.sub(r"\s+", " ", candidate).strip(" ?.,;:")
        if candidate and candidate.lower() not in {q.lower() for q in queries}:
            queries.append(candidate)

    cleaned = re.sub(r"\s+", " ", (question or "").strip())
    add(cleaned)

    if terms:
        add(" ".join(terms[:5]))
    if len(terms) >= 2 and profile.max_queries > 2:
        add(" ".join(terms[:4]) + " evidence findings")
    if len(terms) >= 2 and profile.max_queries > 3:
        add(" ".join(terms[:3]) + " limitations criticism")
    if len(terms) >= 2 and profile.max_queries > 5:
        add(" ".join(terms[:3]) + " review overview")
        add(" ".join(terms[:2]) + f" {datetime.now(timezone.utc).year}")

    return queries[:profile.max_queries]


def derive_subquestions(question: str, terms: Sequence[str], profile) -> List[str]:
    """Split the question into parts the report answers separately.

    An explicit multi-part question is split on its own conjunctions first; that is
    real structure the user wrote, and it beats any template.
    """
    cleaned = re.sub(r"\s+", " ", (question or "").strip())
    parts = [p.strip(" ?.,;:") for p in re.split(r"\s*(?:\?|;|\band also\b)\s*", cleaned)
             if len(p.strip()) > 12]

    subquestions: List[str] = []
    for part in parts:
        if part.lower() not in {s.lower() for s in subquestions}:
            subquestions.append(part if part.endswith("?") else part + "?")
    if not subquestions:
        subquestions = [cleaned or "the research question"]

    if (getattr(profile, "pad_subquestions", True)
            and len(subquestions) < profile.max_subquestions and terms):
        subject = " ".join(terms[:4])
        for template in (f"What evidence is reported about {subject}?",
                         f"What limitations or disagreements are reported about {subject}?"):
            if len(subquestions) >= profile.max_subquestions:
                break
            if template.lower() not in {s.lower() for s in subquestions}:
                subquestions.append(template)

    return subquestions[:profile.max_subquestions]


_DOMAINS = {
    "computing": ("software", "algorithm", "machine learning", "artificial intelligence",
                  "llm", "neural", "programming", "database", "security", "api",
                  "model", "compute", "gpu", "agent"),
    "medicine": ("health", "clinical", "patient", "disease", "drug", "therapy",
                 "diagnosis", "vaccine", "trial", "symptom"),
    "climate": ("climate", "emission", "carbon", "warming", "renewable",
                "sustainability", "biodiversity"),
    "economics": ("economy", "inflation", "market", "gdp", "trade", "price",
                  "investment", "unemployment", "tariff"),
    "law": ("law", "legal", "regulation", "court", "statute", "compliance", "gdpr"),
    "education": ("education", "student", "teaching", "curriculum", "learning outcome"),
}


def classify_domain(question: str) -> str:
    text = (question or "").lower()
    for domain, markers in _DOMAINS.items():
        if any(marker in text for marker in markers):
            return domain
    return "general"


def wants_scholarship(question: str) -> bool:
    """Should the academic indexes be searched for this question?

    Searching them unconditionally is what made a query about the current UK
    inflation rate return a gravitational-wave preprint: four of the five providers
    only index papers, so four fifths of the candidate pool was scholarship whatever
    the question asked. A question about a current fact is better served by the web
    alone, and one about research is better served by the indexes.

    When neither signal appears the indexes stay on, because a missing paper costs
    the user more than an extra irrelevant result they can see and ignore.
    """
    text = (question or "").lower()
    # Judge the subject, not the instruction wrapped around it.
    subject = _LEADING_IMPERATIVE_RE.sub("", text, count=1)
    scholarly = any(marker in subject for marker in _SCHOLARLY_MARKERS)
    current = any(marker in subject for marker in _CURRENT_FACT_MARKERS)
    if scholarly:
        return True
    if current:
        return False
    return True


def build_plan(question: str, profile, *, include_web: bool = True,
               include_academic: bool = True) -> ResearchPlan:
    """The deterministic plan. Always produced, even when a model plan follows."""
    question = strip_directives(question)
    terms = keywords(question)
    live, reason = needs_live_information(question)

    # A question after a current fact is not served by paper indexes, so they are
    # turned off unless the caller asked for them explicitly.
    scholarly = wants_scholarship(question)
    if include_academic and not scholarly:
        include_academic = False

    return ResearchPlan(
        objective=re.sub(r"\s+", " ", (question or "").strip()),
        subquestions=derive_subquestions(question, terms, profile),
        search_queries=derive_queries(question, terms, profile),
        keywords=terms,
        needs_live_information=live,
        live_reason=reason,
        domain=classify_domain(question),
        include_web=include_web,
        include_academic=include_academic,
        source="deterministic",
        note=("" if scholarly else
              "the academic indexes were skipped: this question asks for a current "
              "fact, not for published research"),
    )


# -------------------------------------------------------------------- model planning

def merge_model_plan(plan: ResearchPlan, raw: str, profile) -> ResearchPlan:
    """Fold a model-written plan into the deterministic one.

    Merged, never substituted. The model is good at naming a sub-question the keyword
    heuristic missed and bad at staying inside a budget, so its contributions are added
    behind the deterministic ones and the whole list is then truncated. A plan that
    fails to parse costs nothing: the deterministic plan was already complete.
    """
    try:
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if fence:
            text = fence.group(1).strip()
        data = json.loads(text)
    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
        plan.note = f"the model's plan could not be read ({exc.__class__.__name__}); " \
                    "the derived plan was used"
        return plan

    if not isinstance(data, dict):
        plan.note = "the model's plan was not an object; the derived plan was used"
        return plan

    def strings(key: str) -> List[str]:
        value = data.get(key)
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        out: List[str] = []
        for item in value:
            if not isinstance(item, (str, int, float)):
                continue
            cleaned = re.sub(r"\s+", " ", str(item)).strip(" ?.,;:")
            # A "query" longer than this is the model restating the prompt.
            if 3 <= len(cleaned) <= 180:
                out.append(cleaned)
        return out

    def extend(existing: List[str], additions: List[str], limit: int) -> List[str]:
        seen = {item.lower() for item in existing}
        for addition in additions:
            if len(existing) >= limit:
                break
            if addition.lower() not in seen:
                existing.append(addition)
                seen.add(addition.lower())
        return existing

    added_queries = strings("search_queries")
    added_questions = [q if q.endswith("?") else q + "?" for q in strings("subquestions")]

    before = (len(plan.search_queries), len(plan.subquestions))
    plan.search_queries = extend(plan.search_queries, added_queries, profile.max_queries)
    plan.subquestions = extend(plan.subquestions, added_questions,
                               profile.max_subquestions)
    plan.keywords = extend(list(plan.keywords), strings("keywords"), 12)

    domain = data.get("domain")
    if isinstance(domain, str) and domain.strip() and plan.domain == "general":
        plan.domain = domain.strip()[:60]

    gained = (len(plan.search_queries) - before[0], len(plan.subquestions) - before[1])
    plan.source = "model+deterministic"
    plan.note = (f"the model added {gained[0]} search quer(y/ies) and "
                 f"{gained[1]} sub-question(s)")
    return plan
