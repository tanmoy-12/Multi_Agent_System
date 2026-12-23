"""The research report.

Written so a reader can check it. Every claim carries a ``[n]``, every ``[n]`` resolves
to a numbered reference with a URL and an access date, and the report states, for each
source, whether the agent read the page or only a search snippet -- because a claim
resting on a snippet has not really been verified against the source at all.

The verification section is not decoration. It says how many quotes were checked, which
figures had no quote behind them, and which sources came from one domain. A report that
hides its own failures is the thing this agent exists not to produce.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from .citations import CitationReport
from .netguard import registrable_host
from .sources import Source, credibility


def _fence(text: str) -> str:
    """Keep page text from breaking the markdown around it."""
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def build_report(*, research_id: str, question: str, plan: Dict[str, Any],
                 sources: Sequence[Source], answers: Sequence[Dict[str, Any]],
                 summary: Optional[str], verification: Dict[str, Any],
                 limitations: Sequence[str], warnings: Sequence[str],
                 depth: str, models: Dict[str, Any],
                 metrics: Dict[str, Any]) -> str:
    """Render the full markdown report."""
    now = datetime.now(timezone.utc)
    lines: List[str] = [
        f"# Research: {question.strip() or 'untitled enquiry'}",
        "",
        f"*Research ID `{research_id}` · depth **{depth}** · "
        f"{now.strftime('%Y-%m-%d %H:%M UTC')}*",
        "",
    ]

    if summary and summary.strip():
        lines += ["## Summary", "", summary.strip(), ""]

    # -- findings -----------------------------------------------------------------
    if answers:
        lines += ["## Findings", ""]
        for index, answer in enumerate(answers, start=1):
            heading = answer.get("question") or f"Question {index}"
            lines += [f"### {index}. {heading}", ""]
            body = (answer.get("answer") or "").strip()
            lines += [body or "_No answer could be supported by the sources found._", ""]

            quotes = answer.get("verified_quotes") or []
            if quotes:
                lines += ["**Supporting quotations**", ""]
                for quote in quotes[:6]:
                    number = quote.get("actually_in") or quote.get("source")
                    label = f"[{number}]" if number else "[source]"
                    lines.append(f"> {_fence(quote.get('text', ''))} — {label}")
                lines.append("")

            if answer.get("grounded") is False:
                problems = answer.get("problems") or []
                lines += [
                    "> **Verification note.** This answer did not pass citation "
                    "checking: " + ("; ".join(problems) if problems else "unspecified")
                    + ".",
                    "",
                ]

    # -- sources ------------------------------------------------------------------
    lines += ["## Sources", ""]
    if not sources:
        lines += ["_No sources were retrieved._", ""]
    else:
        lines += ["| # | Source | Type | Evidence read | Credibility |",
                  "|---|---|---|---|---|"]
        origin_words = {"page": "full page", "abstract": "abstract only",
                        "snippet": "search snippet only", "none": "none"}
        for number, source in enumerate(sources, start=1):
            score = credibility(source)
            title = _fence(source.title)[:90] or "Untitled"
            url = source.final_url or source.url
            link = f"[{title}]({url})" if url else title
            lines.append(
                f"| {number} | {link} | {source.source_type} | "
                f"{origin_words.get(source.text_origin, source.text_origin)} | "
                f"{score['label']} ({score['score']:.2f}) |")
        lines.append("")

        lines += ["### References", ""]
        for number, source in enumerate(sources, start=1):
            lines.append(source.reference(number))
            lines.append("")

    # -- verification -------------------------------------------------------------
    lines += ["## Verification", ""]
    checked = verification.get("quotes_checked", 0)
    verified = verification.get("quotes_verified", 0)
    lines += [
        f"- Quotations checked against source text: **{verified} of {checked} verified**.",
        f"- Citations resolved to a real source: "
        f"**{verification.get('citations_valid', 0)}**"
        + (f", invalid: **{len(verification.get('citations_invalid', []))}**"
           if verification.get("citations_invalid") else ""),
        f"- Figures appearing in no source at all: "
        f"**{len(verification.get('figures_unsupported', []))}**"
        + (f" ({', '.join(map(str, verification['figures_unsupported'][:6]))})"
           if verification.get("figures_unsupported") else ""),
        f"- Figures found in the sources but not quoted: "
        f"**{len(verification.get('figures_unquoted', []))}**"
        + (f" ({', '.join(map(str, verification['figures_unquoted'][:6]))})"
           if verification.get("figures_unquoted") else ""),
        f"- Pages read in full: **{metrics.get('pages_fetched', 0)}** of "
        f"{metrics.get('fetch_attempts', 0)} attempted.",
    ]
    hosts = {registrable_host(s.final_url or s.url) for s in sources}
    hosts.discard("")
    if sources:
        lines.append(f"- Distinct domains cited: **{len(hosts)}** across "
                     f"{len(sources)} sources.")
        if len(hosts) == 1:
            lines.append("- **All sources come from one domain**; the findings are not "
                         "independently corroborated.")
    lines.append("")

    # -- limitations --------------------------------------------------------------
    everything = list(limitations) + [w for w in warnings if w not in limitations]
    if everything:
        lines += ["## Limitations", ""]
        lines += [f"- {item}" for item in everything]
        lines.append("")

    # -- method -------------------------------------------------------------------
    searches = plan.get("search_queries") or []
    lines += [
        "## Method",
        "",
        f"- Searched: {', '.join(repr(q) for q in searches[:8]) or 'no queries issued'}.",
        f"- Providers reached: {', '.join(metrics.get('providers_used', [])) or 'none'}.",
        f"- Sub-questions answered separately: {len(answers)}.",
        f"- Model: {models.get('text_model') or 'none'} "
        f"({metrics.get('model_calls', 0)} call(s)).",
        "",
        "Claims are attributed to the numbered sources above. Each quotation was matched "
        "character for character against the retrieved text of the source it is "
        "attributed to; figures with no such quotation behind them are listed under "
        "Verification rather than presented as findings. A source marked *search "
        "snippet only* was not read directly -- the snippet is the search engine's "
        "summary, and a claim resting on it is weaker than one drawn from the page.",
        "",
        "Credibility scores describe provenance (venue, DOI, whether the page was read) "
        "and are not a measure of whether a claim is true.",
        "",
    ]
    return "\n".join(lines)


def build_digest(question: str, sources: Sequence[Source],
                 passages: Sequence[Any], limit: int = 6) -> str:
    """The model-free answer: ranked sources and their own words.

    This is what ``quick`` depth returns, and what any depth falls back to when the
    model is unavailable or its answer fails verification. It states nothing that is not
    a direct quotation, so there is nothing in it to hallucinate.
    """
    if not sources:
        return ("No sources were found for this question. Nothing is stated here "
                "because nothing was retrieved.")

    lines = [f"Found {len(sources)} source(s) for: {question.strip()}",
             "",
             "No model wrote the text below; each entry is the source's own words."]
    for number, source in enumerate(sources[:limit], start=1):
        text = source.evidence_text.strip().replace("\n", " ")
        if len(text) > 420:
            text = text[:420].rsplit(" ", 1)[0] + "..."
        origin = {"page": "from the page", "abstract": "from the abstract",
                  "snippet": "from the search snippet"}.get(source.text_origin,
                                                            "no text available")
        lines += ["", f"[{number}] {source.title.strip() or 'Untitled'} "
                      f"({source.provider}, {origin})"]
        if text:
            lines.append(f'    "{text}"')
        url = source.final_url or source.url
        if url:
            lines.append(f"    {url}")
    return "\n".join(lines)
