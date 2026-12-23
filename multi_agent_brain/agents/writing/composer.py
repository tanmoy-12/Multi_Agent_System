"""Assembling the document.

Everything here is deterministic. The headings, the status ledger, the per-finding
sections, the outstanding list and the reference list are built from the upstream
contracts with no model involved, which is what makes the document trustworthy when
Ollama is stopped, overloaded, or simply wrong.

Model prose, when there is any, is inserted into one or two named slots. Removing it
leaves a complete, correct document -- shorter and drier, but not missing anything a
reader needs.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .findings import Bibliography, Finding
from .ledger import Ledger, OutstandingItem, deduplicate_outstanding
from .style import WritingStyle

#: How an outstanding item is introduced in the document.
_SEVERITY_LABEL = {
    "failed": "Not done",
    "blocked": "Not done (blocked)",
    "unverified": "Needs checking",
    "limited": "Limitation",
    # Deliberately not "Not done": the reader's next move is different. A failed
    # task may work on a retry; this one never will.
    "unsupported": "Not possible here",
}


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " …"


#: Longest a document's heading gets before it stops reading as a title.
_TITLE_LIMIT = 90
#: A first clause shorter than this is a preamble ("In 2026, ..."), not a title.
_TITLE_MIN_CLAUSE = 25


def _title_from(goal: str) -> str:
    """A heading for a document, made from the request that asked for it.

    The whole goal used to become the heading, clipped at 160 characters. On a
    real request that produced "Research the latest breakthroughs in Artificial
    Intelligence, analyze 15 credible sources, compare competing technologies,
    identify research gaps, and generate ..." as the title of the PDF -- a
    paragraph where a title belongs, broken off mid-sentence.

    A long request is cut at its first clause instead, which is where the
    subject usually sits, and no ellipsis is added: a heading that stops is
    read as a heading, while one that trails off is read as damaged.
    """
    goal = (goal or "").strip()
    if not goal:
        return "Report"
    if len(goal) <= _TITLE_LIMIT:
        return goal.rstrip(" .")
    for separator in (";", ",", " - ", ":"):
        head = goal.split(separator, 1)[0].strip()
        if _TITLE_MIN_CLAUSE <= len(head) <= _TITLE_LIMIT:
            return head.rstrip(" .")
    return _clip(goal, _TITLE_LIMIT)


def _quote_marker(quote: Dict[str, Any], finding: Finding,
                  bibliography: Bibliography) -> str:
    """How a quotation is attributed, in whatever form the producing agent uses.

    A research quote carries a source number, which maps into the document's own
    numbering. A document excerpt carries a page and a section instead, and labelling
    it "[1]" would send the reader to the reference list for a page of a local file.
    """
    number = quote.get("source") or quote.get("source_number")
    if isinstance(number, int) and finding.citations_index_sources:
        mapped = bibliography.document_number(finding.task_id, number)
        if mapped:
            return f" [{mapped}]"

    where = " ".join(part for part in (str(quote.get("section") or "").strip(),
                                       str(quote.get("location") or "").strip())
                     if part)
    if where:
        source = finding.sources[0].title if finding.sources else ""
        return f" — {source}, {where}" if source else f" — {where}"
    return ""


def _status_sentence(ledger: Ledger) -> str:
    return ledger.headline()


# ------------------------------------------------------------------ model material

def build_evidence_block(findings: Sequence[Finding], bibliography: Bibliography,
                         budget: int) -> str:
    """The material the model is allowed to write from.

    Only verified content goes in: each agent's own answer, and the quotations it
    checked against its sources. Raw page text and unverified intermediate output are
    deliberately left out -- offered them, the model writes from whichever is most
    quotable rather than from what was actually established.

    Citation markers are rewritten to document numbering *before* the model sees them,
    so the markers it copies are already the ones the reference list uses.
    """
    if budget <= 0:
        return ""
    blocks: List[str] = []
    for finding in findings:
        if not finding.succeeded:
            continue
        lines = [f"--- {finding.label}: {finding.heading}"]
        answer = bibliography.renumber(finding.answer, finding.task_id).strip()
        if answer:
            lines.append(f"Reported: {_clip(answer, 1400)}")
        for quote in finding.quotes[:4]:
            quoted = str(quote.get("text") or "").strip()
            if not quoted:
                continue
            marker = _quote_marker(quote, finding, bibliography)
            lines.append(f'Verified quote{marker}: "{_clip(quoted, 320)}"')
        if finding.confidence:
            lines.append(f"Confidence reported by the agent: {finding.confidence}")
        blocks.append("\n".join(lines))

    evidence = "\n\n".join(blocks)
    return evidence[:budget] if len(evidence) > budget else evidence


def build_outstanding_block(ledger: Ledger) -> str:
    """Told to the model so it does not write around the gaps as if they were filled."""
    items = deduplicate_outstanding(ledger.outstanding, limit=8)
    if not items:
        return ""
    lines = ["WHAT IS STILL OUTSTANDING (state it plainly; never claim it is done)"]
    for item in items:
        lines.append(f"- [{item.severity}] {item.summary}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ document parts

def _finding_section(finding: Finding, bibliography: Bibliography,
                     prose: Optional[str] = None) -> List[str]:
    lines = [f"### {finding.label}: {_clip(finding.heading, 150) or finding.task_id}",
             ""]

    if not finding.succeeded:
        reason = finding.error or {
            "blocked": "never ran, because a task it depends on did not succeed",
        }.get(finding.status, "no result was recorded")
        lines += [f"**Status: {finding.status}.** {reason}", ""]
        return lines

    body = prose or bibliography.renumber(finding.answer, finding.task_id)
    lines += [body.strip() or "_The agent returned no answer text._", ""]

    if finding.quotes:
        lines.append("Supporting evidence:")
        lines.append("")
        for quote in finding.quotes[:5]:
            quoted = str(quote.get("text") or "").strip()
            if not quoted:
                continue
            marker = _quote_marker(quote, finding, bibliography)
            lines.append(f"> {_clip(quoted, 400)}{marker}")
            lines.append("")

    details: List[str] = []
    if finding.confidence:
        details.append(f"confidence: {finding.confidence}")
    if finding.grounded is not None:
        details.append(f"the agent's own grounding check: "
                       f"{'passed' if finding.grounded else 'did not pass'}")
    if finding.artifacts:
        # The vision agent lists the files it read; the others list what they wrote.
        # One label for both would misdescribe one of them.
        label = ("documents read"
                 if finding.kind in ("document_answer", "document_qa", "vision")
                 else "files produced")
        names = [Path(path).name or path for path in finding.artifacts[:4]]
        details.append(f"{label}: {', '.join(names)}")
    if details:
        lines += [f"*{finding.agent_id} · " + " · ".join(details) + "*", ""]

    return lines


def _ledger_table(ledger: Ledger) -> List[str]:
    lines = ["| Task | Agent | Work | Status |", "|---|---|---|---|"]
    rows = (ledger.completed + ledger.failed + ledger.blocked + ledger.unknown)
    for finding in rows:
        status = {"success": "done", "failure": "failed", "blocked": "blocked"}.get(
            finding.status, finding.status or "unknown")
        if finding.status == "success" and finding.grounded is False:
            status = "done, unverified"
        work = _clip(finding.heading, 70).replace("|", "\\|")
        lines.append(f"| {finding.task_id} | {finding.agent_id} | {work} | {status} |")

    # A task nothing here could do belongs in the table of what was done, or the
    # table says the run was complete when it was not. It has no agent and no
    # result, so those columns say so rather than being left blank.
    for gap in ledger.unsupported:
        reason = _clip(gap.get("reason", ""), 60).replace("|", "\\|")
        work = (f"cannot do {reason}" if not gap.get("caused_by")
                else f"waits on {gap['caused_by']}")
        lines.append(f"| {gap.get('task_id', '?')} | none | {work} "
                     f"| not possible here |")
    return lines + [""]


def _outstanding_list(ledger: Ledger) -> List[str]:
    items = deduplicate_outstanding(ledger.outstanding)
    if not items:
        return ["Nothing outstanding: every task completed and every finding passed "
                "its own agent's checks.", ""]
    lines: List[str] = []
    for item in items:
        label = _SEVERITY_LABEL.get(item.severity, item.severity)
        lines.append(f"- **{label} — {item.task_id}:** {item.summary}")
        if item.detail:
            lines.append(f"  - {item.detail}")
        if item.suggestion:
            lines.append(f"  - Next step: {item.suggestion}")
    return lines + [""]


# ------------------------------------------------------------------- the documents

def compose_brief(*, goal: str, ledger: Ledger, bibliography: Bibliography,
                  findings: Sequence[Finding]) -> str:
    """A status brief: what is done, what is not, what to do next. No prose at all."""
    lines = [f"# Status: {_clip(goal, 120) or 'run report'}", "",
             f"**{_status_sentence(ledger)}**", ""]

    if ledger.completed:
        lines += ["## Done", ""]
        for finding in ledger.completed:
            answer = _clip(bibliography.renumber(finding.answer, finding.task_id), 220)
            lines.append(f"- **{finding.task_id}** ({finding.label}): "
                         f"{_clip(finding.heading, 90)}")
            if answer:
                lines.append(f"  - {answer}")
        lines.append("")

    lines += ["## Outstanding", ""] + _outstanding_list(ledger)

    if len(bibliography):
        lines += ["## Sources", ""] + [f"- {line}" for line in
                                       bibliography.reference_lines()] + [""]
    return "\n".join(lines).rstrip() + "\n"


def compose_summary(*, goal: str, overview: str, key_points: Sequence[str],
                    ledger: Ledger, bibliography: Bibliography,
                    findings: Sequence[Finding]) -> str:
    """One page: the overview, the key points, the status, what is left."""
    lines = [f"# {_clip(goal, 140) or 'Summary'}", "",
             f"*{_status_sentence(ledger)}*", ""]

    if overview.strip():
        lines += [overview.strip(), ""]
    else:
        # No model prose. Report each agent's own answer instead of writing one.
        for finding in ledger.completed:
            answer = bibliography.renumber(finding.answer, finding.task_id).strip()
            if answer:
                lines += [f"**{finding.label}.** {_clip(answer, 700)}", ""]

    points = [point for point in key_points if str(point).strip()]
    if points:
        lines += ["## Key points", ""]
        lines += [f"- {str(point).strip()}" for point in points[:6]] + [""]

    lines += ["## Outstanding", ""] + _outstanding_list(ledger)

    if len(bibliography):
        lines += ["## Sources", ""] + [f"- {line}" for line in
                                       bibliography.reference_lines()] + [""]
    return "\n".join(lines).rstrip() + "\n"


def compose_report(*, goal: str, overview: str, key_points: Sequence[str],
                   ledger: Ledger, bibliography: Bibliography,
                   findings: Sequence[Finding],
                   section_prose: Optional[Dict[str, str]] = None,
                   document_id: str = "", style: Optional[WritingStyle] = None,
                   metrics: Optional[Dict[str, Any]] = None) -> str:
    """The full report."""
    section_prose = section_prose or {}
    now = datetime.now(timezone.utc)

    lines = [f"# {_title_from(goal)}", ""]
    byline = [now.strftime("%Y-%m-%d %H:%M UTC")]
    if document_id:
        byline.append(f"document `{document_id}`")
    if style is not None:
        byline.append(f"{style.mode}/{style.format}")
    lines += [f"*{' · '.join(byline)}*", "",
              f"**{_status_sentence(ledger)}**", ""]

    lines += ["## Overview", ""]
    if overview.strip():
        lines += [overview.strip(), ""]
    else:
        lines += ["This overview is assembled from the agents' own reported answers; "
                  "no language model was used to write it.", ""]
        for finding in ledger.completed:
            answer = bibliography.renumber(finding.answer, finding.task_id).strip()
            if answer:
                lines += [f"**{finding.label}.** {_clip(answer, 600)}", ""]

    points = [point for point in key_points if str(point).strip()]
    if points:
        lines += ["### Key points", ""]
        lines += [f"- {str(point).strip()}" for point in points[:6]] + [""]

    lines += ["## What was done", ""] + _ledger_table(ledger)

    if ledger.completed or ledger.failed or ledger.blocked or ledger.unknown:
        lines += ["## Findings", ""]
        for finding in findings:
            lines += _finding_section(finding, bibliography,
                                      section_prose.get(finding.task_id))

    lines += ["## What is outstanding", ""] + _outstanding_list(ledger)

    if len(bibliography):
        lines += ["## References", ""]
        lines += bibliography.reference_lines() + [""]
        lines += ["*Each [n] above resolves to the entry of that number. Sources were "
                  "gathered and checked by the producing agents; this document did not "
                  "re-fetch them.*", ""]

    if metrics:
        lines += ["## How this document was produced", "",
                  f"- Tasks read: {metrics.get('tasks_read', ledger.total)}",
                  f"- Model calls: {metrics.get('model_calls', 0)}"
                  f" of {metrics.get('model_calls_allowed', 0)} allowed",
                  f"- Narrative grounding check: "
                  f"{metrics.get('grounding', 'not run')}",
                  f"- Elapsed: {metrics.get('elapsed_seconds', 0)}s", ""]

    return "\n".join(lines).rstrip() + "\n"


def compose(*, style: WritingStyle, goal: str, overview: str,
            key_points: Sequence[str], ledger: Ledger, bibliography: Bibliography,
            findings: Sequence[Finding],
            section_prose: Optional[Dict[str, str]] = None,
            document_id: str = "",
            metrics: Optional[Dict[str, Any]] = None) -> str:
    if style.format == "brief":
        return compose_brief(goal=goal, ledger=ledger, bibliography=bibliography,
                             findings=findings)
    if style.format == "summary":
        return compose_summary(goal=goal, overview=overview, key_points=key_points,
                               ledger=ledger, bibliography=bibliography,
                               findings=findings)
    return compose_report(goal=goal, overview=overview, key_points=key_points,
                          ledger=ledger, bibliography=bibliography, findings=findings,
                          section_prose=section_prose, document_id=document_id,
                          style=style, metrics=metrics)
