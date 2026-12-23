"""The status ledger: what was done, what was not, and what is still outstanding.

This is the part of the document that must never be written by a model. Whether a
task succeeded is a fact about the run, recorded by the scheduler; a model asked to
summarise five tasks will cheerfully report six, or call a failure a partial success.
So the ledger is assembled from the task records directly and the model never gets a
say in it.

"Outstanding" deserves its own definition, because a run can finish with every task
succeeded and still leave real work undone. Four things put an item on that list:

1. a task that **failed** -- its work was not done;
2. a task that was **blocked** -- it never ran, because something it needed failed;
3. a **limitation** an agent reported about its own answer, such as finding only one
   source or being unable to read a page;
4. a **verification failure** -- a figure with no evidence behind it, a citation that
   resolved to nothing, a claim the engines contradicted.

The fourth matters most and is the easiest to lose. An agent that answers but cannot
substantiate its answer has produced something that still needs checking, and a report
that lists it under "done" is misleading in exactly the way this project is built to
avoid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .findings import Finding

#: Why an item is outstanding. Ordered by how much it should worry a reader.
SEVERITIES = ("failed", "blocked", "unverified", "limited")

_SEVERITY_RANK = {name: index for index, name in enumerate(SEVERITIES)}


@dataclass
class OutstandingItem:
    severity: str
    task_id: str
    summary: str
    detail: str = ""
    suggestion: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"severity": self.severity, "task_id": self.task_id,
                "summary": self.summary, "detail": self.detail,
                "suggestion": self.suggestion}


@dataclass
class Ledger:
    completed: List[Finding] = field(default_factory=list)
    failed: List[Finding] = field(default_factory=list)
    blocked: List[Finding] = field(default_factory=list)
    unknown: List[Finding] = field(default_factory=list)
    outstanding: List[OutstandingItem] = field(default_factory=list)
    #: Tasks no agent here could do. Kept apart from failed: a reader deciding
    #: what to do next needs to know the difference between "try again" and
    #: "this needs a tool we do not have".
    unsupported: List[Dict[str, str]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return (len(self.completed) + len(self.failed) + len(self.blocked)
                + len(self.unknown) + len(self.unsupported))

    @property
    def verified_count(self) -> int:
        """Completed tasks whose own checks passed.

        ``grounded is None`` means the producing agent publishes no grounding
        verdict, which is not the same as failing one; those count as verified
        because there is nothing to have failed.
        """
        return sum(1 for finding in self.completed if finding.grounded is not False)

    @property
    def status(self) -> str:
        if self.unsupported and not self.completed and not self.failed:
            return "unsupported"
        if self.failed or self.blocked or self.unsupported:
            return "partial" if self.completed else "failed"
        if any(item.severity == "unverified" for item in self.outstanding):
            return "completed_with_unverified_claims"
        return "completed"

    def headline(self) -> str:
        """One sentence a reader can act on without reading further."""
        parts = [f"{len(self.completed)} of {self.total} tasks completed"]
        if self.failed:
            parts.append(f"{len(self.failed)} failed")
        if self.blocked:
            parts.append(f"{len(self.blocked)} blocked")
        if self.unsupported:
            parts.append(f"{len(self.unsupported)} outside this system's "
                         f"capabilities")
        unverified = sum(1 for item in self.outstanding
                         if item.severity == "unverified")
        if unverified:
            parts.append(f"{unverified} finding(s) could not be substantiated")
        remaining = len(self.outstanding)
        if remaining:
            parts.append(f"{remaining} item(s) outstanding")
        return "; ".join(parts) + "."

    def as_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "headline": self.headline(),
            "total_tasks": self.total,
            "completed": [f.task_id for f in self.completed],
            "failed": [f.task_id for f in self.failed],
            "blocked": [f.task_id for f in self.blocked],
            "unknown": [f.task_id for f in self.unknown],
            "unsupported": list(self.unsupported),
            "verified_findings": self.verified_count,
            "outstanding": [item.as_dict() for item in self.outstanding],
        }


def _verification_problems(finding: Finding) -> List[str]:
    """Named checks that the producing agent itself reported as failing.

    Where each agent puts its verdict differs: the research agent nests a verification
    summary, while the analysis and reasoning agents publish ``figures_unsupported``
    at the top of the contract. Both are read, because a check that exists and is not
    looked at is worse than no check -- it makes the report claim a scrutiny it never
    applied.
    """
    problems: List[str] = []
    verification = dict(finding.verification or {})
    for key in ("figures_unsupported", "citations_invalid", "unverified_quotes"):
        if key not in verification and finding.contract.get(key):
            verification[key] = finding.contract[key]

    unsupported = verification.get("figures_unsupported") or []
    if unsupported:
        problems.append(f"figures with no evidence behind them: "
                        f"{', '.join(map(str, unsupported[:6]))}")

    invalid = verification.get("citations_invalid") or []
    if invalid:
        problems.append(f"citations that resolve to no source: "
                        f"{', '.join(map(str, invalid[:6]))}")

    unverified_quotes = verification.get("unverified_quotes") or []
    if unverified_quotes:
        problems.append(f"{len(unverified_quotes)} quotation(s) not found in any "
                        "source")

    # The reasoning agent's claim guard publishes contradictions rather than figures.
    contradictions = finding.contract.get("claim_contradictions") or []
    if contradictions:
        problems.append(f"{len(contradictions)} statement(s) contradicted by the "
                        "agent's own computation")

    # The reasoning agent's verification is a verdict rather than a list of faults.
    if verification.get("verified") is False:
        failed_checks = [str(check.get("name") or "a check")
                         for check in verification.get("checks") or []
                         if isinstance(check, dict) and check.get("passed") is False]
        problems.append("the agent's own verification did not pass"
                        + (f" ({', '.join(failed_checks[:4])})" if failed_checks
                           else ""))

    if not problems and finding.grounded is False:
        problems.append("the agent's own grounding check did not pass")
    return problems


def _suggestion_for(finding: Finding, severity: str) -> str:
    """What a reader could actually do about it, where there is something obvious."""
    if severity == "failed":
        # Matched on the error text, not the contract kind: a task that failed often
        # published no contract at all, so keying off the kind skips the advice in
        # exactly the case that needs it.
        error = (finding.error or "").lower()
        if "dataset" in error or "file path" in error:
            return "supply the file path in the task's input_schema"
        if "ollama" in error or "connect" in error:
            return "start the local Ollama daemon and re-run this task"
        if "no capable agent" in error:
            return ("name an agent in the task's agent_type, or use capability "
                    "names an agent publishes")
        return "re-run this task once the cause above is addressed"
    if severity == "blocked":
        return "re-run after the task it depends on succeeds"
    if severity == "unverified":
        return "check the stated figures against the cited sources before relying on them"
    return ""


def build_ledger(findings: Sequence[Finding],
                 capability_gaps: Optional[Sequence[Dict[str, Any]]] = None
                 ) -> Ledger:
    """Sort every task into done / failed / blocked, and collect what is left.

    ``capability_gaps`` are tasks no agent could do. They never reach this agent
    as upstream results -- they produced nothing to pass on -- so without them
    the ledger counts only the tasks that ran and reports "all tasks completed"
    for a run that silently dropped half of what was asked.
    """
    ledger = Ledger()

    for finding in findings:
        if finding.status == "success":
            ledger.completed.append(finding)
        elif finding.status in ("failure", "failed", "error"):
            ledger.failed.append(finding)
        elif finding.status in ("blocked", "skipped"):
            ledger.blocked.append(finding)
        else:
            ledger.unknown.append(finding)

    for gap in capability_gaps or []:
        if not isinstance(gap, dict) or not gap.get("task_id"):
            continue
        ledger.unsupported.append({
            "task_id": str(gap.get("task_id")),
            "reason": str(gap.get("reason") or "no agent can do it"),
            "caused_by": str(gap.get("caused_by") or ""),
        })
        caused_by = gap.get("caused_by")
        detail = (f"It waits on {caused_by}, which this system cannot do."
                  if caused_by
                  else f"This system cannot do {gap.get('reason')}.")
        ledger.outstanding.append(OutstandingItem(
            severity="unsupported",
            task_id=str(gap.get("task_id")),
            summary=(f"waits on {caused_by}, which is outside this system's "
                     f"capabilities" if caused_by
                     else f"this system cannot do {gap.get('reason')}"),
            detail=detail,
            suggestion="This needs a capability the system does not have; "
                       "it will not succeed on a retry."))

    for finding in ledger.failed:
        ledger.outstanding.append(OutstandingItem(
            severity="failed", task_id=finding.task_id,
            summary=f"{finding.label}: {finding.heading}".strip(": "),
            detail=finding.error or "the task reported no reason",
            suggestion=_suggestion_for(finding, "failed")))

    for finding in ledger.blocked:
        ledger.outstanding.append(OutstandingItem(
            severity="blocked", task_id=finding.task_id,
            summary=f"{finding.label}: {finding.heading}".strip(": "),
            detail="never ran, because a task it depends on did not succeed",
            suggestion=_suggestion_for(finding, "blocked")))

    for finding in ledger.completed:
        problems = _verification_problems(finding)
        if problems:
            ledger.outstanding.append(OutstandingItem(
                severity="unverified", task_id=finding.task_id,
                summary=f"{finding.label}: answer could not be fully substantiated",
                detail="; ".join(problems),
                suggestion=_suggestion_for(finding, "unverified")))

        for limitation in finding.limitations:
            ledger.outstanding.append(OutstandingItem(
                severity="limited", task_id=finding.task_id,
                summary=f"{finding.label}: {limitation}",
                detail="", suggestion=""))

    ledger.outstanding.sort(key=lambda item: (_SEVERITY_RANK.get(item.severity, 99),
                                              item.task_id))
    return ledger


def deduplicate_outstanding(items: Sequence[OutstandingItem],
                            limit: Optional[int] = None) -> List[OutstandingItem]:
    """Collapse repeats, keeping the first of each.

    Four agents reporting "the local model was unavailable" is one problem with the
    run, not four problems with the work, and listing it four times buries the three
    items that are specific.
    """
    seen: set = set()
    kept: List[OutstandingItem] = []
    for item in items:
        # An unsupported item is a distinct thing the user asked for and did not
        # get. Two of them sharing a reason -- "book a flight", "book a hotel" --
        # are two unanswered requests, not one repeated complaint, so these key
        # on the task rather than the wording.
        key = ((item.severity, item.task_id) if item.severity == "unsupported"
               else (item.severity, item.summary.strip().lower()))
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
        if limit is not None and len(kept) >= limit:
            break
    return kept
