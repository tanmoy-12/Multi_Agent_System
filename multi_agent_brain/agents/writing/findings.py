"""Reading the other agents' output contracts into one shape.

Every agent in this project publishes a versioned ``output_contract`` in its result
metadata. They are deliberately not identical -- a research contract carries sources
and citations, a reasoning contract carries computed values and a verification report,
an analysis contract carries per-table statistics -- because flattening them would
throw away exactly what makes each one checkable.

So this module does not flatten them. It reads each one on its own terms and produces
a :class:`Finding`: a common surface for the document to lay out, with the original
contract kept alongside so nothing is lost.

The hardest part here is citation numbering. Two research tasks each publish their own
``[1]``, meaning two different pages. Pasting both into one document makes every
citation in it wrong. :class:`Bibliography` therefore renumbers every source into one
document-wide sequence and rewrites the markers in the text to match -- which is the
difference between a report whose citations resolve and one that merely has brackets
in it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: Contract kinds this agent knows how to read, and the label each gets in the
#: document. An unknown kind is still reported -- it simply gets generic treatment.
#: The kind strings are the ones the agents actually publish, read from their
#: contracts rather than guessed at: the vision agent says ``document_answer`` and the
#: coding agent says ``python_program``. Guessing wrongly is not a crash -- the generic
#: path still reports the task -- but it loses the structure, which is the whole point
#: of reading a contract instead of a string.
KNOWN_KINDS = {
    "research": "Research",
    "reasoning": "Reasoning",
    "data_analysis": "Data analysis",
    "document_answer": "Document reading",
    "document_qa": "Document reading",
    "vision": "Document reading",
    "python_program": "Code",
    "coding": "Code",
}

#: A citation marker in a body of text: [3], [3, 4], [3; 4].
_CITATION_RE = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")


@dataclass
class SourceRef:
    """One citable source, as it will appear in the document's reference list."""
    title: str
    url: str = ""
    provider: str = ""
    doi: Optional[str] = None
    published: str = ""
    evidence_origin: str = ""
    credibility: Optional[str] = None

    def key(self) -> str:
        """Identity for merging the same source cited by two different tasks."""
        if self.doi:
            return f"doi:{self.doi.lower()}"
        if self.url:
            return f"url:{self.url.rstrip('/').lower()}"
        return f"title:{self.title.strip().lower()}"

    def reference(self, number: int) -> str:
        bits = [f"[{number}] {self.title.strip() or 'Untitled'}"]
        if self.provider:
            bits.append(self.provider)
        if self.published:
            bits.append(str(self.published))
        if self.doi:
            bits.append(f"doi:{self.doi}")
        if self.url:
            bits.append(self.url)
        return ". ".join(bits)


@dataclass
class Finding:
    """What one task produced, in a shape the document can lay out."""
    task_id: str
    agent_id: str
    kind: str
    status: str                      # success | failure | blocked | missing
    heading: str
    question: str = ""
    answer: str = ""
    #: Source numbers *local to the producing task*, before renumbering.
    local_citations: List[int] = field(default_factory=list)
    sources: List[SourceRef] = field(default_factory=list)
    #: Whether a ``[n]`` in this finding's text indexes its ``sources`` list.
    #:
    #: True for research, where [2] means the second source. False for the vision
    #: agent, whose [n] indexes *excerpts* of one document: mapping those onto the
    #: document list would make [2] point at the second file, which is a different
    #: claim about where the answer came from. Markers that index nothing are
    #: removed, and the excerpts are printed with their page and section instead.
    citations_index_sources: bool = True
    quotes: List[Dict[str, Any]] = field(default_factory=list)
    confidence: str = ""
    grounded: Optional[bool] = None
    verification: Dict[str, Any] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    artifacts: List[str] = field(default_factory=list)
    #: Figures and values the producing agent actually computed or verified. The
    #: narrative is checked against these, so a figure the document states that
    #: appears in none of them was invented between the agent and the page.
    supported_values: List[str] = field(default_factory=list)
    error: str = ""
    contract: Dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return KNOWN_KINDS.get(self.kind, self.kind.replace("_", " ").title()
                               or "Task")

    @property
    def succeeded(self) -> bool:
        return self.status == "success"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id, "agent_id": self.agent_id, "kind": self.kind,
            "status": self.status, "heading": self.heading, "question": self.question,
            "answer": self.answer, "citations": self.local_citations,
            "confidence": self.confidence, "grounded": self.grounded,
            "limitations": self.limitations, "warnings": self.warnings,
            "artifacts": self.artifacts, "error": self.error,
        }


# --------------------------------------------------------------------- extraction

def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _as_text_list(value: Any) -> List[str]:
    return [str(item).strip() for item in _as_list(value)
            if item is not None and str(item).strip()]


def _numbers_in(text: str) -> List[str]:
    """Figures in a body of text, citation markers excluded."""
    stripped = _CITATION_RE.sub(" ", text or "")
    found = []
    for match in re.finditer(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", stripped):
        token = match.group(0).replace(",", "").rstrip("%").lstrip("+")
        if token not in ("", "-", "."):
            found.append(token)
    return found


def _sources_from_research(contract: Dict[str, Any]) -> List[SourceRef]:
    refs: List[SourceRef] = []
    for entry in _as_list(contract.get("sources")):
        if not isinstance(entry, dict):
            continue
        credibility = entry.get("credibility")
        label = (credibility.get("label") if isinstance(credibility, dict)
                 else str(credibility) if credibility else None)
        refs.append(SourceRef(
            title=str(entry.get("title") or "Untitled"),
            url=str(entry.get("url") or ""),
            provider=str(entry.get("provider") or ""),
            doi=entry.get("doi"),
            published=str(entry.get("published") or ""),
            evidence_origin=str(entry.get("evidence_origin") or ""),
            credibility=label,
        ))
    return refs


def _research_finding(task_id: str, contract: Dict[str, Any], **common) -> Finding:
    answers = [a for a in _as_list(contract.get("answers")) if isinstance(a, dict)]
    quotes: List[Dict[str, Any]] = []
    for answer in answers:
        quotes.extend(q for q in _as_list(answer.get("verified_quotes"))
                      if isinstance(q, dict))

    # Every figure that survived the research agent's own citation checking. Its
    # verified quotes are the only text it was willing to stand behind, so they are
    # what the document's narrative may draw figures from.
    supported = []
    for quote in quotes:
        supported.extend(_numbers_in(str(quote.get("text") or "")))

    return Finding(
        task_id=task_id,
        kind="research",
        heading=str(contract.get("question") or "").strip() or f"Research ({task_id})",
        question=str(contract.get("question") or ""),
        answer=str(contract.get("summary") or contract.get("answer") or ""),
        local_citations=[int(c) for c in _as_list(contract.get("citations"))
                         if isinstance(c, int) or str(c).isdigit()],
        sources=_sources_from_research(contract),
        quotes=quotes,
        supported_values=supported,
        **common)


def _reasoning_finding(task_id: str, contract: Dict[str, Any], **common) -> Finding:
    # The computed outputs are the figures this agent proved, as opposed to wrote.
    supported: List[str] = []
    computed = contract.get("computed")
    if isinstance(computed, dict):
        for value in computed.values():
            supported.extend(_numbers_in(str(value)))
    return Finding(
        task_id=task_id,
        kind="reasoning",
        heading=str(contract.get("question") or "").strip() or f"Reasoning ({task_id})",
        question=str(contract.get("question") or ""),
        answer=str(contract.get("answer") or ""),
        supported_values=supported,
        **common)


def _analysis_finding(task_id: str, contract: Dict[str, Any], **common) -> Finding:
    """The analysis agent's contract.

    ``answer`` is the direct answer to the question asked, which is sometimes "that
    column does not exist"; ``narrative`` is a dict of the model's written summary and
    its per-column findings. Both matter, and printing ``narrative``'s repr -- which is
    what treating it as a string does -- puts a Python dict in the report.
    """
    pieces: List[str] = []
    direct = str(contract.get("answer") or "").strip()
    if not direct:
        direct = str((contract.get("direct_answer") or {}).get("text") or "").strip()
    if direct:
        pieces.append(direct)

    narrative = contract.get("narrative")
    extra_findings: List[str] = []
    if isinstance(narrative, dict):
        # The agent's ``answer`` is already a composed text that usually carries the
        # summary inside it. Appending it again prints the same paragraph twice,
        # which reads as though two agents independently said it.
        summary = str(narrative.get("summary") or "").strip()
        if summary and summary not in direct:
            pieces.append(summary)
        extra_findings = _as_text_list(narrative.get("findings"))
    elif isinstance(narrative, str) and narrative.strip() not in direct:
        pieces.append(narrative.strip())

    if extra_findings:
        pieces.append("\n".join(f"- {line}" for line in extra_findings[:8]))

    # figures_verified is what the agent recomputed from the dataframe, so it is the
    # authoritative list; the statistics blocks are added for the figures that only
    # appear there.
    supported = _as_text_list(contract.get("figures_verified"))
    for section in ("per_table_statistics", "combined_statistics", "direct_answer"):
        value = contract.get(section)
        if value:
            supported.extend(_numbers_in(str(value)))
    supported.extend(_numbers_in(" ".join(extra_findings)))

    return Finding(
        task_id=task_id,
        kind="data_analysis",
        heading=str(contract.get("question") or "").strip()
                or f"Data analysis ({task_id})",
        question=str(contract.get("question") or ""),
        answer="\n\n".join(pieces),
        supported_values=supported,
        **common)


def _vision_finding(task_id: str, contract: Dict[str, Any], **common) -> Finding:
    """The vision agent's ``document_answer`` contract.

    Its ``evidence`` entries are the excerpts actually retrieved, each with the text,
    the page and the section. ``citations`` names the excerpt numbers the answer rests
    on, so only those are printed: showing every retrieved excerpt would imply the
    answer used material it did not.
    """
    evidence = [e for e in _as_list(contract.get("evidence")) if isinstance(e, dict)]
    cited_numbers = {c.get("excerpt") for c in _as_list(contract.get("citations"))
                     if isinstance(c, dict)}
    cited = [e for e in evidence if e.get("excerpt") in cited_numbers] or evidence

    quotes = [{"text": str(entry.get("text") or ""),
               "location": str(entry.get("location") or ""),
               "section": str(entry.get("section") or "")}
              for entry in cited if str(entry.get("text") or "").strip()]

    # A figure is supported if it is in an excerpt the agent retrieved from the file.
    supported: List[str] = []
    for quote in quotes:
        supported.extend(_numbers_in(quote["text"]))

    documents: List[str] = []
    for entry in _as_list(contract.get("documents")):
        if isinstance(entry, dict) and entry.get("filename"):
            documents.append(str(entry["filename"]))
    if not documents:
        documents = [Path(path).name or path
                     for path in _as_text_list(contract.get("document_paths"))]

    return Finding(
        task_id=task_id,
        kind="document_answer",
        heading=str(contract.get("question") or "").strip()
                or f"Document reading ({task_id})",
        question=str(contract.get("question") or ""),
        answer=str(contract.get("answer") or ""),
        quotes=quotes,
        sources=[SourceRef(title=name, url="", provider="local document")
                 for name in documents],
        # [1] here means "excerpt 1 of this document", not "source 1".
        citations_index_sources=False,
        supported_values=supported,
        **common)


def _coding_finding(task_id: str, contract: Dict[str, Any], **common) -> Finding:
    """The coding agent's ``python_program`` contract.

    There is no written answer to quote: the result is a program, what it printed, and
    whether its tests passed. Those three are stated plainly, because "the code ran"
    and "the code ran and its tests passed" are different claims and only the contract
    knows which one is true.
    """
    stdout = str(contract.get("stdout") or "").strip()
    tests = contract.get("tests") if isinstance(contract.get("tests"), dict) else {}
    exit_code = contract.get("exit_code")

    verification = (contract.get("verification")
                    if isinstance(contract.get("verification"), dict) else {})
    kind = str(verification.get("kind") or "")

    lines: List[str] = []
    program = str(contract.get("program_file") or contract.get("entry_module") or "")
    if program:
        # "was written and run" is a claim, and in deliver mode it is often
        # false: the program is delivered whether or not the sandbox could run
        # it, and a report that says it ran when it did not is the one thing
        # this agent must never do.
        if kind == "environment":
            lines.append(f"`{program}` was written. It could not be run here: "
                         f"{verification.get('summary')}.")
            if verification.get("remedy"):
                lines.append(str(verification["remedy"]))
        elif kind == "code":
            lines.append(f"`{program}` was written but does not run yet: "
                         f"{verification.get('summary')}.")
        elif kind == "timeout":
            lines.append(f"`{program}` was written. It did not finish inside "
                         f"the sandbox timeout.")
        else:
            lines.append(f"`{program}` was written and run.")
    if stdout:
        lines.append(f"It printed: `{stdout}`")
    elif exit_code == 0:
        lines.append("It ran to completion and printed nothing.")
    if exit_code not in (None, 0) and not kind:
        lines.append(f"It exited with status {exit_code}.")

    if tests.get("generated"):
        lines.append("Generated tests passed." if tests.get("passed")
                     else "Generated tests did not pass.")
    api = _as_text_list(contract.get("public_api"))
    if api:
        lines.append("Public API: " + ", ".join(f"`{item}`" for item in api[:6]))

    supported = _numbers_in(stdout)

    finding = Finding(
        task_id=task_id,
        kind="python_program",
        heading=program or str(contract.get("task") or "").strip()
                or f"Code ({task_id})",
        question=str(contract.get("task") or contract.get("question") or ""),
        answer="\n".join(lines),
        supported_values=supported,
        **common)

    # Untested code that ran is not the same as code that was checked, and a report
    # that does not say so overstates what was delivered.
    if tests.get("generated") and not tests.get("passed"):
        finding.limitations = list(finding.limitations) + [
            "the generated tests for this program did not pass"]

    # Code that could not be run is code nobody has seen work. Saying so is the
    # difference between delivering honestly and overstating what was done.
    if kind in ("environment", "code", "timeout"):
        finding.limitations = list(finding.limitations) + [
            f"this program was not run successfully here: "
            f"{verification.get('summary')}"]
    elif not tests.get("generated"):
        finding.limitations = list(finding.limitations) + [
            "no tests were generated for this program, so it ran but was not checked"]
    return finding


def _report_finding(task_id: str, contract: Dict[str, Any], **common) -> Finding:
    """One writing task reading another's report.

    "Write each section, then compose them into the final document" is an ordinary
    plan shape, and it put a `report` contract upstream of this agent -- a kind
    nothing here could read, so the whole structured document arrived as a wall of
    raw markdown with its sources, its ledger and its figures thrown away. The
    citations were the real loss: renumbering them is the one thing this module
    exists to do, and it cannot renumber what it cannot see.

    The upstream document's own prose is carried through as the answer, and its
    bibliography is carried through as sources, so this agent can merge the two
    numbering schemes instead of concatenating them.
    """
    lines: List[str] = []
    headline = str(contract.get("headline") or "").strip()
    overview = str(contract.get("overview") or "").strip()
    document = str(contract.get("document_markdown") or "").strip()

    # The overview is this agent's own prose about the run; the full document is
    # the deliverable. Prefer the prose, fall back to the document.
    body = overview or document
    if headline and headline != body:
        lines.append(headline)
    if body:
        lines.append(body)

    points = _as_text_list(contract.get("key_points"))[:8]
    if points:
        # One block, so the bullets stay a list instead of becoming eight
        # one-line paragraphs when the parts are joined.
        lines.append("\n".join(f"- {point}" for point in points))

    for path in _as_text_list(contract.get("exported_paths")):
        lines.append(f"A copy was written to `{path}`.")
    document_path = str(contract.get("document_path") or "").strip()
    if document_path:
        lines.append(f"The document is at `{document_path}`.")

    finding = Finding(
        task_id=task_id,
        kind="report",
        heading=str(contract.get("goal") or "").strip() or f"Report ({task_id})",
        question=str(contract.get("goal") or ""),
        answer="\n\n".join(lines),
        # Its bibliography, so the two numbering schemes can be merged rather than
        # concatenated. Local citation markers travel inside the text itself.
        sources=_sources_from_research(contract),
        **common)

    # An upstream report that itself reported trouble does not get to look clean
    # here: its unfinished work is this document's limitation too.
    not_done = _as_text_list(contract.get("not_done"))
    if not_done:
        finding.limitations = list(finding.limitations) + [
            "the upstream report left " + ", ".join(not_done) + " not done"]
    run_status = str(contract.get("run_status") or "")
    if run_status and run_status not in ("completed", "success"):
        finding.limitations = list(finding.limitations) + [
            f"the upstream report finished as '{run_status}'"]
    return finding


_BUILDERS = {
    "research": _research_finding,
    "reasoning": _reasoning_finding,
    "data_analysis": _analysis_finding,
    "document_answer": _vision_finding,
    "document_qa": _vision_finding,
    "vision": _vision_finding,
    "python_program": _coding_finding,
    "coding": _coding_finding,
    # A writing task downstream of another writing task: "draft the sections, then
    # assemble them" is a plan shape the decomposer produces routinely.
    "report": _report_finding,
}


def finding_from_upstream(task_id: str, record: Dict[str, Any]) -> Finding:
    """Read one upstream task record into a :class:`Finding`.

    ``record`` is what ``InputResolver`` publishes under ``upstream[task_id]``: the
    task's status, its raw output, its artifacts and its ``output_contract``.

    A task with no contract is not discarded. Several agents in this project are
    still simple enough not to publish one, and a run that silently omitted them
    would misreport what happened -- the one thing this agent must never do.
    """
    contract = record.get("output_contract")
    contract = contract if isinstance(contract, dict) else {}
    status = str(record.get("status") or "missing")

    common = dict(
        agent_id=str(record.get("agent_id") or contract.get("producer") or "unknown"),
        status=status,
        confidence=str(contract.get("confidence") or ""),
        grounded=contract.get("grounded"),
        verification=(contract.get("verification")
                      if isinstance(contract.get("verification"), dict) else {}),
        limitations=_as_text_list(contract.get("limitations")),
        warnings=_as_text_list(contract.get("warnings")),
        artifacts=_as_text_list(record.get("artifacts")),
        error=str(record.get("error") or ""),
    )

    kind = str(contract.get("kind") or "").strip().lower()
    builder = _BUILDERS.get(kind)
    if builder is not None:
        finding = builder(task_id, contract, **common)
        # Kept whole alongside the normalised view, so nothing the producing agent
        # published is lost when this module has not been taught to read it.
        finding.contract = contract
        return finding

    # No contract, or a kind this agent has not been taught. Report the raw output
    # as the producing task's own words rather than inventing a shape for it.
    output = record.get("output")
    return Finding(
        task_id=task_id,
        kind=kind or "task",
        heading=f"{task_id}",
        answer="" if output is None else str(output),
        contract=contract,
        **common)


def findings_from_inputs(resolved_inputs: Dict[str, Any]) -> List[Finding]:
    """Every upstream task, in the order the resolver reported them."""
    upstream = resolved_inputs.get("upstream")
    if not isinstance(upstream, dict):
        return []
    findings: List[Finding] = []
    for task_id, record in upstream.items():
        if isinstance(record, dict):
            findings.append(finding_from_upstream(task_id, record))
    return findings


# -------------------------------------------------------------------- bibliography

class Bibliography:
    """One citation sequence for the whole document.

    Each producing task numbers its own sources from 1, so two research tasks both
    publish a ``[1]`` meaning different pages. Merging their text without renumbering
    produces a document where most citations point at the wrong source -- worse than
    no citations, because the brackets imply they were checked.

    So each task's local numbers are mapped to document-wide ones, identical sources
    cited by two tasks collapse onto a single entry, and the text is rewritten to
    match. A marker whose source cannot be found is removed rather than left to
    dangle: a bracket that resolves to nothing is a broken promise to the reader.
    """

    def __init__(self) -> None:
        self.entries: List[SourceRef] = []
        self._by_key: Dict[str, int] = {}
        #: (task_id, local number) -> document number
        self._map: Dict[Tuple[str, int], int] = {}

    def add_task(self, finding: Finding) -> None:
        for local_index, source in enumerate(finding.sources, start=1):
            key = source.key()
            number = self._by_key.get(key)
            if number is None:
                self.entries.append(source)
                number = len(self.entries)
                self._by_key[key] = number
            if finding.citations_index_sources:
                self._map[(finding.task_id, local_index)] = number
            # Otherwise the source is listed but its numbering is not borrowed: the
            # finding's own [n] means something else (see Finding.citations_index_sources),
            # and renumber() will strip those markers rather than point them here.

    def document_number(self, task_id: str, local: int) -> Optional[int]:
        return self._map.get((task_id, local))

    def renumber(self, text: str, task_id: str) -> str:
        """Rewrite ``[n]`` markers in one task's text to document numbering."""
        if not text:
            return text

        def replace(match: re.Match) -> str:
            locals_ = [int(part) for part in re.findall(r"\d+", match.group(1))]
            mapped = [self.document_number(task_id, local) for local in locals_]
            kept = [number for number in mapped if number is not None]
            if not kept:
                return ""        # nothing to point at; do not leave a dead bracket
            return "[" + ", ".join(str(number) for number in sorted(set(kept))) + "]"

        rewritten = _CITATION_RE.sub(replace, text)
        # Removing a marker can leave " ." or doubled spaces behind.
        rewritten = re.sub(r"\s+([.,;:])", r"\1", rewritten)
        return re.sub(r"[ \t]{2,}", " ", rewritten)

    def reference_lines(self) -> List[str]:
        return [source.reference(number)
                for number, source in enumerate(self.entries, start=1)]

    def __len__(self) -> int:
        return len(self.entries)


def build_bibliography(findings: Sequence[Finding]) -> Bibliography:
    bibliography = Bibliography()
    for finding in findings:
        bibliography.add_task(finding)
    return bibliography
