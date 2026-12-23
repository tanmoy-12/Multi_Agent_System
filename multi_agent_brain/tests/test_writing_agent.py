"""Tests for the writing agent.

The agent's whole value is that the document tells the truth about the run, so most
of these tests are about the ways a report can lie: claiming a clean run that failed,
stating a figure no agent computed, printing a citation that resolves to nothing, or
quietly omitting a task that never happened.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path

import pytest

from multi_agent_brain.agents.writing import (
    Bibliography, Finding, NarrativeGuard, SourceRef, WritingAgent, build_bibliography,
    build_ledger, compose, deduplicate_outstanding, finding_from_upstream,
    findings_from_inputs, normalize_format, normalize_mode, style_for,
)
from multi_agent_brain.agents.writing.writing_agent import _formats_in_text
from multi_agent_brain.agents.writing.composer import (
    build_evidence_block, build_outstanding_block, compose_brief, compose_report,
    compose_summary,
)
from multi_agent_brain.agents.writing.grounding import figures_in
from multi_agent_brain.agents.writing.ledger import OutstandingItem
from multi_agent_brain.llm.ollama_client import VisionBackendError
from multi_agent_brain.models.execution_plan import (
    ExecutionPlan, TaskExecutionDetail, TaskResult,
)
from multi_agent_brain.scheduler.dependency_manager import DependencyManager
from multi_agent_brain.scheduler.execution_context import ExecutionContext
from multi_agent_brain.scheduler.input_resolver import InputResolver
from multi_agent_brain.scheduler.output_manager import OutputManager
from multi_agent_brain.scheduler.scheduler import Scheduler
from multi_agent_brain.scheduler.task_state import TaskState
from multi_agent_brain.tools.base import BaseTool


# ------------------------------------------------------------------- fixtures

def research_record(task_id="R1", status="success"):
    return {
        "task_id": task_id,
        "status": status,
        "agent_id": "research_agent",
        "output": "UK CPI inflation was 3.6% in November 2026 [1].",
        "artifacts": [],
        "output_contract": {
            "version": "1.0",
            "kind": "research",
            "producer": "research_agent",
            "question": "What is the current UK inflation rate?",
            "summary": "UK CPI inflation stood at 3.6% in November 2026 [1].",
            "citations": [1],
            "grounded": True,
            "confidence": "high",
            "sources": [
                {"title": "Consumer price inflation, UK",
                 "url": "https://www.ons.gov.uk/cpi", "provider": "ons",
                 "published": "2026-12-16", "credibility": {"label": "high"}},
                {"title": "UK inflation holds at 3.6%",
                 "url": "https://example.news/uk-cpi", "provider": "tavily"},
            ],
            "answers": [{
                "question": "What is the current UK inflation rate?",
                "citations": [1],
                "verified_quotes": [
                    {"source": 1,
                     "text": "The Consumer Prices Index rose by 3.6% in the 12 months "
                             "to November 2026."}],
            }],
            "verification": {},
            "limitations": [],
        },
    }


def analysis_record(task_id="D1", status="success"):
    return {
        "task_id": task_id,
        "status": status,
        "agent_id": "data_analysis_agent",
        "output": "Mean order value 96.74.",
        "artifacts": ["outputs/analysis/abc/report.md"],
        "output_contract": {
            "version": "1.0",
            "kind": "data_analysis",
            "producer": "data_analysis_agent",
            "question": "What is the mean order value?",
            "narrative": "The mean order value across 31 orders is 96.74.",
            "per_table_statistics": {"orders": {"mean": 96.74, "count": 31}},
            "grounded": True,
            "confidence": "high",
        },
    }


def failing_record(task_id="C1"):
    return {
        "task_id": task_id,
        "status": "failure",
        "agent_id": "coding_agent",
        "output": None,
        "artifacts": [],
        "output_contract": None,
        "error": "could not connect to the Ollama daemon",
    }


def blocked_record(task_id="V1"):
    return {"task_id": task_id, "status": "blocked", "agent_id": "", "output": None,
            "artifacts": [], "output_contract": None}


def context(inputs, *, task_id="W1", goal="Report on UK inflation and orders",
            description="Write up the results.", tools=None, metadata=None):
    return ExecutionContext(task_id=task_id, user_goal=goal,
                            task_description=description, resolved_inputs=inputs,
                            available_tools=list(tools or []),
                            metadata=dict(metadata or {}))


def upstream(*records):
    return {"upstream": {record["task_id"]: record for record in records}}


class StubClient:
    """Stands in for Ollama. Returns the queued replies, in order."""

    def __init__(self, *replies, model="stub"):
        self.replies = list(replies)
        self.model = model
        self.calls = []

    async def generate(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        if not self.replies:
            raise AssertionError("the agent made more model calls than were queued")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------------ style

class TestStyle:
    def test_mode_aliases(self):
        assert normalize_mode("deterministic") == "plain"
        assert normalize_mode("HIGH") == "full"
        assert normalize_mode(None) == "standard"
        assert normalize_mode("nonsense") == "standard"

    def test_format_aliases(self):
        assert normalize_format("executive summary") == "summary"
        assert normalize_format("status") == "brief"
        assert normalize_format("md") == "report"

    def test_plain_mode_makes_no_model_calls(self):
        style = style_for("plain")
        assert style.max_model_calls == 0 and style.narrate is False

    def test_brief_never_narrates_whatever_the_mode(self):
        style = style_for("full", "brief")
        assert style.max_model_calls == 0
        assert style.narrate is False and style.narrate_sections is False

    def test_summary_drops_per_section_prose(self):
        style = style_for("full", "summary")
        assert style.narrate is True and style.narrate_sections is False
        assert style.max_model_calls <= 2


# --------------------------------------------------------------------- findings

class TestFindings:
    def test_research_contract_is_read(self):
        finding = finding_from_upstream("R1", research_record())
        assert finding.kind == "research" and finding.succeeded
        assert "3.6%" in finding.answer
        assert len(finding.sources) == 2 and len(finding.quotes) == 1
        assert finding.confidence == "high"

    def test_research_supported_values_come_from_verified_quotes(self):
        finding = finding_from_upstream("R1", research_record())
        assert "3.6" in finding.supported_values
        assert "2026" in finding.supported_values

    def test_analysis_contract_is_read(self):
        finding = finding_from_upstream("D1", analysis_record())
        assert finding.kind == "data_analysis"
        assert "96.74" in finding.supported_values
        assert finding.artifacts == ["outputs/analysis/abc/report.md"]

    def test_failure_keeps_its_reason(self):
        finding = finding_from_upstream("C1", failing_record())
        assert finding.status == "failure"
        assert "Ollama" in finding.error

    def test_task_with_no_contract_is_still_reported(self):
        record = {"task_id": "X1", "status": "success", "agent_id": "writing_agent",
                  "output": "some text", "artifacts": [], "output_contract": None}
        finding = finding_from_upstream("X1", record)
        assert finding.answer == "some text" and finding.succeeded

    def test_findings_keep_the_resolver_order(self):
        inputs = upstream(research_record(), analysis_record(), failing_record())
        ids = [f.task_id for f in findings_from_inputs(inputs)]
        assert ids == ["R1", "D1", "C1"]

    def test_no_upstream_gives_no_findings(self):
        assert findings_from_inputs({"question": "x"}) == []


class TestBibliography:
    def test_two_tasks_each_numbering_from_one_are_renumbered(self):
        first = finding_from_upstream("R1", research_record("R1"))
        second = finding_from_upstream("R2", research_record("R2"))
        second.sources = [SourceRef(title="Other", url="https://other.example/a")]
        second.answer = "Something else entirely [1]."

        bibliography = build_bibliography([first, second])
        assert len(bibliography) == 3
        assert bibliography.renumber(first.answer, "R1").endswith(
            "3.6% in November 2026 [1].")
        assert bibliography.renumber(second.answer, "R2") == "Something else entirely [3]."

    def test_the_same_source_cited_twice_gets_one_entry(self):
        first = finding_from_upstream("R1", research_record("R1"))
        second = finding_from_upstream("R2", research_record("R2"))
        bibliography = build_bibliography([first, second])
        assert len(bibliography) == 2
        assert bibliography.document_number("R2", 1) == 1

    def test_a_marker_with_no_source_is_removed_not_left_dangling(self):
        finding = Finding(task_id="R1", agent_id="a", kind="research", status="success",
                          heading="h", answer="A claim [4] and another [1].",
                          sources=[SourceRef(title="One", url="https://a.example")])
        bibliography = build_bibliography([finding])
        rewritten = bibliography.renumber(finding.answer, "R1")
        assert "[4]" not in rewritten and "[1]" in rewritten

    def test_reference_lines_are_numbered_from_one(self):
        bibliography = build_bibliography(
            [finding_from_upstream("R1", research_record())])
        lines = bibliography.reference_lines()
        assert lines[0].startswith("[1] Consumer price inflation, UK")
        assert "https://www.ons.gov.uk/cpi" in lines[0]


# ----------------------------------------------------------------------- ledger

class TestLedger:
    def test_tasks_are_sorted_by_what_happened(self):
        ledger = build_ledger(findings_from_inputs(
            upstream(research_record(), failing_record(), blocked_record())))
        assert [f.task_id for f in ledger.completed] == ["R1"]
        assert [f.task_id for f in ledger.failed] == ["C1"]
        assert [f.task_id for f in ledger.blocked] == ["V1"]
        assert ledger.total == 3

    def test_a_failure_puts_an_item_on_the_outstanding_list(self):
        ledger = build_ledger(findings_from_inputs(upstream(failing_record())))
        items = [i for i in ledger.outstanding if i.severity == "failed"]
        assert len(items) == 1
        assert "Ollama" in items[0].detail
        assert "ollama" in items[0].suggestion.lower()

    def test_a_blocked_task_says_why_it_never_ran(self):
        ledger = build_ledger(findings_from_inputs(upstream(blocked_record())))
        item = ledger.outstanding[0]
        assert item.severity == "blocked"
        assert "depends on" in item.detail

    def test_an_answer_that_failed_its_own_checks_is_outstanding(self):
        record = research_record()
        record["output_contract"]["verification"] = {"figures_unsupported": ["94.2"]}
        record["output_contract"]["grounded"] = False
        ledger = build_ledger(findings_from_inputs(upstream(record)))
        assert [f.task_id for f in ledger.completed] == ["R1"]   # it did answer
        unverified = [i for i in ledger.outstanding if i.severity == "unverified"]
        assert len(unverified) == 1 and "94.2" in unverified[0].detail
        assert ledger.status == "completed_with_unverified_claims"

    def test_agent_reported_limitations_become_outstanding_items(self):
        record = research_record()
        record["output_contract"]["limitations"] = ["only one source was found"]
        ledger = build_ledger(findings_from_inputs(upstream(record)))
        assert any(i.severity == "limited" and "one source" in i.summary
                   for i in ledger.outstanding)

    def test_a_clean_run_has_nothing_outstanding(self):
        ledger = build_ledger(findings_from_inputs(
            upstream(research_record(), analysis_record())))
        assert ledger.outstanding == [] and ledger.status == "completed"
        assert ledger.verified_count == 2

    def test_a_missing_grounding_verdict_is_not_a_failed_one(self):
        record = analysis_record()
        record["output_contract"].pop("grounded")
        ledger = build_ledger(findings_from_inputs(upstream(record)))
        assert ledger.verified_count == 1

    def test_headline_names_failures_and_blocks(self):
        ledger = build_ledger(findings_from_inputs(
            upstream(research_record(), failing_record(), blocked_record())))
        headline = ledger.headline()
        assert "1 of 3 tasks completed" in headline
        assert "1 failed" in headline and "1 blocked" in headline

    def test_status_is_partial_when_something_failed(self):
        ledger = build_ledger(findings_from_inputs(
            upstream(research_record(), failing_record())))
        assert ledger.status == "partial"

    def test_status_is_failed_when_nothing_succeeded(self):
        ledger = build_ledger(findings_from_inputs(upstream(failing_record())))
        assert ledger.status == "failed"

    def test_the_same_problem_from_four_agents_is_listed_once(self):
        items = [OutstandingItem("failed", f"T{i}", "the local model was unavailable")
                 for i in range(4)]
        assert len(deduplicate_outstanding(items)) == 1

    def test_outstanding_is_ordered_worst_first(self):
        record = research_record()
        record["output_contract"]["limitations"] = ["only one source"]
        record["output_contract"]["grounded"] = False
        ledger = build_ledger(findings_from_inputs(upstream(record, failing_record())))
        assert [i.severity for i in ledger.outstanding] == [
            "failed", "unverified", "limited"]


# --------------------------------------------------------------------- grounding

class TestGrounding:
    def test_figures_are_found_and_citations_ignored(self):
        assert figures_in("Inflation was 3.6% [1] in 2026.") == ["3.6", "2026"]

    def test_thousands_separators_normalise(self):
        assert figures_in("Revenue of 1,250,000 USD") == ["1250000"]

    def test_a_figure_inside_a_longer_number_is_not_a_match(self):
        # "24" occurs inside "2024"; substring matching would call this supported.
        guard = NarrativeGuard()
        check = guard.check("The rate was 24%.", ["2024"])
        assert check.grounded is False and "24" in check.unsupported_figures

    def test_a_reported_figure_passes(self):
        guard = NarrativeGuard()
        assert guard.check("The rate was 3.6%.", ["3.6"]).grounded

    def test_an_invented_figure_is_caught(self):
        guard = NarrativeGuard()
        check = guard.check("Inflation reached 94.2% last month.", ["3.6"])
        assert check.grounded is False and "94.2" in check.unsupported_figures

    def test_small_counts_are_not_treated_as_claims(self):
        guard = NarrativeGuard()
        assert guard.check("Three of the 5 tasks ran.", []).grounded

    def test_a_clean_bill_of_health_is_checked_against_the_ledger(self):
        ledger = build_ledger(findings_from_inputs(
            upstream(research_record(), failing_record())))
        guard = NarrativeGuard()
        check = guard.check("All tasks completed successfully.", ["3.6"], ledger)
        assert check.grounded is False
        assert "clean run" in check.false_claims[0]

    def test_the_same_sentence_is_fine_when_the_run_really_was_clean(self):
        ledger = build_ledger(findings_from_inputs(upstream(research_record())))
        guard = NarrativeGuard()
        assert guard.check("All tasks completed successfully.", [], ledger).grounded

    def test_claiming_everything_was_verified_is_checked_too(self):
        record = research_record()
        record["output_contract"]["grounded"] = False
        ledger = build_ledger(findings_from_inputs(upstream(record)))
        guard = NarrativeGuard()
        check = guard.check("Every finding was verified against its sources.",
                            [], ledger)
        assert check.grounded is False and check.false_claims

    def test_off_mode_checks_nothing(self):
        guard = NarrativeGuard(mode="off")
        assert guard.check("Inflation hit 94.2%.", []).grounded

    def test_evidence_text_counts_as_support(self):
        guard = NarrativeGuard()
        assert guard.check("Inflation was 3.6%.", [],
                           evidence_text="rose by 3.6% in the 12 months").grounded


# --------------------------------------------------------------------- composing

class TestComposer:
    def _parts(self, *records):
        findings = findings_from_inputs(upstream(*records))
        return findings, build_bibliography(findings), build_ledger(findings)

    def test_the_brief_is_done_outstanding_and_sources(self):
        findings, bibliography, ledger = self._parts(
            research_record(), failing_record())
        document = compose_brief(goal="Check inflation", ledger=ledger,
                                 bibliography=bibliography, findings=findings)
        assert "## Done" in document and "## Outstanding" in document
        assert "C1" in document and "3.6%" in document

    def test_the_report_states_the_run_status_up_front(self):
        findings, bibliography, ledger = self._parts(
            research_record(), failing_record(), blocked_record())
        document = compose_report(goal="g", overview="", key_points=[], ledger=ledger,
                                  bibliography=bibliography, findings=findings)
        assert "1 of 3 tasks completed" in document
        assert "## What was done" in document
        assert "## What is outstanding" in document

    def test_every_task_appears_in_the_table(self):
        findings, bibliography, ledger = self._parts(
            research_record(), failing_record(), blocked_record())
        document = compose_report(goal="g", overview="", key_points=[], ledger=ledger,
                                  bibliography=bibliography, findings=findings)
        for task_id in ("R1", "C1", "V1"):
            assert f"| {task_id} |" in document

    def test_a_report_without_model_prose_is_still_complete(self):
        findings, bibliography, ledger = self._parts(research_record())
        document = compose_report(goal="g", overview="", key_points=[], ledger=ledger,
                                  bibliography=bibliography, findings=findings)
        assert "no language model was used" in document
        assert "3.6%" in document and "## References" in document

    def test_citations_in_the_document_resolve(self):
        findings, bibliography, ledger = self._parts(research_record())
        document = compose_report(goal="g", overview="", key_points=[], ledger=ledger,
                                  bibliography=bibliography, findings=findings)
        assert "[1]" in document
        assert "[1] Consumer price inflation, UK" in document

    def test_failed_tasks_get_their_own_section_with_the_reason(self):
        findings, bibliography, ledger = self._parts(failing_record())
        document = compose_report(goal="g", overview="", key_points=[], ledger=ledger,
                                  bibliography=bibliography, findings=findings)
        assert "Status: failure" in document and "Ollama" in document

    def test_model_prose_lands_in_the_overview(self):
        findings, bibliography, ledger = self._parts(research_record())
        document = compose_report(goal="g", overview="Inflation eased slightly.",
                                  key_points=["CPI at 3.6%"], ledger=ledger,
                                  bibliography=bibliography, findings=findings)
        assert "Inflation eased slightly." in document
        assert "- CPI at 3.6%" in document

    def test_the_summary_is_one_page(self):
        findings, bibliography, ledger = self._parts(research_record(),
                                                     analysis_record())
        document = compose_summary(goal="g", overview="Prose.", key_points=[],
                                   ledger=ledger, bibliography=bibliography,
                                   findings=findings)
        assert "## Key points" not in document
        assert "## Outstanding" in document and "## Sources" in document

    def test_compose_dispatches_on_format(self):
        findings, bibliography, ledger = self._parts(research_record())
        kwargs = dict(goal="g", overview="", key_points=[], ledger=ledger,
                      bibliography=bibliography, findings=findings)
        assert compose(style=style_for("plain", "brief"),
                       **kwargs).startswith("# Status:")
        assert "## What was done" in compose(style=style_for("plain", "report"),
                                            **kwargs)

    def test_evidence_offered_to_the_model_is_verified_material_only(self):
        findings, bibliography, _ = self._parts(research_record(), failing_record())
        evidence = build_evidence_block(findings, bibliography, 9000)
        assert "Verified quote [1]" in evidence
        assert "C1" not in evidence           # a failure has nothing to write from

    def test_the_evidence_block_respects_its_budget(self):
        findings, bibliography, _ = self._parts(research_record())
        assert build_evidence_block(findings, bibliography, 0) == ""
        assert len(build_evidence_block(findings, bibliography, 80)) <= 80

    def test_the_model_is_told_what_is_outstanding(self):
        _, _, ledger = self._parts(research_record(), failing_record())
        block = build_outstanding_block(ledger)
        assert "never claim it is done" in block and "[failed]" in block


# ------------------------------------------------------------------- the agent

class TestWritingAgent:
    def test_plain_mode_writes_a_document_with_no_model(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record(),
                                                    analysis_record()))))
        assert result.status == "success"
        assert result.metadata["model_calls"] == 0
        assert "3.6%" in result.output and "96.74" in result.output
        assert result.metadata["output_contract"]["kind"] == "report"

    def test_the_document_is_written_to_disk(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert len(result.artifacts) == 2
        document = Path(result.artifacts[0]).read_text(encoding="utf-8")
        assert document == result.output
        status = json.loads(Path(result.artifacts[1]).read_text(encoding="utf-8"))
        assert status["ledger"]["status"] == "completed"

    def test_it_reports_a_run_in_which_everything_failed(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(failing_record(),
                                                    blocked_record()))))
        assert result.status == "success"          # the report itself succeeded
        contract = result.metadata["output_contract"]
        assert contract["run_status"] == "failed"
        assert set(contract["not_done"]) == {"C1", "V1"}
        assert "Ollama" in result.output

    def test_the_contract_separates_done_from_not_done(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(
            research_record(), failing_record(), blocked_record()))))
        contract = result.metadata["output_contract"]
        assert contract["completed"] == ["R1"]
        assert set(contract["not_done"]) == {"C1", "V1"}
        assert [i["severity"] for i in contract["outstanding"]] == ["failed", "blocked"]

    def test_standard_mode_uses_the_model_prose(self, tmp_path):
        client = StubClient(json.dumps({
            "overview": "UK CPI inflation stood at 3.6% in November 2026 [1].",
            "key_points": ["CPI inflation was 3.6%"]}))
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert len(client.calls) == 1
        assert "UK CPI inflation stood at 3.6%" in result.output
        assert result.metadata["model_calls"] == 1

    def test_an_invented_figure_is_rewritten_then_accepted(self, tmp_path):
        client = StubClient(
            json.dumps({"overview": "Inflation reached 94.2% in November [1].",
                        "key_points": []}),
            json.dumps({"overview": "Inflation was 3.6% in November 2026 [1]."}))
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert len(client.calls) == 2
        assert "94.2" not in result.output and "3.6%" in result.output
        assert result.metadata["grounded"] is True

    def test_prose_that_stays_unsupported_is_dropped(self, tmp_path):
        client = StubClient(
            json.dumps({"overview": "Inflation reached 94.2%.", "key_points": []}),
            json.dumps({"overview": "Inflation reached 88.1%."}))
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert "94.2" not in result.output and "88.1" not in result.output
        # The deterministic document is still there and still complete.
        assert "3.6%" in result.output and "## What was done" in result.output
        assert any("did not check out" in w for w in result.metadata["warnings"])

    def test_a_model_claiming_a_clean_run_is_corrected(self, tmp_path):
        client = StubClient(
            json.dumps({"overview": "All tasks completed successfully.",
                        "key_points": []}),
            json.dumps({"overview": "The inflation figure was established [1]."}))
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record(),
                                                    failing_record()))))
        assert "All tasks completed successfully" not in result.output
        assert "1 of 2 tasks completed" in result.output

    def test_unsupported_key_points_are_dropped_individually(self, tmp_path):
        client = StubClient(json.dumps({
            "overview": "Inflation was 3.6% [1].",
            "key_points": ["CPI inflation was 3.6%", "Unemployment hit 7.9%"]}))
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert "3.6%" in result.output and "7.9%" not in result.output

    def test_an_unreachable_model_costs_one_attempt_not_one_per_finding(self, tmp_path):
        client = StubClient(VisionBackendError("connection refused"))
        agent = WritingAgent(authoring=False, text_client=client, mode="full",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record(),
                                                    analysis_record()))))
        assert len(client.calls) == 1
        assert result.metadata["model_calls"] == 0
        assert result.metadata["model"] == "none"
        assert "3.6%" in result.output            # the document is complete anyway
        assert any("unavailable" in w for w in result.metadata["warnings"])

    def test_a_brief_asks_the_model_for_nothing(self, tmp_path):
        client = StubClient()
        agent = WritingAgent(authoring=False, text_client=client, mode="full", output_format="brief",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert client.calls == []
        assert result.output.startswith("# Status:")

    def test_the_plan_can_set_the_format(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        inputs = {**upstream(research_record()), "format": "brief"}
        result = run(agent.execute(context(inputs)))
        assert result.metadata["format"] == "brief"

    def test_the_task_description_can_ask_for_a_summary(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()),
                                           description="Write a summary of findings.")))
        assert result.metadata["format"] == "summary"

    def test_the_users_goal_titles_the_document(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()),
                                           goal="Quarterly inflation review")))
        assert result.output.startswith("# Quarterly inflation review")

    def test_no_upstream_says_so_rather_than_inventing_a_document(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context({"question": "anything"})))
        assert result.status == "success"
        assert "Nothing to report" in result.output
        assert result.metadata["output_contract"]["run_status"] == "nothing_to_report"

    def test_nothing_established_means_nothing_narrated(self, tmp_path):
        client = StubClient()        # any call at all would raise
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(failing_record()))))
        assert client.calls == []
        assert result.metadata["output_contract"]["run_status"] == "failed"

    def test_full_mode_writes_a_paragraph_per_finding(self, tmp_path):
        client = StubClient(
            json.dumps({"overview": "Both questions were answered [1].",
                        "key_points": []}),
            json.dumps({"text": "CPI inflation was 3.6% in November 2026 [1]."}),
            json.dumps({"text": "The mean order value was 96.74."}))
        agent = WritingAgent(authoring=False, text_client=client, mode="full",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record(),
                                                    analysis_record()))))
        assert len(client.calls) == 3
        assert result.metadata["metrics"]["sections_written"] == 2
        assert "The mean order value was 96.74." in result.output

    def test_an_unsupported_section_falls_back_to_the_agents_own_answer(self, tmp_path):
        client = StubClient(
            json.dumps({"overview": "", "key_points": []}),
            json.dumps({"text": "Inflation was 11.1% in November [1]."}))
        agent = WritingAgent(authoring=False, text_client=client, mode="full",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert "11.1%" not in result.output
        assert "3.6%" in result.output

    def test_the_model_never_exceeds_its_allowance(self, tmp_path):
        replies = [json.dumps({"overview": "Answered [1].", "key_points": []})]
        replies += [json.dumps({"text": "Restated [1]."})] * 8
        client = StubClient(*replies)
        agent = WritingAgent(authoring=False, text_client=client, mode="full",
                             output_dir=str(tmp_path))
        records = [research_record(f"R{i}") for i in range(8)]
        run(agent.execute(context(upstream(*records))))
        assert len(client.calls) <= style_for("full").max_model_calls

    def test_prose_that_is_not_json_is_not_guessed_at(self, tmp_path):
        client = StubClient("Sure! Here is your summary: inflation was 3.6%.")
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert result.status == "success" and "3.6%" in result.output

    def test_fenced_json_is_read(self, tmp_path):
        client = StubClient('```json\n{"overview": "Inflation was 3.6% [1].",'
                            ' "key_points": []}\n```')
        agent = WritingAgent(authoring=False, text_client=client, mode="standard",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        assert "Inflation was 3.6%" in result.output

    def test_citations_from_two_research_tasks_are_renumbered_in_the_document(
            self, tmp_path):
        second = research_record("R2")
        second["output_contract"]["sources"] = [
            {"title": "A different page", "url": "https://other.example/x",
             "provider": "brave"}]
        second["output_contract"]["summary"] = "A different finding [1]."
        second["output_contract"]["answers"] = []
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record("R1"), second))))
        assert "A different finding [3]." in result.output
        assert "[3] A different page" in result.output

    def test_the_contract_records_how_the_document_was_produced(self, tmp_path):
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()))))
        metrics = result.metadata["output_contract"]["metrics"]
        assert metrics["tasks_read"] == 1 and metrics["sources"] == 2
        assert metrics["model_calls"] == 0


# ------------------------------------------------------- scheduler integration

class TestSchedulerIntegration:
    def _plan(self, always_run: bool):
        return ExecutionPlan(
            plan_id="p1", user_goal="g",
            tasks=[
                TaskExecutionDetail(task_id="A1", description="work",
                                    agent_type="coding_agent"),
                TaskExecutionDetail(task_id="W1", description="report",
                                    agent_type="writing_agent",
                                    dependencies=["A1"], always_run=always_run),
            ],
            dependency_graph={"edges": [{"from": "A1", "to": "W1"}]},
            execution_strategy="serial")

    def test_a_reporting_task_runs_even_when_its_dependency_failed(self):
        manager = DependencyManager(self._plan(always_run=True))
        manager.mark_failed("A1")
        assert manager.states["W1"] == TaskState.READY

    def test_an_ordinary_task_is_still_blocked_by_a_failure(self):
        manager = DependencyManager(self._plan(always_run=False))
        manager.mark_failed("A1")
        assert manager.states["W1"] == TaskState.BLOCKED

    def test_a_dependency_that_never_ran_is_still_visible_to_the_reporter(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = OutputManager("p1", base_dir=tmp)
            task = TaskExecutionDetail(task_id="W1", description="report",
                                       dependencies=["A1"], always_run=True)
            inputs = InputResolver(manager).resolve(task)
        assert inputs["upstream"]["A1"]["status"] == "blocked"
        ledger = build_ledger(findings_from_inputs(inputs))
        assert [f.task_id for f in ledger.blocked] == ["A1"]

    def test_the_final_output_is_the_report_when_one_was_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = ExecutionPlan(
                plan_id="p2", user_goal="g",
                tasks=[TaskExecutionDetail(task_id="A1", description="a"),
                       TaskExecutionDetail(task_id="W1", description="w",
                                           dependencies=["A1"])],
                dependency_graph={"edges": [{"from": "A1", "to": "W1"}]},
                execution_strategy="serial")
            manager = OutputManager("p2", base_dir=tmp)
            manager.store_result(TaskResult(task_id="A1", status="success",
                                            output="42"))
            manager.store_result(TaskResult(
                task_id="W1", status="success", output="# Report\n\nAll of it.",
                metadata={"output_contract": {"kind": "report"}}))
            scheduler = Scheduler(plan, executor=None, output_manager=manager)
            assert scheduler._final_output() == "# Report\n\nAll of it."

    def test_parallel_terminal_tasks_are_all_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = ExecutionPlan(
                plan_id="p3", user_goal="g",
                tasks=[TaskExecutionDetail(task_id=tid, description=tid)
                       for tid in ("A1", "B1", "C1")],
                dependency_graph={"edges": []}, execution_strategy="parallel")
            manager = OutputManager("p3", base_dir=tmp)
            manager.store_result(TaskResult(task_id="A1", status="success",
                                            output="1,250,000 USD"))
            manager.store_result(TaskResult(task_id="B1", status="success",
                                            output="96.74"))
            manager.store_result(TaskResult(task_id="C1", status="failure",
                                            output=None, error="boom"))
            scheduler = Scheduler(plan, executor=None, output_manager=manager)
            output = scheduler._final_output()

        # The old implementation returned "1,250,000 USD" and discarded the rest.
        assert "1,250,000 USD" in output and "96.74" in output
        assert "[C1] not produced: boom" in output


# ------------------------------------------------- the contracts agents publish

class TestRealContractShapes:
    """Pinned against what the agents actually emit, not what is convenient here.

    These shapes were taken from a real six-agent run. They are easy to guess wrong
    -- the vision agent says ``document_answer`` and numbers *excerpts*, the coding
    agent says ``python_program`` and has no written answer at all -- and guessing
    wrong degrades silently to a report that merely prints the raw output.
    """

    def test_the_vision_agents_document_answer_is_read(self):
        contract = {
            "version": "1.0", "kind": "document_answer", "producer": "vision_agent",
            "question": "What was the revenue for Q3?",
            "answer": "1,250,000 USD",
            "documents": [{"filename": "report.docx", "doc_type": "docx", "pages": 1}],
            "document_paths": ["D:\\x\\report.docx"],
            "citations": [{"excerpt": 1, "pages": [1], "location": "p.1",
                           "section": "Quarterly Report"}],
            "evidence": [
                {"excerpt": 1, "location": "p.1", "section": "Quarterly Report",
                 "text": "Revenue for Q3 was 1,250,000 USD across all regions."},
                {"excerpt": 2, "location": "p.2", "section": "Risks",
                 "text": "Supply chain delays affected 14 shipments."}],
            "grounded": True, "confidence": "high",
        }
        finding = finding_from_upstream("V1", {
            "task_id": "V1", "status": "success", "agent_id": "vision_agent",
            "output": "1,250,000 USD", "artifacts": ["D:\\x\\report.docx"],
            "output_contract": contract})

        assert finding.label == "Document reading"
        assert finding.heading == "What was the revenue for Q3?"
        # Only the cited excerpt, not every retrieved one.
        assert len(finding.quotes) == 1
        assert "1,250,000" in finding.quotes[0]["text"]
        assert "1250000" in finding.supported_values
        assert [s.title for s in finding.sources] == ["report.docx"]

    def test_an_excerpt_number_is_not_treated_as_a_source_number(self):
        contract = {
            "kind": "document_answer", "question": "q", "answer": "The total is 10 [2].",
            "documents": [{"filename": "a.pdf"}, {"filename": "b.pdf"}],
            "citations": [{"excerpt": 2}],
            "evidence": [{"excerpt": 2, "location": "p.3", "text": "The total is 10."}],
        }
        finding = finding_from_upstream("V1", {
            "task_id": "V1", "status": "success", "agent_id": "vision_agent",
            "output": "", "artifacts": [], "output_contract": contract})
        assert finding.citations_index_sources is False

        bibliography = build_bibliography([finding])
        # Both documents are listed, but [2] is not silently repointed at b.pdf.
        assert len(bibliography) == 2
        assert bibliography.document_number("V1", 2) is None
        assert "[2]" not in bibliography.renumber(finding.answer, "V1")

    def test_the_coding_agents_python_program_is_read(self):
        contract = {
            "version": "1.0", "kind": "python_program", "producer": "coding_agent",
            "program_file": "palindrome_checker.py",
            "entry_module": "palindrome_checker",
            "public_api": ["def is_palindrome(text)"],
            "stdout": "True\r\n", "stderr": "", "exit_code": 0,
            "tests": {"generated": True, "passed": True, "exit_code": 0},
        }
        finding = finding_from_upstream("C1", {
            "task_id": "C1", "status": "success", "agent_id": "coding_agent",
            "output": "True", "artifacts": ["palindrome_checker.py"],
            "output_contract": contract})

        assert finding.label == "Code"
        assert finding.heading == "palindrome_checker.py"
        assert "It printed: `True`" in finding.answer
        assert "Generated tests passed." in finding.answer
        assert finding.limitations == []

    def test_a_program_whose_tests_failed_says_so(self):
        contract = {"kind": "python_program", "program_file": "x.py",
                    "stdout": "", "exit_code": 0,
                    "tests": {"generated": True, "passed": False}}
        finding = finding_from_upstream("C1", {
            "task_id": "C1", "status": "success", "agent_id": "coding_agent",
            "output": "", "artifacts": [], "output_contract": contract})
        assert "did not pass" in finding.answer
        ledger = build_ledger([finding])
        assert any("tests" in item.summary for item in ledger.outstanding)

    def test_untested_code_is_reported_as_unchecked(self):
        contract = {"kind": "python_program", "program_file": "x.py",
                    "stdout": "ok", "exit_code": 0, "tests": {"generated": False}}
        finding = finding_from_upstream("C1", {
            "task_id": "C1", "status": "success", "agent_id": "coding_agent",
            "output": "", "artifacts": [], "output_contract": contract})
        assert any("not checked" in limitation for limitation in finding.limitations)

    def test_the_analysis_narrative_dict_is_not_printed_as_a_dict(self):
        contract = {
            "kind": "data_analysis", "question": "What is the mean amount?",
            "answer": "No column matching this question was found.",
            "narrative": {"summary": "The dataset contains 62 orders.", "answer": "",
                          "findings": ["The mean of the 'units' column is 96.741935."]},
            "direct_answer": {"text": "No column matching this question was found.",
                              "value": None},
            "figures_verified": ["62", "96.741935"],
            "grounded": True,
        }
        finding = finding_from_upstream("D1", {
            "task_id": "D1", "status": "success", "agent_id": "data_analysis_agent",
            "output": "", "artifacts": [], "output_contract": contract})
        assert "{" not in finding.answer and "'summary'" not in finding.answer
        assert "The dataset contains 62 orders." in finding.answer
        assert "96.741935" in finding.answer
        assert "96.741935" in finding.supported_values

    def test_a_summary_already_inside_the_answer_is_not_repeated(self):
        contract = {
            "kind": "data_analysis", "question": "q",
            "answer": "Direct answer.\n\nThe dataset contains 62 orders.",
            "narrative": {"summary": "The dataset contains 62 orders.",
                          "findings": []},
        }
        finding = finding_from_upstream("D1", {
            "task_id": "D1", "status": "success", "agent_id": "a", "output": "",
            "artifacts": [], "output_contract": contract})
        assert finding.answer.count("The dataset contains 62 orders.") == 1

    def test_top_level_unsupported_figures_are_read(self):
        contract = {"kind": "data_analysis", "question": "q", "answer": "a",
                    "grounded": False, "figures_unsupported": ["41.3"]}
        ledger = build_ledger([finding_from_upstream("D1", {
            "task_id": "D1", "status": "success", "agent_id": "a", "output": "",
            "artifacts": [], "output_contract": contract})])
        assert any("41.3" in item.detail for item in ledger.outstanding)

    def test_the_reasoning_agents_verification_verdict_is_read(self):
        contract = {
            "kind": "reasoning", "question": "What is the derivative?",
            "answer": "The derivative is 3*x**2 + 2.",
            "computed": {"m1": {"derivative": "3*x**2 + 2"}},
            "figures_verified": ["3"],
            "verification": {"verified": False, "confidence": 0.0,
                             "checks": [{"name": "math:recompute", "passed": False}]},
            "claim_contradictions": [],
            "grounded": True,
        }
        ledger = build_ledger([finding_from_upstream("R1", {
            "task_id": "R1", "status": "success", "agent_id": "reasoning_agent",
            "output": "", "artifacts": [], "output_contract": contract})])
        unverified = [i for i in ledger.outstanding if i.severity == "unverified"]
        assert len(unverified) == 1
        assert "math:recompute" in unverified[0].detail

    def test_a_passing_verification_raises_nothing(self):
        contract = {
            "kind": "reasoning", "question": "q", "answer": "a",
            "verification": {"verified": True, "checks": [
                {"name": "math:recompute", "passed": True}]},
            "grounded": True,
        }
        ledger = build_ledger([finding_from_upstream("R1", {
            "task_id": "R1", "status": "success", "agent_id": "reasoning_agent",
            "output": "", "artifacts": [], "output_contract": contract})])
        assert ledger.outstanding == []


class TestFailurePathPlumbing:
    """The scheduler must carry enough about a failure for the report to be useful."""

    def test_a_dependencys_failure_reason_reaches_the_reporter(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = OutputManager("p4", base_dir=tmp)
            manager.store_result(TaskResult(
                task_id="A1", status="failed", output=None,
                error="No dataset was provided.", agent_id="data_analysis_agent"))
            task = TaskExecutionDetail(task_id="W1", description="report",
                                       dependencies=["A1"], always_run=True)
            inputs = InputResolver(manager).resolve(task)

        assert inputs["upstream"]["A1"]["error"] == "No dataset was provided."
        ledger = build_ledger(findings_from_inputs(inputs))
        item = ledger.outstanding[0]
        assert "No dataset was provided." in item.detail
        assert "file path" in item.suggestion

    def test_a_task_asking_for_no_retries_is_still_attempted_once(self):
        """`max_retries: 0` used to mean the task never ran at all."""
        from multi_agent_brain.scheduler.task_executor import TaskExecutor

        class OneShotAgent:
            agent_id = "stub_agent"
            capabilities = ["writing"]
            supported_tools = []

            async def execute(self, context):
                return TaskResult(task_id=context.task_id, status="success",
                                  output="ran")

        class Selector:
            def select_agent(self, task):
                return OneShotAgent()

        class Tools:
            def get_tools(self, names):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            manager = OutputManager("p5", base_dir=tmp)
            executor = TaskExecutor(Selector(), InputResolver(manager), manager,
                                    None, Tools())
            task = TaskExecutionDetail(task_id="T1", description="do it",
                                       max_retries=0)
            result = asyncio.run(executor.execute(task, "goal"))

        assert result.status == "success" and result.output == "ran"


class FakeExportTool(BaseTool):
    """A stand-in for document_export. ``available_tools`` only accepts BaseTool."""

    tool_id = "document_export"
    name = "Document Export"
    description = "stub"
    parameters = {"type": "object", "properties": {}}

    async def execute(self, arguments):          # pragma: no cover - overridden
        raise NotImplementedError


class TestDocumentExport:
    """A report nobody can open is not a deliverable.

    The goal that motivated this -- "prepare a documentation on it & save it in my
    pc in pdf format" -- ran green and left a ``.md`` behind. The tool that writes
    PDFs existing is not the same as the agent calling it.
    """

    # ---- what counts as a request for a file -----------------------------

    @pytest.mark.parametrize("description, expected", [
        ("Prepare the documentation and save it in my pc in pdf format", ["pdf"]),
        ("Produce the report as a Word document", ["docx"]),
        ("Export it as html", ["html"]),
        ("Save as pdf and docx", ["pdf", "docx"]),
        ("Write up the results.", []),
        ("Summarise the attached PDF", []),
        ("Read the attached PDF and write a report", []),
    ])
    def test_the_wording_decides_which_files_are_written(self, description, expected):
        ctx = context(upstream(research_record()), description=description,
                      goal="Report on UK inflation")
        assert WritingAgent._requested_exports(ctx) == expected

    def test_a_plan_may_state_the_format_outright(self):
        ctx = context(upstream(research_record()),
                      description="Write up the results.")
        ctx.resolved_inputs["export_format"] = "pdf"
        assert WritingAgent._requested_exports(ctx) == ["pdf"]

    def test_a_shape_key_holding_a_file_format_is_read_as_one(self):
        """``{"format": "pdf"}`` means the file, not the document's shape."""
        ctx = context(upstream(research_record()))
        ctx.resolved_inputs["format"] = "docx"
        assert WritingAgent._requested_exports(ctx) == ["docx"]

    def test_a_shape_key_holding_a_shape_asks_for_no_file(self):
        ctx = context(upstream(research_record()))
        ctx.resolved_inputs["format"] = "brief"
        assert WritingAgent._requested_exports(ctx) == []

    def test_asking_for_markdown_asks_for_nothing_extra(self):
        """The agent already writes markdown; exporting it again is a no-op."""
        ctx = context(upstream(research_record()))
        ctx.resolved_inputs["export_format"] = "markdown"
        assert WritingAgent._requested_exports(ctx) == []

    def test_no_more_than_two_files_are_written(self):
        ctx = context(upstream(research_record()),
                      description="save as pdf, docx, html and txt")
        assert len(WritingAgent._requested_exports(ctx)) == 2

    def test_the_task_wording_beats_the_goal(self):
        """A goal naming a PDF may be describing the run's input."""
        ctx = context(upstream(research_record()),
                      goal="Summarise the quarterly report and save it as a pdf",
                      description="Write the section on inflation as a docx file")
        assert WritingAgent._requested_exports(ctx) == ["docx"]

    # ---- the file actually appearing -------------------------------------

    def test_a_pdf_is_written_and_can_be_opened(self, tmp_path):
        from multi_agent_brain.tools.document_export import DocumentExportTool

        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(
            upstream(research_record()),
            description="Prepare the documentation and save it in pdf format",
            tools=[DocumentExportTool()])))

        assert result.status == "success"
        contract = result.metadata["output_contract"]
        exported = contract["exported_paths"]
        assert len(exported) == 1

        pdf = Path(exported[0])
        assert pdf.suffix == ".pdf" and pdf.exists() and pdf.stat().st_size > 0
        assert str(pdf) in result.artifacts
        assert pdf.read_bytes()[:5] == b"%PDF-"

        # The markdown source survives the export. A failed export must not be
        # indistinguishable from a document that was never written.
        assert Path(contract["document_path"]).suffix == ".md"
        assert contract["status_json_path"].endswith("status.json")

    def test_the_two_bookkeeping_paths_survive_an_export(self, tmp_path):
        """They used to be read out of ``artifacts`` by position."""
        from multi_agent_brain.tools.document_export import DocumentExportTool

        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(
            upstream(research_record()),
            description="save it as a docx file",
            tools=[DocumentExportTool()])))

        contract = result.metadata["output_contract"]
        status = json.loads(
            Path(contract["status_json_path"]).read_text(encoding="utf-8"))
        assert status["ledger"]["status"] == "completed"
        assert Path(contract["document_path"]).read_text(
            encoding="utf-8") == result.output

    def test_nothing_is_exported_when_nothing_asked(self, tmp_path):
        from multi_agent_brain.tools.document_export import DocumentExportTool

        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(upstream(research_record()),
                                           tools=[DocumentExportTool()])))
        assert result.metadata["output_contract"]["exported_paths"] == []
        assert not list(Path(str(tmp_path)).rglob("*.pdf"))

    def test_without_the_tool_the_report_still_succeeds(self, tmp_path):
        """The document is the deliverable; the export is a courtesy."""
        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(
            upstream(research_record()),
            description="save it in pdf format")))

        assert result.status == "success"
        contract = result.metadata["output_contract"]
        assert contract["exported_paths"] == []
        assert Path(contract["document_path"]).exists()
        assert any("pdf" in w for w in contract["warnings"])

    def test_a_tool_that_raises_does_not_take_the_report_down(self, tmp_path):
        class Exploding(FakeExportTool):
            async def __call__(self, arguments):
                raise RuntimeError("disk on fire")

        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(
            upstream(research_record()),
            description="save it in pdf format", tools=[Exploding()])))

        assert result.status == "success"
        assert result.metadata["output_contract"]["exported_paths"] == []
        assert Path(
            result.metadata["output_contract"]["document_path"]).exists()

    def test_a_tool_that_returns_an_error_is_reported_not_swallowed(self, tmp_path):
        class Refusing(FakeExportTool):
            async def __call__(self, arguments):
                return {"error": "pdf export needs a library that is not installed",
                        "error_type": "NOT_CONFIGURED"}

        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(
            upstream(research_record()),
            description="save it in pdf format", tools=[Refusing()])))

        contract = result.metadata["output_contract"]
        assert contract["exported_paths"] == []
        assert any("could not be written as pdf" in w for w in contract["warnings"])

    def test_the_export_carries_the_document_not_a_placeholder(self, tmp_path):
        """What lands in the PDF is the report, figures and all."""
        seen = {}

        class Recording(FakeExportTool):
            async def __call__(self, arguments):
                seen.update(arguments)
                target = Path(str(tmp_path)) / "out.pdf"
                target.write_bytes(b"%PDF-1.7\n")
                return {"path": str(target), "format": "pdf"}

        agent = WritingAgent(authoring=False, text_client=StubClient(), mode="plain",
                             output_dir=str(tmp_path))
        result = run(agent.execute(context(
            upstream(research_record()),
            description="save it in pdf format", tools=[Recording()])))

        assert seen["content"] == result.output
        assert "3.6%" in seen["content"]
        assert seen["format"] == "pdf"
        assert seen["filename"] == "document.pdf"


# ===================================================== which file was asked for
#
# Getting this wrong is quiet. The person asks for a spreadsheet, gets a PDF,
# and nothing anywhere reports a failure -- so these cases are pinned down one
# phrasing at a time.


class TestWhichFormatsWereAskedFor:
    @pytest.mark.parametrize("text,expected", [
        ("save it as pdf", ["pdf"]),
        ("save as word", ["docx"]),
        ("produce an excel file of the results", ["xlsx"]),
        ("give me a spreadsheet", ["xlsx"]),
        ("export it as a markdown file", ["md"]),
        ("save it as a text file", ["txt"]),
        ("save it in my pc in pdf format", ["pdf"]),
    ])
    def test_each_of_the_five_formats_is_recognised(self, text, expected):
        assert _formats_in_text(text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("save it as pdf and docx", ["pdf", "docx"]),
        ("export as excel, pdf", ["xlsx", "pdf"]),
        ("give me a markdown file and an xlsx", ["md", "xlsx"]),
        ("produce a pdf document and a spreadsheet", ["pdf", "xlsx"]),
        ("export to pdf, excel and markdown", ["pdf", "xlsx", "md"]),
    ])
    def test_a_format_joined_to_an_accepted_one_comes_with_it(self, text,
                                                              expected):
        """The cue in front of the first governs both. Dropping the second is

        the worst way to fail: the person gets a file, just not the one they
        wanted, and nothing says so."""
        assert _formats_in_text(text) == expected

    @pytest.mark.parametrize("text", [
        "summarise the PDF I attached",
        "read the attached excel and write a report",
        "the spreadsheet in my downloads has the figures",
    ])
    def test_a_format_that_names_an_input_is_not_a_request_for_one(self, text):
        assert _formats_in_text(text) == []

    def test_a_word_between_two_formats_breaks_the_conjunction(self):
        """"the pdf standard and the excel format" is talking about formats.

        The joining rule must not reach across a word like "standard": only
        the first format's own noun, a conjunction and an article may sit
        between the two.
        """
        from multi_agent_brain.agents.writing.writing_agent import _CONJOINED
        assert _CONJOINED.match(" file and an ")
        assert _CONJOINED.match(", ")
        assert _CONJOINED.match(" document or a ")
        assert not _CONJOINED.match(" standard and the ")
        assert not _CONJOINED.match(" of the report and the ")

    def test_no_more_than_two_files_are_produced(self):
        """A plan that names five formats is not asking for five files."""
        from multi_agent_brain.agents.writing.writing_agent import _MAX_EXPORTS
        assert _MAX_EXPORTS == 2

    def test_every_recognised_word_maps_to_a_format_the_tool_writes(self):
        """A word the agent accepts and the exporter cannot write would fail

        only at the end, after the document was already built."""
        from multi_agent_brain.agents.writing.writing_agent import _EXPORT_WORDS
        from multi_agent_brain.tools.document_export import FORMATS
        assert set(_EXPORT_WORDS.values()) <= set(FORMATS)

    def test_all_five_formats_the_user_needs_are_reachable(self):
        from multi_agent_brain.agents.writing.writing_agent import _EXPORT_WORDS
        assert {"pdf", "docx", "xlsx", "md", "txt"} <= set(_EXPORT_WORDS.values())
