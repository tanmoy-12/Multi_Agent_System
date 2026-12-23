"""The system saying what it cannot do, instead of pretending otherwise.

No set of agents covers everything a person might ask for, and the failure mode
that matters is not refusing too much -- it is a green run that quietly answered
a smaller question than the one asked. Until this gate existed, "book me a
flight" scored zero against every agent, fell back to the reasoning agent, and
came back as several confident paragraphs about booking a flight, reported as a
success.
"""
from __future__ import annotations

import asyncio
import tempfile

import pytest

from multi_agent_brain.agents.base import BaseAgent
from multi_agent_brain.models.execution_plan import (
    ExecutionPlan, TaskExecutionDetail, TaskResult,
)
from multi_agent_brain.models.task import Task
from multi_agent_brain.planning.capability_gate import (
    CapabilityGap, CapabilityGate, out_of_scope_reason, summarise,
)
from multi_agent_brain.runtime import build_system
from multi_agent_brain.scheduler.task_state import TaskState


class _Agent(BaseAgent):
    agent_id = "stub_agent"
    agent_name = "Stub"
    capabilities = ["web_research", "writing", "summarization"]
    supported_tools = []

    async def execute(self, context):
        return TaskResult(task_id=context.task_id, status="success",
                          output="done", agent_id=self.agent_id)


# ------------------------------------------------------------- what is out of scope

class TestOutOfScope:
    @pytest.mark.parametrize("description", [
        "Book a flight to London for next Tuesday",
        "Send an email to the team with the summary",
        "Buy the cheapest option you find",
        "Add the flight details to my calendar",
        "Log in to my bank and download the statement",
        # From a live run: the decomposer split this out as its own task and
        # happened to declare an `email` capability, which caught it. The
        # wording must catch it too, so the gate does not depend on the
        # decomposer getting the declaration right.
        "Send the PDF documentation to the team via email",
        "Email the report to my manager",
    ])
    def test_acting_in_the_world_is_out_of_scope(self, description):
        assert out_of_scope_reason(Task(task_id="T", description=description))

    @pytest.mark.parametrize("description", [
        "Write a Python function that sends an email via SMTP",
        "Explain how to book a flight using the Amadeus API",
        "Research the cheapest way to buy index funds",
        "Draft an email to the team summarising the findings",
        "Document how the deploy pipeline works",
        "Summarise the email thread I attached",
        "Research email marketing tools",
        "Write a Python function that emails the report by email",
    ])
    def test_writing_about_it_is_not_doing_it(self, description):
        """A coding task that mentions sending email is still a coding task."""
        assert out_of_scope_reason(Task(task_id="T", description=description)) is None

    @pytest.mark.parametrize("description", [
        "Research the current UK inflation rate",
        "Summarise the attached report",
        "Compute the correlation between price and volume",
    ])
    def test_ordinary_work_is_in_scope(self, description):
        assert out_of_scope_reason(Task(task_id="T", description=description)) is None


# ------------------------------------------------------------------- the gate itself

class TestTheGate:
    def test_a_capability_nobody_publishes_is_a_gap(self):
        gate = CapabilityGate([_Agent()])
        task = Task(task_id="T1", description="Do the thing",
                    required_capabilities=["quantum_computing"])
        assert "quantum_computing" in (gate.assess(task) or "")

    def test_one_matching_capability_is_enough(self):
        """A task wanting two things, one of which an agent has, is doable."""
        gate = CapabilityGate([_Agent()])
        task = Task(task_id="T1", description="Find prices",
                    required_capabilities=["web_research", "price_comparison"])
        assert gate.assess(task) is None

    def test_a_task_declaring_nothing_is_not_refused_on_capabilities(self):
        gate = CapabilityGate([_Agent()])
        assert gate.assess(Task(task_id="T1", description="Summarise it")) is None

    def test_the_covered_set_comes_from_the_agents_themselves(self):
        """Never a hand-written list: one kept apart from the agents drifts."""
        gate = CapabilityGate([_Agent()])
        assert gate.covered == {"web_research", "writing", "summarization"}

    def test_dependents_of_a_gap_are_gaps_too(self):
        gate = CapabilityGate([_Agent()])
        tasks = [
            Task(task_id="T1", description="Book a flight to London"),
            Task(task_id="T2", description="Summarise the itinerary"),
        ]
        gaps = gate.assess_plan(tasks, dependents_of=lambda tid: ["T2"]
                                if tid == "T1" else [])
        assert set(gaps) == {"T1", "T2"}
        assert gaps["T1"].caused_by is None
        assert gaps["T2"].caused_by == "T1"

    def test_a_knock_on_reads_as_out_of_scope_not_as_a_breakage(self):
        gap = CapabilityGap(task_id="T2", reason="making bookings",
                            caused_by="T1")
        sentence = gap.sentence()
        assert "T1" in sentence and "cannot produce" in sentence
        assert "failed" not in sentence

    def test_the_summary_names_everything_and_says_retrying_will_not_help(self):
        gaps = {"T1": CapabilityGap("T1", "making bookings or reservations"),
                "T2": CapabilityGap("T2", "making bookings or reservations", "T1")}
        text = summarise(gaps, {"T1": "Book a flight"})
        assert "T1" in text and "T2" in text
        assert "Book a flight" in text
        assert "retrying" in text


# -------------------------------------------------------------- the run as a whole

def _plan(tasks, edges):
    return ExecutionPlan(plan_id="gate_test", user_goal="mixed goal",
                         tasks=tasks,
                         dependency_graph={"edges": [{"from": a, "to": b}
                                                     for a, b in edges]})


def _run(plan):
    scheduler, _ = build_system(plan, max_concurrent=3,
                                output_base_dir=tempfile.mkdtemp())
    registry = scheduler.executor.agent_selector.registry
    for agent_id in list(registry.agents):
        registry.agents[agent_id] = _StubFor(agent_id)
    return asyncio.run(scheduler.run()), scheduler


class _StubFor(BaseAgent):
    supported_tools = []

    def __init__(self, agent_id):
        self.agent_id = agent_id
        self.agent_name = agent_id
        from multi_agent_brain.runtime import build_agent_registry, build_tool_registry
        self.capabilities = _REAL_CAPS.get(agent_id, [])

    async def execute(self, context):
        return TaskResult(task_id=context.task_id, status="success",
                          output=f"{self.agent_id} did {context.task_id}",
                          agent_id=self.agent_id)


def _real_capabilities():
    from multi_agent_brain.runtime import build_agent_registry, build_tool_registry
    return {a.agent_id: list(a.capabilities)
            for a in build_agent_registry(build_tool_registry()).get_all()}


_REAL_CAPS = _real_capabilities()


class TestTheUserAlwaysGetsAnAnswer:
    """The whole point: doable work is done, the rest is named, nothing is silent."""

    def test_the_possible_tasks_still_run(self):
        plan = _plan([
            TaskExecutionDetail(task_id="T1", agent_type="research_agent",
                                description="Research UK inflation",
                                required_capabilities=["web_research"]),
            TaskExecutionDetail(task_id="T2", agent_type="reasoning_agent",
                                description="Book a flight to London"),
        ], [])
        result, _ = _run(plan)
        assert result.completed_tasks == ["T1"]
        assert result.unsupported_tasks == ["T2"]
        assert result.status == "partial_success"

    def test_a_dependent_of_an_impossible_task_is_unsupported_not_blocked(self):
        plan = _plan([
            TaskExecutionDetail(task_id="T1", agent_type="reasoning_agent",
                                description="Book a flight to London"),
            TaskExecutionDetail(task_id="T2", agent_type="writing_agent",
                                description="Summarise the trip",
                                dependencies=["T1"]),
        ], [("T1", "T2")])
        result, scheduler = _run(plan)
        assert set(result.unsupported_tasks) == {"T1", "T2"}
        assert result.blocked_tasks == []
        assert scheduler.capability_gaps["T2"].caused_by == "T1"

    def test_the_answer_says_what_could_not_be_done(self):
        plan = _plan([
            TaskExecutionDetail(task_id="T1", agent_type="research_agent",
                                description="Research UK inflation",
                                required_capabilities=["web_research"]),
            TaskExecutionDetail(task_id="T2", agent_type="reasoning_agent",
                                description="Send an email to the team"),
        ], [])
        result, _ = _run(plan)
        answer = result.final_output or ""
        assert "could not do" in answer
        assert "T2" in answer
        assert "sending email" in answer

    def test_a_wholly_impossible_plan_is_unsupported_not_failed(self):
        """Calling it "failed" would invite a retry that cannot work."""
        plan = _plan([
            TaskExecutionDetail(task_id="T1", agent_type="reasoning_agent",
                                description="Book a flight to London"),
            TaskExecutionDetail(task_id="T2", agent_type="reasoning_agent",
                                description="Buy the tickets"),
        ], [])
        result, _ = _run(plan)
        assert result.status == "unsupported"
        assert result.failed_tasks == []
        assert set(result.unsupported_tasks) == {"T1", "T2"}
        assert result.final_output, "the user is given something either way"

    def test_an_impossible_task_is_never_attempted(self):
        """No agent runs it, so no retries and no timeout are spent on it."""
        attempts = []

        plan = _plan([
            TaskExecutionDetail(task_id="T1", agent_type="reasoning_agent",
                                description="Book a flight to London",
                                max_retries=3),
        ], [])
        scheduler, _ = build_system(plan, max_concurrent=2,
                                    output_base_dir=tempfile.mkdtemp())

        class Counting(_StubFor):
            async def execute(self, context):
                attempts.append(context.task_id)
                return await super().execute(context)

        registry = scheduler.executor.agent_selector.registry
        for agent_id in list(registry.agents):
            registry.agents[agent_id] = Counting(agent_id)

        result = asyncio.run(scheduler.run())
        assert attempts == []
        assert result.unsupported_tasks == ["T1"]

    def test_the_run_records_a_result_for_a_task_that_never_ran(self):
        """A task the user asked for must appear somewhere, or the run
        quietly answers a smaller question."""
        plan = _plan([
            TaskExecutionDetail(task_id="T1", agent_type="reasoning_agent",
                                description="Book a flight to London"),
        ], [])
        result, _ = _run(plan)
        stored = result.task_results["T1"]
        assert stored.status == "unsupported"
        assert "cannot do" in (stored.error or "")

    def test_an_ordinary_plan_is_untouched(self):
        plan = _plan([
            TaskExecutionDetail(task_id="T1", agent_type="research_agent",
                                description="Research UK inflation",
                                required_capabilities=["web_research"]),
            TaskExecutionDetail(task_id="T2", agent_type="writing_agent",
                                description="Write up the findings",
                                required_capabilities=["writing"],
                                dependencies=["T1"]),
        ], [("T1", "T2")])
        result, _ = _run(plan)
        assert result.status == "completed"
        assert result.unsupported_tasks == []
        assert result.capability_gaps == []
        assert "could not do" not in (result.final_output or "")
