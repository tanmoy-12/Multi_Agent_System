"""The brain: one planning call, a deterministic doctor, and a fallback.

The run that prompted this rewrite is pinned here as data, not read from disk:
the goal "Write a code to explain object oriented principles in python & also
write a documentation explaining each content & generate a pdf" produced a
plan that sent the code to the writer and the documentation to the coder, ran
the writer before it had anything to write about, and split one document over
two writing tasks. Every one of those is asserted away below.
"""

from __future__ import annotations

import json

import pytest

from multi_agent_brain.planning import deliverable
from multi_agent_brain.planning.deliverable import (CODE, DOCUMENT, classify,
                                                    classify_goal, clauses,
                                                    deliverable_phrase,
                                                    is_save_only, mentions_file)
from multi_agent_brain.planning.heuristic_planner import plan_from_goal
from multi_agent_brain.planning.plan_doctor import doctor
from multi_agent_brain.planning.planner import (AGENT_CATALOGUE, AGENT_NAMES,
                                                MAX_TASKS, PLAN_SCHEMA,
                                                DraftPlan, DraftTask,
                                                LLMPlanner, build_prompt,
                                                parse_plan)

OOP_GOAL = ("Write a code to explain object oriented principles in python & "
            "also write a documentation explaining each content & generate a "
            "pdf")

#: The plan the old brain produced for OOP_GOAL, exactly as it was saved.
OOP_BAD_PLAN = [
    ("T1", "writing_agent",
     "Generate code explaining object-oriented principles in Python", []),
    ("T2", "coding_agent", "Generate documentation for the Python code",
     ["T1"]),
    ("T3", "writing_agent", "Generate a PDF from the documentation",
     ["T2", "T1"]),
]


def _draft(rows):
    return DraftPlan(tasks=[DraftTask(id=i, agent=a, instruction=d,
                                      depends_on=list(deps))
                            for i, a, d, deps in rows])


def _shape(plan):
    return [(t.id, t.agent, t.depends_on) for t in plan.tasks]


# ---------------------------------------------------------------------------
# reading what a task produces
# ---------------------------------------------------------------------------


class TestWhatATaskProduces:

    @pytest.mark.parametrize("instruction,expected", [
        # The two sentences the old brain could not tell apart.
        ("Generate code explaining object-oriented principles in Python", CODE),
        ("Generate documentation for the Python code", DOCUMENT),
        ("Write a Python program that simulates a bank account", CODE),
        ("Create a Python implementation of an LRU cache with unit tests", CODE),
        ("Write a Python script file that renames files", CODE),
        ("Write documentation explaining how the program from T1 works", DOCUMENT),
        ("Write a report on solid-state batteries and save it as a PDF", DOCUMENT),
        ("Write a blog post about the benefits of remote work", DOCUMENT),
        ("Write an email to my team announcing the deadline", DOCUMENT),
        ("Produce a professionally formatted PDF report with citations", DOCUMENT),
        ("Implement a function that reverses a linked list", CODE),
    ])
    def test_the_deliverable_is_read_from_the_grammar(self, instruction,
                                                      expected):
        assert classify(instruction) == expected

    @pytest.mark.parametrize("instruction", [
        "Explain the difference between TCP and UDP",
        "Find the latest developments in AI regulation",
        "Should a startup use PostgreSQL or MongoDB?",
        "Compare React and Vue",
        "",
    ])
    def test_no_deliverable_means_no_opinion(self, instruction):
        # The doctor only acts on a confident reading, so "I don't know" must
        # be the answer here rather than a guess.
        assert classify(instruction) is None

    def test_the_phrase_stops_at_the_first_modifier(self):
        assert deliverable_phrase(
            "Generate documentation for the Python code") == "documentation"
        assert deliverable_phrase(
            "Generate code explaining object-oriented principles") == "code"

    @pytest.mark.parametrize("instruction,expected", [
        ("Generate a PDF from the documentation", True),
        ("Convert the report to a Word document", True),
        ("Save the document as a PDF", True),
        ("Export the findings to Excel", True),
        ("Write a report on batteries and save it as a PDF", False),
        ("Generate a PDF report on solid-state batteries", False),
        ("Write documentation for the code", False),
    ])
    def test_a_save_only_task_is_recognised(self, instruction, expected):
        assert is_save_only(instruction) is expected

    def test_a_goal_is_read_clause_by_clause(self):
        assert clauses(OOP_GOAL) == [
            "Write a code to explain object oriented principles in python",
            "write a documentation explaining each content",
            "generate a pdf"]
        assert classify_goal(OOP_GOAL) == (True, True)

    @pytest.mark.parametrize("text,expected", [
        ("Analyse sales.csv", True),
        ("Summarise the uploaded contract", True),
        ("Read report.pdf and list the risks", True),
        ("Write a blog post about remote work", False),
        ("Summarise what the ollama/ollama GitHub repository does", False),
    ])
    def test_naming_a_file(self, text, expected):
        assert mentions_file(text) is expected


# ---------------------------------------------------------------------------
# the plan doctor
# ---------------------------------------------------------------------------


class TestTheDoctorOnTheRunThatFailed:

    def test_the_oop_plan_becomes_code_then_one_document(self):
        plan = doctor(_draft(OOP_BAD_PLAN), OOP_GOAL)
        assert _shape(plan) == [("T1", "coding_agent", []),
                                ("T2", "writing_agent", ["T1"])]

    def test_the_document_is_saved_as_the_pdf_that_was_asked_for(self):
        plan = doctor(_draft(OOP_BAD_PLAN), OOP_GOAL)
        assert plan.tasks[-1].exports == ["pdf"]

    def test_every_change_is_explained(self):
        plan = doctor(_draft(OOP_BAD_PLAN), OOP_GOAL)
        joined = " ".join(plan.notes)
        assert "produces code" in joined
        assert "produces a document" in joined
        assert "merged" in joined
        assert plan.source.endswith("+doctor")

    def test_a_correct_plan_is_left_alone(self):
        good = _draft([
            ("T1", "coding_agent", "Write a Python program demonstrating "
                                   "encapsulation, inheritance and "
                                   "polymorphism", []),
            ("T2", "writing_agent", "Write documentation explaining the "
                                    "program from T1. Save it as a PDF.",
             ["T1"])])
        plan = doctor(good, OOP_GOAL)
        assert _shape(plan) == [("T1", "coding_agent", []),
                                ("T2", "writing_agent", ["T1"])]
        assert plan.tasks[-1].exports == ["pdf"]


class TestTheDoctorsRepairs:

    def test_an_unknown_agent_name_is_mapped(self):
        plan = doctor(_draft([("T1", "Coder", "Write a Python script that "
                                              "sorts a list", [])]), "x")
        assert plan.tasks[0].agent == "coding_agent"

    def test_an_alias_is_understood(self):
        plan = doctor(_draft([("T1", "writer", "Write a blog post about "
                                               "tea", [])]), "x")
        assert plan.tasks[0].agent == "writing_agent"

    def test_no_agent_at_all_is_guessed_from_the_task(self):
        plan = doctor(_draft([("T1", "", "Find the latest news on fusion "
                                         "power", [])]), "x")
        assert plan.tasks[0].agent == "research_agent"

    def test_a_reader_with_no_file_is_reassigned(self):
        plan = doctor(_draft([("T1", "vision_agent", "Summarise what the "
                                                     "ollama/ollama GitHub "
                                                     "repository does", [])]),
                      "Summarise what the ollama/ollama GitHub repository "
                      "does")
        assert plan.tasks[0].agent == "research_agent"

    def test_a_reader_with_a_file_keeps_it(self):
        plan = doctor(_draft([("T1", "data_analysis_agent",
                               "Analyse the uploaded sales.csv", [])]),
                      "Analyse sales.csv", uploads=["uploads/sales.csv"])
        assert plan.tasks[0].agent == "data_analysis_agent"

    def test_a_missing_writer_is_added_when_a_file_is_asked_for(self):
        plan = doctor(_draft([("T1", "data_analysis_agent",
                               "Analyse data.xlsx and compute monthly totals",
                               [])]),
                      "Analyse data.xlsx, compute the monthly totals and give "
                      "me a summary report as a PDF",
                      uploads=["uploads/data.xlsx"])
        assert [t.agent for t in plan.tasks] == ["data_analysis_agent",
                                                 "writing_agent"]
        assert plan.tasks[1].depends_on == ["T1"]
        assert plan.tasks[1].exports == ["pdf"]

    def test_two_writing_tasks_in_a_chain_become_one(self):
        plan = doctor(_draft([
            ("T1", "vision_agent", "Extract text from the uploaded "
                                   "contract.pdf", []),
            ("T2", "writing_agent", "Write a summary of the contract from T1",
             ["T1"]),
            ("T3", "writing_agent", "List the key obligations from T2 in a "
                                    "Word document", ["T2"])]),
            "Summarise contract.pdf and list the key obligations in a Word "
            "document", uploads=["uploads/contract.pdf"])
        assert [t.agent for t in plan.tasks] == ["vision_agent",
                                                 "writing_agent"]
        assert "summary" in plan.tasks[1].instruction.lower()
        assert "obligations" in plan.tasks[1].instruction.lower()
        assert plan.tasks[1].exports == ["docx"]

    def test_a_tests_only_coding_task_joins_the_code_task(self):
        plan = doctor(_draft([
            ("T1", "coding_agent", "Write a Python implementation of an LRU "
                                   "cache", []),
            ("T2", "coding_agent", "Write unit tests for the LRU cache from "
                                   "T1", ["T1"])]),
            "Create an LRU cache with unit tests")
        assert [t.agent for t in plan.tasks] == ["coding_agent"]
        assert "unit tests" in plan.tasks[0].instruction

    def test_the_writer_goes_last_and_reads_every_result(self):
        plan = doctor(_draft([
            ("T1", "writing_agent", "Write a report on battery research. "
                                    "Save it as a PDF.", []),
            ("T2", "research_agent", "Find battery research news", []),
            ("T3", "reasoning_agent", "Compare the battery approaches",
             ["T2"])]),
            "Research batteries, compare them and give me a PDF report")
        assert [t.agent for t in plan.tasks] == [
            "research_agent", "reasoning_agent", "writing_agent"]
        assert plan.tasks[-1].depends_on == ["T1", "T2"]

    def test_nothing_depends_on_the_writer(self):
        plan = doctor(_draft([
            ("T1", "writing_agent", "Write a design document for a parser",
             []),
            ("T2", "coding_agent", "Write a Python parser", ["T1"])]),
            "Design and build a parser")
        coder = next(t for t in plan.tasks if t.agent == "coding_agent")
        assert coder.depends_on == []

    def test_self_and_unknown_dependencies_are_dropped(self):
        plan = doctor(_draft([("T1", "reasoning_agent", "Solve the puzzle",
                               ["T1", "T9"])]), "Solve the puzzle")
        assert plan.tasks[0].depends_on == []

    def test_ids_are_renumbered_in_order(self):
        plan = doctor(_draft([
            ("a", "research_agent", "Find news on fusion power", []),
            ("b", "writing_agent", "Write an article on fusion power news "
                                   "from a", ["a"])]), "x")
        assert [t.id for t in plan.tasks] == ["T1", "T2"]
        assert plan.tasks[1].depends_on == ["T1"]

    def test_the_plan_is_capped(self):
        rows = [(f"T{i}", "research_agent", f"Find fact number {i} about "
                                            f"something", [])
                for i in range(1, 10)]
        plan = doctor(_draft(rows), "find facts")
        assert len(plan.tasks) <= MAX_TASKS

    def test_the_writer_instruction_states_the_format(self):
        plan = doctor(_draft([
            ("T1", "research_agent", "Find news on fusion power", []),
            ("T2", "writing_agent", "Write an article on the fusion news "
                                    "from T1", ["T1"])]),
            "Research fusion news and give me a Word document")
        assert plan.tasks[-1].exports == ["docx"]
        assert "DOCX" in plan.tasks[-1].instruction


# ---------------------------------------------------------------------------
# the fallback planner
# ---------------------------------------------------------------------------

#: (goal, uploads, agents in order, export formats of the writing task)
BENCHMARK = [
    (OOP_GOAL, [], ["coding_agent", "writing_agent"], ["pdf"]),
    ("Research the latest developments in AI regulation in the EU and write "
     "a PDF report with citations", [],
     ["research_agent", "writing_agent"], ["pdf"]),
    ("Write a Python script that renames all files in a folder by their "
     "modification date", [], ["coding_agent"], None),
    ("Explain the difference between TCP and UDP", [], ["writing_agent"], []),
    ("Analyse the uploaded sales.csv, find the top 5 products by revenue and "
     "draw a chart", ["uploads/sales.csv"], ["data_analysis_agent"], None),
    ("Summarise the uploaded contract.pdf and list the key obligations in a "
     "Word document", ["uploads/contract.pdf"],
     ["vision_agent", "writing_agent"], ["docx"]),
    ("Compare React, Vue and Angular for a new enterprise project and "
     "recommend one", [], ["reasoning_agent"], None),
    ("Write a blog post about the benefits of remote work", [],
     ["writing_agent"], []),
    ("Create a Python implementation of an LRU cache with unit tests and "
     "document it in a markdown file", [],
     ["coding_agent", "writing_agent"], ["md"]),
    ("Write an email to my team announcing that the project deadline has "
     "moved to Friday", [], ["writing_agent"], []),
    ("Analyse data.xlsx, compute the monthly totals and give me a summary "
     "report as a PDF", ["uploads/data.xlsx"],
     ["data_analysis_agent", "writing_agent"], ["pdf"]),
    ("Summarise what the ollama/ollama GitHub repository does", [],
     ["research_agent"], None),
    ("A train leaves at 3pm at 60 km/h and another leaves the same station at "
     "4pm at 80 km/h. When does the second train catch up?", [],
     ["reasoning_agent"], None),
]


class TestTheFallbackPlanner:

    @pytest.mark.parametrize("goal,uploads,agents,exports", BENCHMARK,
                             ids=[g[:40] for g, *_ in BENCHMARK])
    def test_it_plans_real_requests_without_a_model(self, goal, uploads,
                                                    agents, exports):
        plan = doctor(plan_from_goal(goal, uploads), goal, uploads)
        assert [t.agent for t in plan.tasks] == agents
        writers = [t for t in plan.tasks if t.agent == "writing_agent"]
        if exports is not None:
            assert writers and writers[-1].exports == exports
        # the writer, when there is one, reads everything before it
        if writers and len(plan.tasks) > 1:
            assert writers[-1].depends_on == [t.id for t in plan.tasks[:-1]]

    def test_it_says_where_the_plan_came_from(self):
        assert plan_from_goal("Write a poem about rain").source == "heuristic"


# ---------------------------------------------------------------------------
# the planning call
# ---------------------------------------------------------------------------


class TestThePlanningCall:

    def test_the_schema_constrains_the_agent_to_the_six(self):
        agent = PLAN_SCHEMA["properties"]["tasks"]["items"]["properties"][
            "agent"]
        assert agent["enum"] == AGENT_NAMES
        assert set(AGENT_NAMES) == {"coding_agent", "writing_agent",
                                    "research_agent", "reasoning_agent",
                                    "data_analysis_agent", "vision_agent"}

    def test_the_catalogue_names_every_registered_agent(self):
        from multi_agent_brain.agents.capabilities import AGENT_IDS
        assert set(AGENT_CATALOGUE) == set(AGENT_IDS)

    def test_every_agent_says_what_it_is_not_for(self):
        for entry in AGENT_CATALOGUE.values():
            assert entry["not_for"].strip()

    def test_the_prompt_carries_the_rules_that_were_broken(self):
        prompt = build_prompt(OOP_GOAL)
        assert "Code goes to coding_agent, even when the code is meant to " \
               "explain or teach something" in prompt
        assert "Never add a separate task to convert" in prompt
        assert OOP_GOAL in prompt

    def test_uploads_are_named_to_the_planner(self):
        assert "sales.csv" in build_prompt("analyse it",
                                           ["C:/x/uploads/sales.csv"])
        assert "has not uploaded any files" in build_prompt("x")

    def test_a_reply_is_parsed(self):
        plan = parse_plan(json.dumps({"tasks": [
            {"id": "T1", "agent": "coding_agent", "instruction": "Write code",
             "depends_on": []},
            {"id": "T2", "agent": "writing_agent", "instruction": "Document it",
             "depends_on": ["T1"]}]}))
        assert [(t.id, t.agent, t.depends_on) for t in plan.tasks] == [
            ("T1", "coding_agent", []), ("T2", "writing_agent", ["T1"])]

    @pytest.mark.parametrize("raw", [
        # the shapes small models drift into
        '[{"id": "T1", "agent": "coding_agent", "instruction": "Write code"}]',
        '{"tasks": [{"task_id": "T1", "agent_type": "coding_agent", '
        '"description": "Write code", "dependencies": "none"}]}',
        '```json\n{"tasks": [{"agent": "coding_agent", '
        '"instruction": "Write code", "depends_on": []}]}\n```',
    ])
    def test_a_reply_in_a_slightly_wrong_shape_is_still_read(self, raw):
        plan = parse_plan(raw)
        assert plan is not None
        assert plan.tasks[0].agent == "coding_agent"
        assert plan.tasks[0].instruction == "Write code"

    @pytest.mark.parametrize("raw", ["", "not json", '{"tasks": []}',
                                     '{"tasks": [{"agent": "x"}]}'])
    def test_an_unusable_reply_is_none(self, raw):
        assert parse_plan(raw) is None

    @pytest.mark.asyncio
    async def test_the_schema_is_sent_to_the_model(self):
        class Client:
            model = "stub"
            calls = []

            async def generate(self, prompt, **kwargs):
                self.calls.append(kwargs)
                return json.dumps({"tasks": [
                    {"id": "T1", "agent": "reasoning_agent",
                     "instruction": "Solve it", "depends_on": []}]})

        client = Client()
        plan = await LLMPlanner(client).plan("Solve 2+2")
        assert plan.tasks[0].agent == "reasoning_agent"
        assert client.calls[0]["json_schema"] is PLAN_SCHEMA

    @pytest.mark.asyncio
    async def test_a_dead_model_gives_none_not_an_exception(self):
        class Dead:
            model = "dead"

            async def generate(self, prompt, **kwargs):
                raise ConnectionError("no ollama")

        assert await LLMPlanner(Dead()).plan("anything") is None


# ---------------------------------------------------------------------------
# the brain, whole
# ---------------------------------------------------------------------------


class _ScriptedClient:
    """Answers the planning call with a fixed plan."""

    model = "scripted"

    def __init__(self, tasks):
        self.reply = json.dumps({"tasks": tasks})

    async def generate(self, prompt, **kwargs):
        return self.reply


def _brain(client):
    from multi_agent_brain.main import AgentBrain
    from multi_agent_brain.understanding import RequestUnderstanding

    # Understanding is off here: these tests are about planning, and a goal
    # with "it" in it would otherwise make a real model call to restate it.
    # tests/test_understanding.py covers that step with its own scripted model.
    brain = AgentBrain(on_progress=lambda *a: None,
                       understanding=RequestUnderstanding(mode="off"))
    brain.llm_planner = LLMPlanner(client)
    return brain


class TestTheBrain:

    @pytest.mark.asyncio
    async def test_the_oop_request_is_planned_correctly_even_from_a_bad_reply(
            self):
        # The model repeats the old brain's mistakes; the plan that reaches
        # the scheduler must not.
        client = _ScriptedClient([
            {"id": i, "agent": a, "instruction": d, "depends_on": deps}
            for i, a, d, deps in OOP_BAD_PLAN])
        plan = await _brain(client).plan(OOP_GOAL)
        assert [(t.task_id, t.agent_type, t.dependencies) for t in plan.tasks] \
            == [("T1", "coding_agent", []), ("T2", "writing_agent", ["T1"])]

    @pytest.mark.asyncio
    async def test_only_the_final_writer_runs_regardless(self):
        client = _ScriptedClient([
            {"id": i, "agent": a, "instruction": d, "depends_on": deps}
            for i, a, d, deps in OOP_BAD_PLAN])
        plan = await _brain(client).plan(OOP_GOAL)
        assert [t.always_run for t in plan.tasks] == [False, True]

    @pytest.mark.asyncio
    async def test_the_format_reaches_the_writing_agent_as_data(self):
        client = _ScriptedClient([
            {"id": i, "agent": a, "instruction": d, "depends_on": deps}
            for i, a, d, deps in OOP_BAD_PLAN])
        plan = await _brain(client).plan(OOP_GOAL)
        assert plan.tasks[-1].input_schema == {"export_format": ["pdf"]}
        assert "document_export" in plan.tasks[-1].required_tools

    @pytest.mark.asyncio
    async def test_capabilities_come_from_the_agent_not_the_model(self):
        client = _ScriptedClient([
            {"id": i, "agent": a, "instruction": d, "depends_on": deps}
            for i, a, d, deps in OOP_BAD_PLAN])
        plan = await _brain(client).plan(OOP_GOAL)
        assert plan.tasks[0].required_capabilities == ["code_generation"]
        assert plan.tasks[1].required_capabilities == ["writing"]

    @pytest.mark.asyncio
    async def test_stages_follow_the_dependencies(self):
        client = _ScriptedClient([
            {"id": i, "agent": a, "instruction": d, "depends_on": deps}
            for i, a, d, deps in OOP_BAD_PLAN])
        plan = await _brain(client).plan(OOP_GOAL)
        assert [s.tasks for s in plan.execution_stages] == [["T1"], ["T2"]]

    @pytest.mark.asyncio
    async def test_a_dead_model_still_produces_a_plan(self):
        class Dead:
            model = "dead"

            async def generate(self, prompt, **kwargs):
                raise ConnectionError("no ollama")

        brain = _brain(Dead())
        plan = await brain.plan(OOP_GOAL)
        assert [t.agent_type for t in plan.tasks] == ["coding_agent",
                                                      "writing_agent"]
        assert brain.last_plan_source.startswith("heuristic")

    @pytest.mark.asyncio
    async def test_the_plan_records_how_it_was_made(self):
        client = _ScriptedClient([
            {"id": i, "agent": a, "instruction": d, "depends_on": deps}
            for i, a, d, deps in OOP_BAD_PLAN])
        plan = await _brain(client).plan(OOP_GOAL)
        assert plan.dependency_graph["planner"] == "model+doctor"
        assert plan.dependency_graph["notes"]

    @pytest.mark.asyncio
    async def test_the_scheduler_routes_the_plan_as_planned(self):
        from multi_agent_brain.runtime import build_agent_registry
        from multi_agent_brain.scheduler.agent_selector import AgentSelector
        from multi_agent_brain.tools import build_tool_registry

        client = _ScriptedClient([
            {"id": i, "agent": a, "instruction": d, "depends_on": deps}
            for i, a, d, deps in OOP_BAD_PLAN])
        plan = await _brain(client).plan(OOP_GOAL)
        tools = build_tool_registry()
        selector = AgentSelector(build_agent_registry(tools), tools)
        routed = [selector.select_agent(t).agent_id for t in plan.tasks]
        assert routed == ["coding_agent", "writing_agent"]

    @pytest.mark.asyncio
    async def test_no_capability_gap_is_invented(self):
        # An email or a blog post must not be flagged as "outside this
        # system's capabilities".
        from multi_agent_brain.planning.capability_gate import CapabilityGate
        from multi_agent_brain.runtime import build_agent_registry
        from multi_agent_brain.tools import build_tool_registry

        agents = list(build_agent_registry(build_tool_registry()).get_all())
        gate = CapabilityGate(agents)
        for goal, uploads, *_ in BENCHMARK:
            draft = doctor(plan_from_goal(goal, uploads), goal, uploads)
            client = _ScriptedClient([
                {"id": t.id, "agent": t.agent, "instruction": t.instruction,
                 "depends_on": t.depends_on} for t in draft.tasks])
            plan = await _brain(client).plan(goal, uploads=uploads)
            gaps = gate.assess_plan(list(plan.tasks),
                                    dependents_of=lambda _: [])
            assert not gaps, (goal, gaps)


class TestCodeThatProducesAFileStaysCode:
    """The scheduler sends a task asking for a file to the writer -- but a
    program that *generates* a PDF is a program, and the writer would hand over
    a document about invoices instead of the code that makes them."""

    @pytest.mark.parametrize("description", [
        "Write a Python script that generates a PDF invoice from line items",
        "Write a Python program that converts CSV files to Excel workbooks",
        "Implement a function that exports a report to Word",
    ])
    def test_the_scheduler_keeps_it_on_the_coder(self, description):
        from multi_agent_brain.models.execution_plan import TaskExecutionDetail
        from multi_agent_brain.runtime import build_agent_registry
        from multi_agent_brain.scheduler.agent_selector import AgentSelector
        from multi_agent_brain.tools import build_tool_registry

        tools = build_tool_registry(include_mcp=False)
        selector = AgentSelector(build_agent_registry(tools), tools)
        task = TaskExecutionDetail(task_id="T1", description=description,
                                   agent_type="coding_agent",
                                   required_capabilities=["code_generation"])
        assert selector.select_agent(task).agent_id == "coding_agent"

    def test_a_real_report_task_is_still_sent_to_the_writer(self):
        from multi_agent_brain.models.execution_plan import TaskExecutionDetail
        from multi_agent_brain.runtime import build_agent_registry
        from multi_agent_brain.scheduler.agent_selector import AgentSelector
        from multi_agent_brain.tools import build_tool_registry

        tools = build_tool_registry(include_mcp=False)
        selector = AgentSelector(build_agent_registry(tools), tools)
        task = TaskExecutionDetail(
            task_id="T1", agent_type="research_agent",
            description="Generate a professionally formatted PDF report with "
                        "citations")
        assert selector.select_agent(task).agent_id == "writing_agent"

    def test_the_doctor_does_not_move_it_either(self):
        plan = doctor(_draft([("T1", "coding_agent",
                               "Write a Python script that generates a PDF "
                               "invoice from line items", [])]),
                      "Write a Python script that generates a PDF invoice")
        # The goal names a PDF, but the deliverable is the script; a writer
        # is only added when the goal asks for a document.
        assert plan.tasks[0].agent == "coding_agent"

    def test_the_fallback_planner_does_not_add_a_writer_either(self):
        goal = "Write a Python script that generates a PDF invoice"
        plan = doctor(plan_from_goal(goal), goal)
        assert [t.agent for t in plan.tasks] == ["coding_agent"]

    def test_a_pdf_asked_for_as_a_document_still_gets_one(self):
        from multi_agent_brain.planning.deliverable import document_formats
        assert document_formats(OOP_GOAL) == ["pdf"]
        assert document_formats(
            "Write a Python script that generates a PDF invoice") == []
        assert document_formats("Explain TCP and UDP and save it as a Word "
                                "document") == ["docx"]


class TestTheCoderFallsBackWhenItStalls:
    """On this CPU-only machine a stalled call, not an error, is the symptom
    of memory pressure: the 7B coder took 480 s on a call it does in 65 s
    warm. The next call goes to the light coder instead of stalling again."""

    class _Model:
        def __init__(self, model, behaviour):
            self.model = model
            self.behaviour = behaviour
            self.calls = 0

        async def generate(self, prompt):
            self.calls += 1
            if isinstance(self.behaviour, Exception):
                raise self.behaviour
            return self.behaviour

    def test_a_timeout_switches_to_the_fallback_and_stays_there(self):
        import asyncio

        import httpx

        from multi_agent_brain.llm.ollama import FallbackLLMProvider

        primary = self._Model("big", httpx.ReadTimeout("slow"))
        light = self._Model("small", "code")
        provider = FallbackLLMProvider(primary, light, hold_seconds=600)
        assert asyncio.run(provider.generate("x")) == "code"
        assert provider.model == "small"
        assert asyncio.run(provider.generate("y")) == "code"
        assert primary.calls == 1          # not asked again while held
        assert light.calls == 2

    def test_a_healthy_primary_is_used(self):
        import asyncio

        from multi_agent_brain.llm.ollama import FallbackLLMProvider

        primary = self._Model("big", "good code")
        light = self._Model("small", "other")
        provider = FallbackLLMProvider(primary, light)
        assert asyncio.run(provider.generate("x")) == "good code"
        assert provider.model == "big" and light.calls == 0

    def test_a_real_error_is_not_hidden_by_the_fallback(self):
        import asyncio

        from multi_agent_brain.llm.ollama import FallbackLLMProvider

        provider = FallbackLLMProvider(self._Model("big", ValueError("bad")),
                                       self._Model("small", "code"))
        with pytest.raises(ValueError):
            asyncio.run(provider.generate("x"))

    def test_the_coding_agent_is_built_with_it(self):
        from multi_agent_brain.agents.coding.coding_agent import CodingAgent
        from multi_agent_brain.config import settings
        from multi_agent_brain.llm.ollama import FallbackLLMProvider

        agent = CodingAgent()
        if settings.CODING_FALLBACK_MODEL and \
                settings.CODING_FALLBACK_MODEL != settings.CODING_LLM_MODEL:
            assert isinstance(agent.llm, FallbackLLMProvider)
            assert agent.llm.fallback.model == settings.CODING_FALLBACK_MODEL

    def test_the_task_budget_leaves_room_for_the_fallback(self):
        from multi_agent_brain.config import settings
        from multi_agent_brain.planning.agent_selector import timeout_for

        assert timeout_for("coding_agent") >= (
            settings.CODING_LLM_TIMEOUT + 480)
