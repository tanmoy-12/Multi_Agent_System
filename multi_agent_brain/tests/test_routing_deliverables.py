"""Who gets a task whose answer is a file.

A five-task run once finished "done" in 1299 seconds and produced no PDF. The
request ended "generate a professionally formatted PDF report with citations";
every task went to the research agent, and the last one read that instruction
as a research question and answered it:

    No, the evidence does not support generating a professionally formatted
    PDF report with citations.

Nothing failed. No task was blocked. The scheduler was satisfied, and the
person got a wall of `report.md` and `result.json` files instead of the one
thing they asked for. These tests pin down each link in that chain.
"""

import json

import pytest

from multi_agent_brain.agents.capabilities import agents_that_write_documents
from multi_agent_brain.agents.deliverables import (asks_for_a_file,
                                                   formats_in_text,
                                                   formats_wanted)
from multi_agent_brain.agents.writing.composer import _title_from
from multi_agent_brain.models.task import Task
from multi_agent_brain.planning.agent_selector import AgentSelector, tools_for

GOAL = ("Research the latest breakthroughs in Artificial Intelligence, analyze "
        "15 credible sources, compare competing technologies, identify research "
        "gaps, and generate a professionally formatted PDF report with citations.")


def task(description, capabilities, *, task_id="T", objective="",
         inputs=None, expected_output="", tools=None):
    return Task(task_id=task_id, description=description, objective=objective,
                inputs=list(inputs or []), expected_output=expected_output,
                required_capabilities=list(capabilities),
                required_tools=list(tools or []), priority="high")


# ------------------------------------------------------- reading the request

class TestReadingTheRequest:
    def test_the_task_that_lost_the_run_is_read_as_a_file_request(self):
        assert formats_in_text(
            "Generate a professionally formatted PDF report with citations.") == ["pdf"]

    @pytest.mark.parametrize("text,expected", [
        ("Save the summary as a Word document", ["docx"]),
        ("Export the figures to excel", ["xlsx"]),
        ("Produce a markdown file of the findings", ["md"]),
        ("Write the notes out as a text file", ["txt"]),
    ])
    def test_the_other_four_formats_are_read_too(self, text, expected):
        assert formats_wanted(text) == expected

    @pytest.mark.parametrize("text", [
        "Summarise the PDF the user uploaded",
        "Read the attached spreadsheet and pull out the totals",
        "Compare competing technologies in AI",
    ])
    def test_a_task_that_consumes_a_file_is_not_asking_for_one(self, text):
        assert not asks_for_a_file(text)


# -------------------------------------------------------- planning-time route

class TestThePlannerRoutesTheDeliverable:
    @pytest.fixture
    def selector(self):
        return AgentSelector()

    def test_the_pdf_task_goes_to_an_agent_that_can_write_a_pdf(self, selector):
        chosen = selector.select_agent(
            task("Generate a professionally formatted PDF report with citations.",
                 ["document_generation", "citation"],
                 expected_output="A professionally formatted PDF report."),
            GOAL)
        assert chosen in agents_that_write_documents()

    def test_what_a_task_consumes_does_not_decide_who_runs_it(self, selector):
        """The exact regression.

        T5's inputs listed "Research gaps identified in the AI field" -- a
        description of what T4 produced. Scored as though it described T5, the
        word "Research" put the research agent at 3.50 against the writing
        agent's 3.25, and the research agent answered the instruction instead
        of carrying it out.
        """
        chosen = selector.select_agent(
            task("Generate a professionally formatted PDF report with citations.",
                 ["document_generation", "citation"],
                 inputs=["Key insights and analysis from 15 credible sources",
                         "Comparison of competing technologies",
                         "Research gaps identified in the AI field"],
                 expected_output="A professionally formatted PDF report with citations."),
            GOAL)
        assert chosen == "writing_agent"

    def test_an_input_full_of_code_does_not_make_it_a_coding_task(self, selector):
        chosen = selector.select_agent(
            task("Write up how the cache behaves under load.", ["writing"],
                 inputs=["The Python program implementing the LRU cache"],
                 expected_output="A short write-up."),
            "Write an LRU cache and document it")
        assert chosen == "writing_agent"

    @pytest.mark.parametrize("description,capabilities,expected", [
        ("Research the latest AI breakthroughs", ["web_search", "citation"],
         "research_agent"),
        ("Summarise the attached PDF", ["document_summarization"], "vision_agent"),
        ("Write a Python program for an LRU cache", ["code_generation", "python"],
         "coding_agent"),
        ("Analyse orders.csv and compute the average order value",
         ["tabular_analysis", "descriptive_statistics"], "data_analysis_agent"),
    ])
    def test_work_that_is_not_a_document_still_routes_where_it_did(
            self, selector, description, capabilities, expected):
        """The deliverable rule must not swallow everything else."""
        assert selector.select_agent(task(description, capabilities)) == expected

    def test_a_research_task_is_not_hijacked_by_the_goals_pdf(self, selector):
        """The goal ends "generate a PDF". Every task in the plan sees that

        text, and it must not turn each of them into a document task."""
        chosen = selector.select_agent(
            task("Retrieve and read 15 credible sources on the latest "
                 "breakthroughs in AI.",
                 ["web_search", "academic_search", "citation"]),
            GOAL)
        assert chosen == "research_agent"


# ------------------------------------------------------------- the tool grant

class TestTheToolArrives:
    def test_the_exporter_is_granted_to_a_task_that_needs_it(self):
        """The decomposer asked for python_executor and file_writer for a task

        whose whole description was "Generate a professionally formatted PDF
        report" -- neither of which can write a PDF."""
        granted = tools_for(
            "writing_agent",
            task("Generate a professionally formatted PDF report with citations.",
                 ["document_generation"], tools=["python_executor", "file_writer"]),
            GOAL)
        assert "document_export" in granted

    def test_nothing_the_plan_asked_for_is_taken_away(self):
        granted = tools_for(
            "writing_agent",
            task("Save it as a PDF", ["document_generation"],
                 tools=["file_writer"]), "")
        assert "file_writer" in granted

    @pytest.mark.parametrize("description", [
        "Save the report as a PDF",
        "Produce a Word document",
        "Export the table to excel",
        "Write it out as a markdown file",
        "Give me a text file of the results",
    ])
    def test_every_format_grants_the_exporter(self, description):
        """The old pattern listed pdf/docx/html and silently missed every

        request for a spreadsheet."""
        granted = tools_for("writing_agent",
                            task(description, ["document_generation"]), "")
        assert "document_export" in granted

    def test_an_agent_that_cannot_export_is_not_given_the_tool(self):
        granted = tools_for("research_agent",
                            task("Find the PDF specification", ["web_search"]), "")
        assert "document_export" not in granted


# ------------------------------------------------------- scheduler-time route

class TestTheSchedulerCatchesWhatThePlanGotWrong:
    @pytest.fixture
    def selector(self):
        from multi_agent_brain.runtime import build_agent_registry
        from multi_agent_brain.scheduler.agent_selector import AgentSelector as Sched
        from multi_agent_brain.tools import build_tool_registry
        tools = build_tool_registry()
        return Sched(build_agent_registry(tools), tools)

    def detail(self, **kwargs):
        from multi_agent_brain.models.execution_plan import TaskExecutionDetail
        base = {"task_id": "T5", "description": "x", "agent_type": "research_agent",
                "dependencies": [], "outputs": [], "required_capabilities": [],
                "required_tools": [], "priority": "high"}
        base.update(kwargs)
        return TaskExecutionDetail(**base)

    def test_a_plan_naming_the_wrong_agent_is_corrected(self, selector):
        """A saved plan, or one written before this rule existed, still arrives

        with agent_type set. Honouring it loses the file."""
        chosen = selector.select_agent(self.detail(
            description="Generate a professionally formatted PDF report with citations.",
            agent_type="research_agent",
            required_capabilities=["document_generation", "citation"],
            required_tools=["python_executor", "file_writer"]))
        assert chosen is not None
        assert chosen.agent_id in agents_that_write_documents()

    def test_a_research_task_on_the_same_plan_is_left_alone(self, selector):
        chosen = selector.select_agent(self.detail(
            task_id="T1",
            description="Retrieve and read 15 credible sources on AI breakthroughs.",
            agent_type="research_agent",
            required_capabilities=["web_search", "citation"],
            required_tools=["web_search"]))
        assert chosen is not None and chosen.agent_id == "research_agent"

    def test_a_task_already_on_the_writing_agent_is_not_moved(self, selector):
        chosen = selector.select_agent(self.detail(
            description="Save the summary as a PDF", agent_type="writing_agent",
            required_capabilities=["report_generation"]))
        assert chosen is not None and chosen.agent_id == "writing_agent"


# --------------------------------------------------------------- the document

class TestTheDocumentItself:
    def test_a_long_request_does_not_become_the_title(self):
        """The heading was the whole goal clipped at 160 characters, so the PDF

        opened with a paragraph broken off mid-sentence where a title goes."""
        title = _title_from(GOAL)
        assert title == "Research the latest breakthroughs in Artificial Intelligence"
        assert len(title) <= 90
        assert not title.endswith("…")

    def test_a_short_request_is_its_own_title(self):
        assert _title_from("Summarise the quarterly sales") == \
            "Summarise the quarterly sales"

    def test_an_empty_request_still_has_a_title(self):
        assert _title_from("") == "Report"

    @pytest.mark.asyncio
    async def test_the_pdf_keeps_the_characters_the_text_had(self, tmp_path):
        """PyMuPDF's built-in fonts are Latin-1, and anything outside that set

        was rendered as a middle dot -- not dropped, not flagged. Research prose
        is full of curly quotes and dashes, so a cited report came out as
        "Ellipsis. em-dash.en-dash.curly .quotes.".
        """
        import pymupdf
        from multi_agent_brain.tools.document_export import DocumentExportTool
        content = ("# Findings\n\nGrowth was \u201cstrong\u201d \u2014 up 12% "
                   "\u2192 a record. Caf\u00e9 revenue hit \u00a310k, \u20ac12k "
                   "in S\u00e3o Paulo\u2026\n")
        result = await DocumentExportTool().execute(
            {"content": content, "format": "pdf", "output_dir": str(tmp_path)})
        with pymupdf.open(result["path"]) as doc:
            text = "\n".join(page.get_text() for page in doc)
        assert '"strong"' in text
        assert "->" in text and "..." in text
        assert "\u00a310k" in text and "Caf\u00e9" in text
        assert "S\u00e3o Paulo" in text
        # The failure mode: a run of middle dots where the punctuation was.
        assert "\u00b7" not in text


# ----------------------------------------------------- what the screen shows

class TestTheScreenLeadsWithTheAnswer:
    def test_the_requested_file_is_marked_and_comes_first(self, tmp_path,
                                                          monkeypatch):
        from multi_agent_brain.ui import artifacts as mod
        from multi_agent_brain.ui.artifacts import describe_all
        root = tmp_path / "outputs"
        root.mkdir()
        monkeypatch.setattr(mod.settings, "OUTPUT_DIR", str(root))
        for name in ("ANALYSIS_OUTPUT_DIR", "REASONING_OUTPUT_DIR",
                     "RESEARCH_OUTPUT_DIR", "WRITING_OUTPUT_DIR",
                     "CODING_WORKSPACE_DIR"):
            monkeypatch.setattr(mod.settings, name, str(root / name.lower()))

        report = root / "report.md"
        report.write_text("# notes")
        record = root / "result.json"
        record.write_text("{}")
        wanted = root / "document.pdf"
        wanted.write_bytes(b"%PDF-1.4")

        listed = describe_all([str(record), str(report), str(wanted)],
                              documents=[str(wanted)])
        assert listed[0]["name"] == "document.pdf"
        assert listed[0]["role"] == "document"
        assert [item["role"] for item in listed[1:]] == ["file", "file"]

    def test_a_run_that_produced_no_document_marks_nothing(self, tmp_path,
                                                           monkeypatch):
        from multi_agent_brain.ui import artifacts as mod
        from multi_agent_brain.ui.artifacts import describe_all
        root = tmp_path / "outputs"
        root.mkdir()
        monkeypatch.setattr(mod.settings, "OUTPUT_DIR", str(root))
        report = root / "report.md"
        report.write_text("# notes")
        listed = describe_all([str(report)])
        assert listed[0]["role"] == "file"

    def test_the_runner_reads_the_exported_paths_the_agent_reported(self):
        """Which files were asked for is taken from the producing agent's own

        contract, not guessed from the extension: ``report.md`` is a working
        file and ``document.md`` asked for as markdown is not."""
        from multi_agent_brain.ui.runner import _documents_produced

        class Result:
            def __init__(self, contract):
                self.metadata = {"output_contract": contract}

        class Manager:
            def get_all_results(self):
                return {
                    "T1": Result({"kind": "research"}),
                    "T2": Result({"kind": "report",
                                  "exported_paths": ["outputs/d/document.pdf"]}),
                    "T3": Result(None),
                }

        assert _documents_produced(Manager()) == ["outputs/d/document.pdf"]


# ------------------------------------------------------- the plan that failed

class TestThePlanThatFailed:
    """Replayed from the plan the failing run actually produced, if it is still

    on disk. It is the only test here that proves the whole chain rather than
    one link of it."""

    PLAN = "outputs/generated_plans/plan_001.json"

    def test_the_saved_plan_now_sends_its_last_task_to_the_writing_agent(self):
        import os
        if not os.path.exists(self.PLAN):
            pytest.skip("the failing run's plan is no longer on disk")
        from multi_agent_brain.models.execution_plan import ExecutionPlan
        from multi_agent_brain.runtime import build_agent_registry
        from multi_agent_brain.scheduler.agent_selector import AgentSelector as Sched
        from multi_agent_brain.tools import build_tool_registry

        with open(self.PLAN, encoding="utf-8") as handle:
            plan = ExecutionPlan(**json.load(handle))
        # The file is overwritten by every run started from the dashboard, so
        # "a task mentions PDF" is not enough to know it is still the research
        # plan this test was written about -- a later run's OOP plan matched
        # that too. The plan that failed began with research.
        first = (plan.tasks[0].description or "").lower() if plan.tasks else ""
        if (not any("PDF" in (t.description or "") for t in plan.tasks)
                or not any(w in first for w in ("research", "search", "find"))):
            pytest.skip("the plan on disk is not the one this test is about")

        tools = build_tool_registry()
        selector = Sched(build_agent_registry(tools), tools)
        routed = {t.task_id: selector.select_agent(t) for t in plan.tasks}
        last = plan.tasks[-1]
        assert routed[last.task_id] is not None
        assert routed[last.task_id].agent_id in agents_that_write_documents()
        # and the research tasks are still research tasks
        assert routed["T1"].agent_id == "research_agent"


# ------------------------------------------------- whole plans, end to end
#
# Routing one task correctly is not the same as routing a plan correctly. Each
# of these is a plan a person would plausibly ask for, with the agent each task
# belongs to. The failure these guard is the one the user reported: agents
# "trying to figure it out on their own" instead of handing the work on.

PLANS = [
    ("Write a Python LRU cache, document it, and save the docs as a PDF", [
        ("Write a Python program implementing an LRU cache",
         ["code_generation", "python"], [], "A program", "coding_agent"),
        ("Write documentation explaining how the LRU cache works",
         ["documentation", "writing"], ["The LRU cache program"],
         "Documentation", "writing_agent"),
        ("Save the documentation as a PDF", ["document_generation"],
         ["The documentation"], "A PDF", "writing_agent"),
    ]),
    ("Analyse the uploaded spreadsheet and give me an excel summary", [
        ("Analyse the uploaded spreadsheet of orders",
         ["tabular_analysis", "descriptive_statistics"], [], "Statistics",
         "data_analysis_agent"),
        ("Produce an excel summary of the analysis",
         ["report_generation", "document_generation"], ["The statistics"],
         "An xlsx file", "writing_agent"),
    ]),
    ("Read the contract PDF and summarise the obligations in a Word file", [
        ("Read the uploaded contract PDF and extract the obligations",
         ["document_understanding", "text_extraction"], [], "The obligations",
         "vision_agent"),
        ("Summarise the obligations in a Word document",
         ["summarization", "document_generation"], ["The extracted obligations"],
         "A docx", "writing_agent"),
    ]),
    ("Research AI chips, compare them, and report", [
        ("Search for recent sources on AI accelerator chips",
         ["web_search", "source_discovery"], [], "Sources", "research_agent"),
        ("Compare the accelerators on price and throughput",
         ["analysis", "reasoning"], ["Research on AI chips"], "A comparison",
         "reasoning_agent"),
        ("Write the comparison up as a report", ["report_writing"],
         ["The comparison"], "A report", "writing_agent"),
    ]),
]


@pytest.mark.parametrize("goal,steps", PLANS,
                         ids=[p[0][:28] for p in PLANS])
def test_a_whole_plan_reaches_the_right_agents(goal, steps):
    selector = AgentSelector()
    routed = []
    for index, (description, caps, inputs, output, _) in enumerate(steps, 1):
        routed.append(selector.select_agent(
            task(description, caps, task_id=f"T{index}", inputs=inputs,
                 expected_output=output), goal))
    assert routed == [step[-1] for step in steps]


def test_the_handover_runs_even_when_the_run_went_wrong():
    """One failed search must not leave the person with nothing at all."""
    from multi_agent_brain.main import _is_the_handover
    pdf_task = task("Generate a professionally formatted PDF report with citations.",
                    ["document_generation"])
    assert _is_the_handover("writing_agent", pdf_task, GOAL) is True


def test_only_the_handover_is_marked():
    from multi_agent_brain.main import _is_the_handover
    assert _is_the_handover("research_agent",
                            task("Retrieve 15 sources", ["web_search"]), GOAL) is False
    assert _is_the_handover(
        "writing_agent", task("Summarise the findings", ["summarization"]),
        "Summarise the findings") is False
