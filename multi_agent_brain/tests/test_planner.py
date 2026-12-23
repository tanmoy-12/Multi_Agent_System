import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest
import networkx as nx
from multi_agent_brain.planning.execution_planner import ExecutionPlanner

def test_execution_stages():
    G = nx.DiGraph()
    G.add_edges_from([
        ("T1", "T4"), ("T2", "T4"),
        ("T3", "T5"),
        ("T4", "T6"), ("T5", "T6")
    ])
    
    planner = ExecutionPlanner()
    stages = planner.generate_stages(G)
    
    assert len(stages) == 3
    assert sorted(stages[0].tasks) == ["T1", "T2", "T3"]
    assert stages[0].parallel is True
    assert sorted(stages[1].tasks) == ["T4", "T5"]
    assert stages[2].tasks == ["T6"]

# ---------------------------------------------------------------------------
# The planner's vocabularies must name things that exist.
#
# A live run died with "No capable agent found" on "Can you tell me about today's
# top 10 news". The decomposer offered the model a `webpage_reader` tool, which was
# in the planner's hand-written CONTROLLED_TOOLS but had never been built. The model
# asked for it, and the scheduler's selector -- which treats required tools as a hard
# gate -- found that none of the six agents declared it and routed the task nowhere.
# ---------------------------------------------------------------------------

from multi_agent_brain.planning.agent_selector import (
    AgentSelector as PlannerAgentSelector,
    CONTROLLED_TOOLS, AgentCapabilityRegistry)
from multi_agent_brain.scheduler.agent_selector import AgentSelector
from multi_agent_brain.models.execution_plan import TaskExecutionDetail
from multi_agent_brain.runtime import build_agent_registry, build_tool_registry


class TestPlannerVocabularyMatchesReality:
    def test_every_offered_tool_exists(self):
        registered = set(build_tool_registry().tools)
        phantom = set(CONTROLLED_TOOLS) - registered
        assert not phantom, (
            f"The decomposer offers tools that are not built: {sorted(phantom)}. "
            "A task that asks for one cannot be routed to any agent.")

    def test_every_offered_tool_is_supported_by_some_agent(self):
        # usable_tools, not supported_tools: the selector gates on required plus
        # optional, and a test that checks something narrower than the code does
        # would fail an agent that can perfectly well drive the tool.
        agents = build_agent_registry(build_tool_registry()).get_all()
        usable = {t for agent in agents for t in agent.usable_tools}
        orphans = set(CONTROLLED_TOOLS) - usable
        assert not orphans, (
            f"No agent declares {sorted(orphans)}, so requiring one routes nowhere.")

    def test_every_planner_agent_type_is_a_real_agent_id(self):
        real = set(build_agent_registry(build_tool_registry()).agents)
        declared = set(AgentCapabilityRegistry().all_agent_types())
        unroutable = declared - real
        assert not unroutable, (
            f"The planner can emit agent_type {sorted(unroutable)}, which "
            "registry.get_by_id() cannot resolve, so naming it does nothing.")


class TestRoutingSurvivesAPhantomTool:
    def _selector(self):
        tools = build_tool_registry()
        return AgentSelector(build_agent_registry(tools), tool_registry=tools)

    def test_the_news_task_that_failed_now_routes(self):
        task = TaskExecutionDetail(
            task_id="T1", description="Fetch today's top 10 news headlines",
            agent_type="research_agent",
            required_capabilities=["web_research", "information_extraction"],
            required_tools=["webpage_reader"])
        agent = self._selector().select_agent(task)
        assert agent is not None and agent.agent_id == "research_agent"

    def test_a_tool_that_exists_still_gates(self):
        # The point of the gate: an agent that cannot drive a real tool is not
        # eligible, however well its capabilities line up.
        task = TaskExecutionDetail(
            task_id="T2", description="think about it", agent_type="reasoning_agent",
            required_capabilities=["reasoning"], required_tools=["python_executor"])
        assert self._selector().select_agent(task) is None

    def test_genuinely_unroutable_work_is_still_refused(self):
        task = TaskExecutionDetail(
            task_id="T3", description="read minds", agent_type="nope_agent",
            required_capabilities=["telepathy"], required_tools=["warp_drive"])
        assert self._selector().select_agent(task) is None

    def test_a_named_agent_is_not_vetoed_by_its_tool_list(self):
        # required_tools is advice a model wrote beside the task, and the executor
        # does not enforce it. Letting it overrule an explicit agent choice killed a
        # real run: this task named coding_agent, asked for web_search, and died
        # with "No capable agent found".
        task = TaskExecutionDetail(
            task_id="T2", description="Generate a documentation for the LRU cache",
            agent_type="coding_agent",
            required_capabilities=["documentation", "writing"],
            required_tools=["web_search"])
        agent = self._selector().select_agent(task)
        assert agent is not None and agent.agent_id == "coding_agent"

    def test_without_a_tool_registry_the_inferred_route_still_gates_on_tools(self):
        # A call site that passes no tool registry cannot tell a phantom tool from a
        # real one, so on the *inference* path it must keep gating on every name.
        # agent_type is left at its default, which means no agent was chosen.
        strict = AgentSelector(build_agent_registry(build_tool_registry()))
        task = TaskExecutionDetail(
            task_id="T4", description="Fetch today's news",
            required_capabilities=["web_research"], required_tools=["webpage_reader"])
        assert strict.select_agent(task) is None


# ---------------------------------------------------------------------------
# "Write a code to design a lru cache in python, prepare a documentation on it &
# save it in my pc in pdf format" failed twice over: the documentation task was
# scheduled before the code it documents, and a documentation task was handed to
# the coding agent because the word "code" appears in the goal.
# ---------------------------------------------------------------------------

from multi_agent_brain.models.task import Task
from multi_agent_brain.models.dependency import DependencyDecision
from multi_agent_brain.dependency.dependency_reasoner import DependencyReasoner

LRU_GOAL = ("Write a code to design a lru cache in python, prepare a documentation "
            "on it & save it in my pc in pdf format")


class TestGoalKeywordsDoNotOutvoteTheTask:
    def setup_method(self):
        self.sel = PlannerAgentSelector()

    def _pick(self, description, caps, goal=LRU_GOAL):
        return self.sel.select_agent(
            Task(task_id="X", description=description, required_capabilities=caps), goal)

    def test_a_documentation_task_under_a_coding_goal_goes_to_the_writer(self):
        assert self._pick("Write a documentation on the LRU Cache",
                          ["writing"]) == "writing_agent"

    def test_the_code_task_still_goes_to_the_coder(self):
        assert self._pick("Create a Python implementation of an LRU Cache",
                          ["coding", "code_generation"]) == "coding_agent"

    def test_a_capability_beats_a_keyword_that_only_appears_in_the_goal(self):
        # "code" and "python" are in the goal, nowhere in this task; the task's own
        # declared capability must decide.
        assert self._pick("Read the spec PDF and extract the API", ["ocr"]) == "vision_agent"
        assert self._pick("Research current cache eviction benchmarks",
                          ["web_research"]) == "research_agent"
        assert self._pick("Compute the mean hit rate from the CSV",
                          ["data_analysis"]) == "data_analysis_agent"

    def test_the_coding_bonus_still_rescues_a_task_that_declares_nothing(self):
        # Why the bonus exists: the intent lives in the goal and the subtask is bare.
        chosen = self.sel.select_agent(
            Task(task_id="X", description="Compute the result"),
            "Write a Python program that computes compound interest")
        assert chosen == "coding_agent"


class TestDependencyDirection:
    """The reasoner must order tasks the way its own reason says.

    It answered A_DEPENDS_ON_B while writing "Task B (T3) requires the output of
    Task A (T2)" -- so the planner put the documentation first and blocked the code
    task behind it. The decision now names the task that runs first.
    """

    def _pair(self):
        return (Task(task_id="T2", description="write the LRU cache"),
                Task(task_id="T3", description="write the documentation"))

    def test_the_named_task_becomes_the_parent(self):
        a, b = self._pair()
        assert DependencyReasoner._parent_from(DependencyDecision(first="T2"), a, b) is a
        assert DependencyReasoner._parent_from(DependencyDecision(first="T3"), a, b) is b

    def test_ids_are_matched_loosely(self):
        a, b = self._pair()
        for spelling in ("t3", ' "T3" ', "T3  "):
            assert DependencyReasoner._parent_from(
                DependencyDecision(first=spelling), a, b) is b

    def test_independent_and_unusable_answers_make_no_edge(self):
        a, b = self._pair()
        for answer in ("NONE", "", "INDEPENDENT", "neither", "T9", "both of them"):
            assert DependencyReasoner._parent_from(
                DependencyDecision(first=answer), a, b) is None

    def test_the_prompt_asks_for_an_id_not_an_a_b_label(self):
        from multi_agent_brain.llm.prompts import DEPENDENCY_REASONING_PROMPT
        assert "A_DEPENDS_ON_B" not in DEPENDENCY_REASONING_PROMPT
        assert "B_DEPENDS_ON_A" not in DEPENDENCY_REASONING_PROMPT
        assert '"first"' in DEPENDENCY_REASONING_PROMPT
        # Both tasks must be described the same way, or the question presumes its
        # own answer: A as producer, B as consumer.
        for field in ("{task_a_in}", "{task_a_out}", "{task_b_in}", "{task_b_out}"):
            assert field in DEPENDENCY_REASONING_PROMPT


class TestTaskTimeoutsFitTheAgent:
    """A task budget shorter than the agent's own budget is a guaranteed timeout.

    The coding agent died twice on "Execution timed out after 300s" while doing
    exactly what it is configured to do: generate, repair, generate tests, repair
    tests -- each call bounded by CODING_LLM_TIMEOUT, which is 180s by default.
    """

    def test_the_coding_budget_covers_its_configured_model_calls(self):
        """Whichever mode it is in. Deliver mode makes far fewer calls, and a
        budget sized for strict mode keeps a wedged task alive three times
        longer than it can usefully run."""
        from multi_agent_brain.config import settings
        from multi_agent_brain.planning.agent_selector import timeout_for
        if (settings.CODING_DELIVERY or "deliver").strip().lower() == "deliver":
            calls = 1 + settings.CODING_DELIVER_REPAIRS
            if settings.CODING_DELIVER_TESTS:
                calls += 1 + settings.CODING_MAX_TEST_REPAIRS
        else:
            calls = (2 + settings.CODING_MAX_REPAIRS
                     + settings.CODING_MAX_TEST_REPAIRS)
        assert timeout_for("coding_agent") >= calls * settings.CODING_LLM_TIMEOUT

    def test_deliver_mode_is_budgeted_more_tightly_than_strict(self, monkeypatch):
        from multi_agent_brain.config import settings
        from multi_agent_brain.planning import agent_selector as module

        monkeypatch.setattr(settings, "CODING_DELIVERY", "deliver")
        lean = module._coding_budget()
        monkeypatch.setattr(settings, "CODING_DELIVERY", "strict")
        assert module._coding_budget() > lean

    def test_every_built_agent_gets_more_than_the_bare_default(self):
        from multi_agent_brain.planning.agent_selector import (
            timeout_for, DEFAULT_TASK_TIMEOUT)
        for agent_id in build_agent_registry(build_tool_registry()).agents:
            assert timeout_for(agent_id) >= DEFAULT_TASK_TIMEOUT

    def test_an_unknown_agent_keeps_the_default(self):
        from multi_agent_brain.planning.agent_selector import (
            timeout_for, DEFAULT_TASK_TIMEOUT)
        assert timeout_for("no_such_agent") == DEFAULT_TASK_TIMEOUT

    def test_a_plan_asking_for_longer_is_not_cut_down(self):
        # main.py uses max(task.timeout, timeout_for(agent)).
        from multi_agent_brain.planning.agent_selector import timeout_for
        assert max(5000, timeout_for("coding_agent")) == 5000


def test_a_coding_word_in_the_expected_output_does_not_override_a_writing_task():
    """The live failure: expected_output read "...documenting the LRU cache code".

    CODING_INTENT is matched as substrings, so "code" in the deliverable's own
    description fired the +4 bonus and the documentation task went to the coding
    agent, which produced no document.
    """
    sel = PlannerAgentSelector()
    task = Task(task_id="T2", description="Write documentation for the LRU Cache",
                expected_output="A markdown file documenting the LRU cache code",
                required_capabilities=["writing"])
    assert sel.select_agent(task, LRU_GOAL) == "writing_agent"


class TestToolGrants:
    """The decomposer is a language model choosing ``required_tools``.

    It routinely leaves ``document_export`` off the one task that cannot do its job
    without it -- the task whose own description ends "save it in pdf format". The
    grant is therefore made deterministically, after the model has had its say.
    """

    def test_a_writing_task_asking_for_a_pdf_is_granted_the_exporter(self):
        from multi_agent_brain.planning.agent_selector import tools_for
        task = Task(task_id="T2",
                    description="Prepare documentation and save it in pdf format",
                    required_capabilities=["documentation"], required_tools=[])
        assert "document_export" in tools_for("writing_agent", task)

    def test_the_goal_is_enough_when_the_task_is_terse(self):
        from multi_agent_brain.planning.agent_selector import tools_for
        task = Task(task_id="T2", description="Write up the results",
                    required_capabilities=["writing"], required_tools=[])
        granted = tools_for("writing_agent", task,
                            "Design an LRU cache and save the docs as a PDF")
        assert "document_export" in granted

    def test_a_writing_task_with_no_format_gets_no_extra_tool(self):
        from multi_agent_brain.planning.agent_selector import tools_for
        task = Task(task_id="T2", description="Summarise what the agents found",
                    required_capabilities=["writing"], required_tools=[])
        assert tools_for("writing_agent", task, "Report on UK inflation") == []

    def test_another_agent_is_not_handed_the_exporter(self):
        from multi_agent_brain.planning.agent_selector import tools_for
        task = Task(task_id="T1", description="Write the LRU cache in pdf format",
                    required_capabilities=["code_generation"], required_tools=[])
        assert "document_export" not in tools_for("coding_agent", task)

    def test_tools_the_plan_asked_for_are_kept(self):
        from multi_agent_brain.planning.agent_selector import tools_for
        task = Task(task_id="T2", description="Write it up as a pdf",
                    required_capabilities=["writing"],
                    required_tools=["file_writer", "chart_renderer"])
        granted = tools_for("writing_agent", task)
        assert granted[:2] == ["file_writer", "chart_renderer"]
        assert "document_export" in granted

    def test_a_tool_that_does_not_exist_is_dropped(self):
        """The model invents names. ``webpage_reader`` once failed a whole run."""
        from multi_agent_brain.planning.agent_selector import tools_for
        task = Task(task_id="T1", description="Find the news",
                    required_capabilities=["web_search"],
                    required_tools=["web_search", "webpage_reader"])
        assert tools_for("research_agent", task) == ["web_search"]

    def test_the_granted_tool_is_one_the_writing_agent_can_use(self):
        """A grant the agent does not accept would be routed away from it."""
        from multi_agent_brain.agents.writing import WritingAgent
        assert "document_export" in WritingAgent().usable_tools
