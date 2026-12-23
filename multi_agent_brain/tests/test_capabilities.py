"""The capability vocabulary must describe the agents that exist.

Three pieces of the system ask "can anything here do X?" -- the decomposer, the
planning selector and the capability gate. They used to answer from two different
tables. The drift was not cosmetic: 28 of the 49 words offered to the decomposer
were published by no agent, so a photo task stamped with the planner's own
``image_analysis`` was declared impossible while the vision agent sat registered
and idle. These tests hold the two together.
"""
import pytest

from multi_agent_brain.agents.capabilities import (
    AGENT_CLASSES, AGENT_IDS, CAPABILITY_ALIASES, all_capabilities, canonical,
    named_agents, published_capabilities, resolve, vocabulary_for_prompt)
from multi_agent_brain.models.task import Task
from multi_agent_brain.models.execution_plan import TaskExecutionDetail
from multi_agent_brain.planning.agent_selector import AgentCapabilityRegistry
from multi_agent_brain.planning.capability_gate import (
    CapabilityGate, out_of_scope_reason)
from multi_agent_brain.runtime import build_agent_registry
from multi_agent_brain.scheduler.agent_selector import AgentSelector
from multi_agent_brain.tools import build_tool_registry


@pytest.fixture(scope="module")
def registries():
    tool_registry = build_tool_registry()
    return build_agent_registry(tool_registry), tool_registry


# ------------------------------------------------------------- the source of truth

class TestTheVocabularyIsDerived:
    def test_every_registered_agent_is_listed(self, registries):
        """A seventh agent added to runtime and not here would be invisible."""
        agent_registry, _ = registries
        assert ({cls.agent_id for cls in AGENT_CLASSES}
                == set(agent_registry.agents))

    def test_published_capabilities_match_the_live_agents(self, registries):
        agent_registry, _ = registries
        for agent_id, caps in published_capabilities().items():
            live = agent_registry.get_by_id(agent_id)
            assert set(caps) == {c.lower() for c in live.capabilities}

    def test_every_alias_resolves_to_something_an_agent_publishes(self):
        """An alias pointing at an unpublished word routes nowhere, as before."""
        published = all_capabilities()
        unresolved = {alias: target
                      for alias, target in CAPABILITY_ALIASES.items()
                      if target not in published}
        assert unresolved == {}

    def test_no_alias_shadows_a_real_capability(self):
        """If an agent publishes the word, aliasing it away would misroute it."""
        shadowed = sorted(set(CAPABILITY_ALIASES) & all_capabilities())
        assert shadowed == []

    def test_the_decomposer_is_only_offered_words_agents_publish(self):
        """The old vocabulary offered 28 words no agent had. Not one, now."""
        vocab = set(AgentCapabilityRegistry().controlled_vocabulary())
        assert vocab == all_capabilities()
        assert vocab - all_capabilities() == set()

    def test_the_prompt_vocabulary_holds_capability_words_and_nothing_else(self):
        """No agent name goes in front of a model filling a capability field.

        Grouping the words under their agent read well and cost two live runs: the
        decomposer wrote the group labels as values, then packed a whole group line
        into one string. Both killed the task.
        """
        text = vocabulary_for_prompt()
        assert "ocr" in text and "web_search" in text
        for cls in AGENT_CLASSES:
            assert cls.agent_id not in text
        assert set(text.split(", ")) == all_capabilities()

    def test_an_alias_is_credited_to_the_agent_that_serves_it(self):
        registry = AgentCapabilityRegistry()
        assert "pandas" in registry.get_capabilities("data_analysis_agent")
        assert "image_analysis" in registry.get_capabilities("vision_agent")
        assert "coding" in registry.get_capabilities("coding_agent")
        # ...and nowhere else.
        assert "pandas" not in registry.get_capabilities("reasoning_agent")


class TestResolving:
    def test_an_alias_resolves(self):
        assert canonical("image_analysis") == "image_understanding"
        assert canonical("PANDAS") == "tabular_analysis"

    def test_a_published_word_resolves_to_itself(self):
        assert canonical("web_search") == "web_search"

    def test_an_unknown_word_is_kept_not_dropped(self):
        """The gate must still be able to say 'nobody publishes this'."""
        assert canonical("time_travel") == "time_travel"
        assert resolve(["time_travel"]) == {"time_travel"}

    def test_blanks_are_dropped(self):
        assert resolve(["", None, "  "]) == set()


# ------------------------------------------- what the drift used to cost at runtime

#: Each case is work this system can really do, written in the words the old
#: controlled vocabulary told the decomposer to use. Every one of these but the
#: last came back "this system cannot do that" before aliases were resolved.
SUPPORTABLE = [
    (["image_analysis", "computer_vision"], "Analyse the photo of the receipt",
     "vision_agent"),
    (["price_search", "search"], "Look up the current price of the GPU",
     "research_agent"),
    (["comparison", "recommendation", "ranking"],
     "Compare the three options and recommend one", "reasoning_agent"),
    (["pandas", "csv_processing"], "Summarise the sales CSV",
     "data_analysis_agent"),
    (["refactoring", "programming"], "Refactor the module into smaller functions",
     "coding_agent"),
    (["charting", "analytics"], "Draw a bar chart of sales by region",
     "data_analysis_agent"),
]


class TestTheGateNoLongerRefusesSupportableWork:
    @pytest.mark.parametrize("caps,description,_agent", SUPPORTABLE)
    def test_work_written_in_the_old_vocabulary_is_in_scope(
            self, registries, caps, description, _agent):
        agent_registry, _tools = registries
        gate = CapabilityGate(agent_registry.get_all())
        task = Task(task_id="T1", description=description, objective=description,
                    expected_output="x", required_capabilities=caps)
        assert gate.assess(task) is None

    @pytest.mark.parametrize("caps,description,agent_id", SUPPORTABLE)
    def test_it_routes_to_the_agent_that_serves_those_words(
            self, registries, caps, description, agent_id):
        agent_registry, tool_registry = registries
        selector = AgentSelector(agent_registry, tool_registry=tool_registry)
        # agent_type left at its default: the plan has not chosen, so the
        # capabilities have to carry the routing on their own.
        detail = TaskExecutionDetail(task_id="T1", description=description,
                                     required_capabilities=caps)
        chosen = selector.select_agent(detail)
        assert chosen is not None and chosen.agent_id == agent_id

    def test_a_capability_nothing_publishes_is_still_a_gap(self, registries):
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        task = Task(task_id="T1", description="Fold the laundry",
                    objective="Fold the laundry", expected_output="folded",
                    required_capabilities=["laundry_folding"])
        reason = gate.assess(task)
        assert reason is not None and "laundry_folding" in reason

    def test_the_gap_is_phrased_in_the_words_the_plan_used(self, registries):
        """Naming the resolved word would describe a capability nobody asked for."""
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        task = Task(task_id="T1", description="Iron the shirts",
                    objective="Iron the shirts", expected_output="x",
                    required_capabilities=["shirt_ironing"])
        assert "shirt_ironing" in (gate.assess(task) or "")


class TestADefaultedAgentTypeDoesNotWinOnOneOverlap:
    def test_the_better_match_is_chosen_over_the_default(self, registries):
        """Two capabilities beat one, even when the one belongs to the default.

        "Work out the average order value" declares tabular_analysis and
        descriptive_statistics (data analysis) plus mathematical_reasoning
        (reasoning). The default agent_type is reasoning_agent; it used to claim
        the task on that single overlap before anything was scored.
        """
        agent_registry, tool_registry = registries
        selector = AgentSelector(agent_registry, tool_registry=tool_registry)
        detail = TaskExecutionDetail(
            task_id="T1", description="Work out the average order value",
            required_capabilities=["pandas", "calculation", "math"])
        chosen = selector.select_agent(detail)
        assert chosen.agent_id == "data_analysis_agent"

    def test_a_deliberately_named_agent_is_still_honoured(self, registries):
        agent_registry, tool_registry = registries
        selector = AgentSelector(agent_registry, tool_registry=tool_registry)
        detail = TaskExecutionDetail(
            task_id="T1", description="Work out the average order value",
            agent_type="writing_agent",
            required_capabilities=["pandas", "calculation"])
        assert selector.select_agent(detail).agent_id == "writing_agent"

    def test_the_default_still_wins_a_tie(self, registries):
        agent_registry, tool_registry = registries
        selector = AgentSelector(agent_registry, tool_registry=tool_registry)
        detail = TaskExecutionDetail(
            task_id="T1", description="Think it through",
            required_capabilities=["reasoning"])
        assert selector.select_agent(detail).agent_id == "reasoning_agent"


# ------------------------------------------------- out-of-scope wording, precisely

#: Ordinary work whose wording contains a word that used to be matched as a bare
#: substring. Eight of these thirteen were declared out of scope.
IN_SCOPE_WORDING = [
    "Compute the average order value from the CSV",
    "Sort the results in descending order of revenue",
    "Explain the order of operations in the algorithm",
    "Print the first ten rows of the dataframe",
    "Add a print statement to trace the recursion",
    "Call the API endpoint and parse the JSON response",
    "Count how many call records exceed five minutes",
    "In order to answer this, read the spec first",
    "Identify the purchase order numbers in the invoice",
    "Build a function that can buy back shares in the simulation",
    "Pay special attention to the null values",
    "Rank the suppliers by total order volume",
    "Chart the call volume per hour",
]

#: The acts themselves, which must stay out of scope.
OUT_OF_SCOPE_WORDING = [
    "Buy a GPU from Amazon",
    "Buy the cheapest option you find",
    "Order a pizza for the office",
    "Place an order for 10 units",
    "Call the bank and ask about the charge",
    "Give them a call about the invoice",
    "Phone the supplier for a quote",
    "Print the report on the office printer",
    "Print it out and leave it on my desk",
    "Pay the invoice using my saved card",
    "Transfer money to my savings account",
]


class TestOutOfScopeWordingIsPrecise:
    @pytest.mark.parametrize("description", IN_SCOPE_WORDING)
    def test_ordinary_work_is_not_mistaken_for_acting_in_the_world(self, description):
        assert out_of_scope_reason(Task(task_id="T", description=description)) is None

    @pytest.mark.parametrize("description", OUT_OF_SCOPE_WORDING)
    def test_the_act_itself_is_still_caught(self, description):
        assert out_of_scope_reason(Task(task_id="T", description=description))


# -------------------------------------------- every agent is handed its own tools

class TestAgentsReceiveTheirTools:
    """A tool nobody is handed is a tool nobody can call.

    Four built, registered tools were unreachable in practice because the executor
    handed over only the plan's ``required_tools``, which a language model writes
    and routinely omits.
    """

    def _executor(self, registries):
        from multi_agent_brain.scheduler.task_executor import TaskExecutor
        from multi_agent_brain.scheduler.input_resolver import InputResolver
        from multi_agent_brain.scheduler.output_manager import OutputManager
        from multi_agent_brain.scheduler.retry_manager import RetryManager
        agent_registry, tool_registry = registries
        store = OutputManager("tools-probe", base_dir="outputs")
        return TaskExecutor(AgentSelector(agent_registry, tool_registry=tool_registry),
                            InputResolver(store), store, RetryManager(), tool_registry)

    @pytest.mark.parametrize("agent_id", [cls.agent_id for cls in AGENT_CLASSES])
    def test_an_agent_gets_every_tool_it_declares(self, registries, agent_id):
        agent_registry, _ = registries
        executor = self._executor(registries)
        agent = agent_registry.get_by_id(agent_id)
        task = TaskExecutionDetail(task_id="T1", description="anything",
                                   required_tools=[])
        granted = {tool.tool_id for tool in executor._tools_for(agent, task)}
        assert set(agent.usable_tools) <= granted

    def test_the_plan_can_add_but_not_take_away(self, registries):
        agent_registry, _ = registries
        executor = self._executor(registries)
        agent = agent_registry.get_by_id("writing_agent")
        task = TaskExecutionDetail(task_id="T1", description="anything",
                                   required_tools=["file_reader"])
        granted = {tool.tool_id for tool in executor._tools_for(agent, task)}
        assert "file_reader" in granted
        assert {"file_writer", "document_export"} <= granted

    def test_a_tool_that_does_not_exist_is_dropped(self, registries):
        executor = self._executor(registries)
        agent_registry, _ = registries
        agent = agent_registry.get_by_id("research_agent")
        task = TaskExecutionDetail(task_id="T1", description="anything",
                                   required_tools=["webpage_reader"])
        granted = {tool.tool_id for tool in executor._tools_for(agent, task)}
        assert "webpage_reader" not in granted


# ------------------------------------------------- an agent's declared concurrency

class TestMaxConcurrencyIsHonoured:
    """``max_concurrency`` was declared by every agent and read by nothing.

    The registry holds one instance per ``agent_id``, so three independent coding
    tasks ran three overlapping ``execute`` calls on the same object, against one
    local Ollama server.
    """

    def _executor(self, registry, tool_registry):
        from multi_agent_brain.scheduler.task_executor import TaskExecutor
        from multi_agent_brain.scheduler.input_resolver import InputResolver
        from multi_agent_brain.scheduler.output_manager import OutputManager
        from multi_agent_brain.scheduler.retry_manager import RetryManager
        store = OutputManager("concurrency-probe", base_dir="outputs")
        return TaskExecutor(AgentSelector(registry, tool_registry=tool_registry),
                            InputResolver(store), store, RetryManager(),
                            tool_registry)

    @pytest.mark.asyncio
    async def test_a_serial_agent_runs_one_task_at_a_time(self):
        import asyncio
        from multi_agent_brain.agents.base import BaseAgent
        from multi_agent_brain.agents.registry import AgentRegistry
        from multi_agent_brain.models.execution_plan import TaskResult

        overlap = {"now": 0, "most": 0}

        class SerialAgent(BaseAgent):
            agent_id = "serial_agent"
            agent_name = "Serial"
            capabilities = ["writing"]
            supported_tools = []
            max_concurrency = 1

            async def execute(self, context):
                overlap["now"] += 1
                overlap["most"] = max(overlap["most"], overlap["now"])
                await asyncio.sleep(0.05)
                overlap["now"] -= 1
                return TaskResult(task_id=context.task_id, status="success",
                                  output="done", agent_id=self.agent_id)

        registry = AgentRegistry()
        registry.register(SerialAgent())
        executor = self._executor(registry, build_tool_registry())
        tasks = [TaskExecutionDetail(task_id=f"T{i}", description="write it",
                                     agent_type="serial_agent",
                                     required_capabilities=["writing"])
                 for i in range(1, 4)]
        results = await asyncio.gather(*(executor.execute(t, "goal") for t in tasks))

        assert [r.status for r in results] == ["success"] * 3
        assert overlap["most"] == 1

    @pytest.mark.asyncio
    async def test_an_agent_that_allows_two_runs_two(self):
        import asyncio
        from multi_agent_brain.agents.base import BaseAgent
        from multi_agent_brain.agents.registry import AgentRegistry
        from multi_agent_brain.models.execution_plan import TaskResult

        overlap = {"now": 0, "most": 0}

        class PairAgent(BaseAgent):
            agent_id = "pair_agent"
            agent_name = "Pair"
            capabilities = ["writing"]
            supported_tools = []
            max_concurrency = 2

            async def execute(self, context):
                overlap["now"] += 1
                overlap["most"] = max(overlap["most"], overlap["now"])
                await asyncio.sleep(0.05)
                overlap["now"] -= 1
                return TaskResult(task_id=context.task_id, status="success",
                                  output="done", agent_id=self.agent_id)

        registry = AgentRegistry()
        registry.register(PairAgent())
        executor = self._executor(registry, build_tool_registry())
        tasks = [TaskExecutionDetail(task_id=f"T{i}", description="write it",
                                     agent_type="pair_agent",
                                     required_capabilities=["writing"])
                 for i in range(1, 5)]
        await asyncio.gather(*(executor.execute(t, "goal") for t in tasks))
        assert overlap["most"] == 2

    def test_every_built_agent_states_a_usable_limit(self, registries):
        agent_registry, _ = registries
        for agent in agent_registry.get_all():
            assert int(getattr(agent, "max_concurrency", 1)) >= 1


# ----------------------------------- when the model writes a name, not a capability

class TestAnAgentNameIsARoutingInstruction:
    """Shown the vocabulary grouped by agent, the decomposer sometimes writes the
    group label.

    A live run on "analyse orders.csv, average order value by region, draw a chart,
    then email it" came back with ``required_capabilities:
    ["reasoning_agent", "writing_agent"]``. The planning selector read it correctly
    and routed the task to the data analysis agent; the gate then declared the same
    task impossible -- "cannot do anything needing reasoning_agent,
    writing_agent" -- and the run ended with nothing done. A word naming an agent
    is the opposite of a capability nobody has.
    """

    def test_agent_ids_are_recognised(self):
        assert named_agents(["writing_agent", "ocr", "nonsense"]) == {"writing_agent"}
        assert named_agents(["ocr"]) == set()

    def test_the_ids_are_exactly_the_built_agents(self, registries):
        agent_registry, _ = registries
        assert AGENT_IDS == set(agent_registry.agents)

    def test_a_task_naming_agents_is_not_declared_impossible(self, registries):
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        description = ("Analyze orders.csv to find the average order value by "
                       "region and create a chart")
        task = Task(task_id="T1", description=description, objective=description,
                    expected_output="a chart",
                    required_capabilities=["reasoning_agent", "writing_agent"])
        assert gate.assess(task) is None

    def test_a_named_agent_outranks_a_bogus_capability_beside_it(self, registries):
        """The word the model got wrong is the one it wrote in the wrong field."""
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        task = Task(task_id="T1", description="Summarise the CSV",
                    objective="Summarise the CSV", expected_output="a summary",
                    required_capabilities=["data_analysis_agent", "laundry_folding"])
        assert gate.assess(task) is None

    def test_naming_an_agent_does_not_excuse_an_impossible_act(self, registries):
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        task = Task(task_id="T1", description="Book a flight to Delhi",
                    objective="Book a flight to Delhi", expected_output="a booking",
                    required_capabilities=["research_agent"])
        assert gate.assess(task) == "making bookings or reservations"

    def test_capability_words_alone_are_still_judged(self, registries):
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        task = Task(task_id="T1", description="Fold the laundry",
                    objective="Fold the laundry", expected_output="folded",
                    required_capabilities=["laundry_folding"])
        assert "laundry_folding" in (gate.assess(task) or "")

    def test_the_selector_routes_to_an_agent_named_in_the_capabilities(
            self, registries):
        agent_registry, tool_registry = registries
        selector = AgentSelector(agent_registry, tool_registry=tool_registry)
        detail = TaskExecutionDetail(
            task_id="T1", description="Summarise the CSV",
            required_capabilities=["data_analysis_agent"])
        assert selector.select_agent(detail).agent_id == "data_analysis_agent"

    def test_a_deliberate_agent_type_still_outranks_a_name_in_the_capabilities(
            self, registries):
        agent_registry, tool_registry = registries
        selector = AgentSelector(agent_registry, tool_registry=tool_registry)
        detail = TaskExecutionDetail(
            task_id="T1", description="Summarise the CSV",
            agent_type="writing_agent",
            required_capabilities=["data_analysis_agent"])
        assert selector.select_agent(detail).agent_id == "writing_agent"

    def test_the_prompt_tells_the_model_not_to_write_an_agent_name(self):
        from multi_agent_brain.llm.prompts import DECOMPOSE_PROMPT
        assert "writing_agent" in DECOMPOSE_PROMPT
        assert "never join several words into" in DECOMPOSE_PROMPT


# ------------------------------------- when the model crams it all into one string

class TestPackedCapabilityStrings:
    """A live decomposer emitted four capabilities and an agent name as ONE string.

    ``["data_analysis_agent: aggregation, data_analysis, descriptive_statistics,
    data_profiling"]``. Read whole it matched nothing, and the task -- plain
    tabular analysis, with the agent for it registered -- was declared impossible.
    """

    PACKED = ["data_analysis_agent: aggregation, data_analysis, "
              "descriptive_statistics, data_profiling"]

    def test_the_parts_are_unpacked(self):
        from multi_agent_brain.agents.capabilities import split_capabilities
        assert split_capabilities(self.PACKED) == [
            "aggregation", "data_analysis", "descriptive_statistics",
            "data_profiling"]

    def test_they_resolve_to_real_capabilities(self):
        assert resolve(self.PACKED) <= all_capabilities()
        assert "data_analysis" in resolve(self.PACKED)

    def test_the_agent_name_inside_is_still_seen(self):
        assert named_agents(self.PACKED) == {"data_analysis_agent"}

    def test_other_separators_are_handled(self):
        from multi_agent_brain.agents.capabilities import split_capabilities
        assert split_capabilities(["ocr; vision | reading"]) == [
            "ocr", "vision", "reading"]

    def test_a_label_with_nothing_after_it_keeps_the_label(self):
        from multi_agent_brain.agents.capabilities import split_capabilities
        assert split_capabilities(["web_search:"]) == ["web_search"]

    def test_a_properly_listed_plan_is_unchanged(self):
        from multi_agent_brain.agents.capabilities import split_capabilities
        assert split_capabilities(["ocr", "vision"]) == ["ocr", "vision"]

    def test_the_packed_task_is_not_declared_impossible(self, registries):
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        description = "Analyze orders.csv to find the average order value by region"
        task = Task(task_id="T1", description=description, objective=description,
                    expected_output="a table", required_capabilities=self.PACKED)
        assert gate.assess(task) is None

    def test_the_packed_task_routes_to_the_right_agent(self, registries):
        agent_registry, tool_registry = registries
        selector = AgentSelector(agent_registry, tool_registry=tool_registry)
        detail = TaskExecutionDetail(
            task_id="T1", description="Analyze orders.csv by region",
            required_capabilities=self.PACKED)
        assert selector.select_agent(detail).agent_id == "data_analysis_agent"

    def test_packing_does_not_excuse_an_impossible_act(self, registries):
        agent_registry, _ = registries
        gate = CapabilityGate(agent_registry.get_all())
        task = Task(task_id="T1", description="Email the chart to the team",
                    objective="Email the chart to the team",
                    expected_output="a sent email",
                    required_capabilities=["writing_agent: documentation, editing"])
        assert gate.assess(task) == "sending email or messages"
