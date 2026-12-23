"""One place that assembles the running system.

``scheduler_main.py`` and the UI both need the same thing: every agent registered,
every tool registered, an executor wired to one output store, and a scheduler on top.
That wiring was written out inside ``scheduler_main.main()``, so a second entry point
meant a second copy, and the two would drift the first time an agent was added -- the
UI would quietly run a plan with five agents registered instead of six and report "No
capable agent found" for the missing one.

``build_system`` is that wiring, once. Both entry points call it.
"""
from __future__ import annotations

from typing import Tuple

from .models.execution_plan import ExecutionPlan
from .scheduler.scheduler import Scheduler
from .scheduler.task_executor import TaskExecutor
from .scheduler.agent_selector import AgentSelector
from .scheduler.input_resolver import InputResolver
from .scheduler.output_manager import OutputManager
from .scheduler.retry_manager import RetryManager
from .agents.registry import AgentRegistry
from .agents.research import ResearchAgent
from .agents.reasoning import ReasoningAgent
from .agents.writing import WritingAgent
from .agents.coding import CodingAgent
from .agents.vision import VisionAgent
from .agents.analysis import DataAnalysisAgent
# The tool list lives in the tools package, so the planner's vocabulary, the
# registry and the agent selector all read the same one. See tools/__init__.py.
from .tools import ToolRegistry, build_tool_registry


def build_agent_registry(tool_registry: ToolRegistry) -> AgentRegistry:
    """Every agent that is built, registered under its own ``agent_id``.

    All six call tools now. They receive them through the ExecutionContext, which
    the executor fills from each agent's own ``usable_tools`` -- see
    ``TaskExecutor._tools_for``. The coding agent additionally keeps a reference to
    the registry so it can resolve a required tool a plan failed to grant it.

    ``agents/capabilities.AGENT_CLASSES`` must list exactly these agents; the test
    suite checks the two agree, because an agent registered here and missing there
    would be invisible to the decomposer's vocabulary.
    """
    registry = AgentRegistry()
    registry.register(ResearchAgent())
    registry.register(ReasoningAgent())
    registry.register(WritingAgent())
    registry.register(CodingAgent(tool_registry=tool_registry))
    registry.register(VisionAgent())
    registry.register(DataAnalysisAgent())
    return registry


def build_system(plan: ExecutionPlan,
                 max_concurrent: int = 5,
                 output_base_dir: str = "outputs",
                 uploaded_files: list[str] | None = None,
                 run_context: dict | None = None
                 ) -> Tuple[Scheduler, OutputManager]:
    """Assemble a scheduler ready to run ``plan``.

    ``uploaded_files`` are absolute paths the dashboard has already resolved from
    upload ids -- see ``uploads/store.py``. They are passed as paths, not ids, so
    nothing below this point has to know the store exists.

    The returned OutputManager is the same store the scheduler and the executor's
    InputResolver share -- passing a different one to either is the bug the
    Scheduler docstring describes, where dependents resolve their inputs from an
    empty store and the plan reports success for tasks that never saw their
    predecessor's output.
    """
    tool_registry = build_tool_registry()
    agent_registry = build_agent_registry(tool_registry)

    # The selector takes the tool registry so a plan naming a tool that does
    # not exist is routed on its remaining requirements instead of failing.
    selector = AgentSelector(agent_registry, tool_registry=tool_registry)
    output_manager = OutputManager(plan.plan_id, base_dir=output_base_dir)
    input_resolver = InputResolver(output_manager)
    retry_manager = RetryManager()

    # Files the person handed to this run from the dashboard. They travel in the
    # run metadata, which the executor copies into every ExecutionContext, so an
    # agent that needs an input nobody named can find what was actually uploaded
    # instead of searching the disk. The scheduler writes capability gaps into the
    # same dict, so it is created here and shared rather than built per task.
    run_metadata = {}
    if uploaded_files:
        run_metadata["uploads"] = [str(path) for path in uploaded_files]
    # What the brain learned before planning: every upload's content as the
    # file reader read it ("file_context") and the request as understood
    # ("request_brief"). Every agent reads these, so the coder converting "the
    # program in the PDF" has the program, without a task to fetch it.
    for key in ("file_context", "request_brief"):
        if run_context and run_context.get(key):
            run_metadata[key] = run_context[key]

    executor = TaskExecutor(selector, input_resolver, output_manager,
                            retry_manager, tool_registry,
                            run_metadata=run_metadata)
    scheduler = Scheduler(plan, executor, max_concurrent=max_concurrent,
                          output_manager=output_manager)
    return scheduler, output_manager


def registered_agents() -> list[dict]:
    """Describe the built agents, for a UI that wants to show what is available."""
    registry = build_agent_registry(build_tool_registry())
    described = []
    for agent_id, agent in sorted(registry.agents.items()):
        described.append({
            "agent_id": agent_id,
            # The human-readable label each agent declares. It was declared by all
            # six and read by nothing, so a UI had only the snake_case id to show.
            "name": str(getattr(agent, "agent_name", "") or agent_id),
            "capabilities": sorted(getattr(agent, "capabilities", []) or []),
            # Everything it can drive, not only what it cannot work without: the
            # executor hands over `usable_tools`, so listing `supported_tools`
            # alone understated the analysis agent by four tools.
            "tools": sorted(getattr(agent, "usable_tools", None)
                            or getattr(agent, "supported_tools", None) or []),
            "required_tools": sorted(getattr(agent, "supported_tools", []) or []),
        })
    return described
