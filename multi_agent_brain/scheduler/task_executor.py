import asyncio
import logging
import time
from typing import Dict, List
from .agent_selector import AgentSelector
from .input_resolver import InputResolver
from .output_manager import OutputManager
from .execution_context import ExecutionContext
from .events import EventSystem
from .retry_manager import RetryManager
from ..models.execution_plan import TaskExecutionDetail, TaskResult
from ..tools.base import BaseTool
from ..tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class TaskExecutor:
    def __init__(self, agent_selector: AgentSelector, input_resolver: InputResolver,
                 output_manager: OutputManager, retry_manager: RetryManager,
                 tool_registry: ToolRegistry,
                 run_metadata: dict | None = None):
        self.agent_selector = agent_selector
        self.input_resolver = input_resolver
        self.output_manager = output_manager
        self.retry_manager = retry_manager
        self.tool_registry = tool_registry
        #: Facts about the run as a whole, handed to every agent. The scheduler
        #: writes the capability gaps here, because a reporting agent that only
        #: sees its own upstream results reports "all tasks completed" for a run
        #: in which half of what was asked was never possible.
        self.run_metadata = run_metadata if run_metadata is not None else {}
        #: One slot counter per agent, built on first use. See ``_slot_for``.
        self._agent_slots: Dict[str, asyncio.Semaphore] = {}

    def _slot_for(self, agent) -> asyncio.Semaphore:
        """The concurrency gate for this agent, honouring ``max_concurrency``.

        Every agent in this project declares ``max_concurrency = 1`` and nothing
        read it. The registry holds one instance per ``agent_id``, so three
        independent coding tasks in a plan ran three overlapping ``execute`` calls
        on the same object -- three workspaces, three repair loops, three sets of
        model calls against one local Ollama server with about 4 GB free. The
        declaration was the agents' own statement that they must not overlap, and
        it was decoration.

        The wait happens before the task's timeout starts, so queueing behind
        another task of the same agent never spends a task's budget.

        Built lazily rather than in ``__init__`` because a Semaphore binds to the
        running event loop, and the executor is constructed outside one.
        """
        agent_id = str(getattr(agent, "agent_id", "") or "unknown")
        slot = self._agent_slots.get(agent_id)
        if slot is None:
            limit = getattr(agent, "max_concurrency", 1)
            try:
                limit = max(1, int(limit))
            except (TypeError, ValueError):
                limit = 1
            slot = asyncio.Semaphore(limit)
            self._agent_slots[agent_id] = slot
        return slot

    def _tools_for(self, agent, task) -> List[BaseTool]:
        """Every tool this agent can drive, plus any the plan asked for.

        The plan's ``required_tools`` is written by the decomposing language model,
        and it forgets. Handing over only that list left four built, registered,
        working tools unreachable in practice: the data analysis agent declares
        ``sql_query``, ``chart_renderer``, ``calculator`` and ``file_search`` and
        calls each when present, but a plan that did not name them meant the agent
        never saw them -- so "average amount by region" answered "that column is
        not numeric, so a mean cannot be computed" with a SQL engine registered.
        The coding agent grew a private ToolRegistry to work around the same thing.

        Offering a tool is not using it: an agent lists a tool in ``optional_tools``
        precisely because it checks whether the tool is there and works without it.
        So the agent's own declaration decides what it is handed, and the plan can
        only add to that. A name nothing provides is dropped by the registry.
        """
        wanted = list(getattr(agent, "usable_tools", None)
                      or getattr(agent, "supported_tools", None) or [])
        for tool_id in getattr(task, "required_tools", None) or []:
            if tool_id not in wanted:
                wanted.append(tool_id)
        return self.tool_registry.get_tools(wanted)

    async def execute(self, task: TaskExecutionDetail, user_goal: str) -> TaskResult:
        max_retries = getattr(task, 'max_retries', 2)
        timeout = getattr(task, 'timeout', 300)
        error_msg = "Unknown error"
        last_result: TaskResult | None = None
        start_all = time.time()

        # A task is always attempted at least once. `max_retries: 0` reads as "do not
        # retry", and used to make `range(1, 1)` empty, so the task never ran at all
        # and failed with "Unknown error" -- a plan asking for no retries silently got
        # no execution.
        attempts = max(1, int(max_retries or 0))

        for attempt in range(1, attempts + 1):
            start_time = time.time()
            try:
                if attempt > 1:
                    EventSystem.emit("TASK_RETRYING", task.task_id, f"Attempt {attempt}")
                    await asyncio.sleep(2 ** (attempt - 1))

                agent = self.agent_selector.select_agent(task)
                if not agent:
                    # Not a failure and not worth retrying: no agent is going to
                    # appear between attempt one and attempt three, and sleeping
                    # 2s then 4s to find that out delays every other task in the
                    # plan. The scheduler's pre-flight normally catches this
                    # first; this is the same verdict reached at dispatch.
                    message = ("No agent here can do this task: it needs "
                               + (", ".join(task.required_capabilities)
                                  or "capabilities")
                               + ", which no registered agent publishes.")
                    EventSystem.emit("TASK_UNSUPPORTED", task.task_id, message)
                    return TaskResult(
                        task_id=task.task_id, status="unsupported", output=None,
                        error=message, attempt=attempt,
                        execution_time=time.time() - start_time,
                        metadata={"capability_gap": {
                            "task_id": task.task_id, "reason": message,
                            "caused_by": None}},
                    )

                EventSystem.emit("AGENT_ASSIGNED", task.task_id, agent.agent_id)
                tools = self._tools_for(agent, task)
                resolved_inputs = self.input_resolver.resolve(task)

                context = ExecutionContext(
                    task_id=task.task_id,
                    user_goal=user_goal,
                    task_description=task.description,
                    resolved_inputs=resolved_inputs,
                    available_tools=tools,
                    metadata=dict(self.run_metadata),
                )

                slot = self._slot_for(agent)
                if slot.locked():
                    logger.info(
                        "Task %s is waiting for %s: that agent declares "
                        "max_concurrency=%s and is busy.", task.task_id,
                        agent.agent_id, getattr(agent, "max_concurrency", 1))
                async with slot:
                    EventSystem.emit("TASK_STARTED", task.task_id)
                    result = await asyncio.wait_for(agent.execute(context),
                                                    timeout=timeout)

                # Respect structured failures reported by the agent itself.
                if result.status != "success":
                    error_msg = result.error or f"agent returned status '{result.status}'"
                    EventSystem.emit("TASK_FAILED", task.task_id, error_msg)
                    result.attempt = attempt
                    result.execution_time = time.time() - start_time
                    last_result = result
                    continue

                if getattr(task, 'output_schema', None) and \
                        not self._validate_output(result.output, task.output_schema):
                    raise ValueError("Output validation failed against schema")

                result.execution_time = time.time() - start_time
                result.agent_id = agent.agent_id
                result.attempt = attempt
                result.status = "success"

                EventSystem.emit("TASK_SUCCEEDED", task.task_id)
                return result

            except asyncio.TimeoutError:
                error_msg = f"Execution timed out after {timeout}s"
                EventSystem.emit("TASK_FAILED", task.task_id, error_msg)
            except Exception as e:
                error_msg = f"{type(e).__name__}: {str(e)}"
                EventSystem.emit("TASK_FAILED", task.task_id, error_msg)

        if last_result is not None:
            return last_result
        return TaskResult(
            task_id=task.task_id,
            status="failed",
            output=None,
            error=error_msg,
            execution_time=time.time() - start_all,
            attempt=attempts,
        )

    def _validate_output(self, output, schema):
        if isinstance(schema, dict):
            if 'type' in schema and type(output).__name__ != schema['type']:
                return False
        return True