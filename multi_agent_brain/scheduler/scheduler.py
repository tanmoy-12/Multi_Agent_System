# multi_agent_brain/scheduler/scheduler.py
import asyncio
import time
from ..models.execution_plan import ExecutionPlan, ExecutionResult, TaskResult
from ..planning.capability_gate import CapabilityGate, CapabilityGap, summarise
from .dependency_manager import DependencyManager
from .task_queue import ReadyQueue
from .resource_manager import ResourceManager
from .task_executor import TaskExecutor
from .output_manager import OutputManager
from .events import EventSystem
from .task_state import TaskState

class Scheduler:
    def __init__(self, plan: ExecutionPlan, executor: TaskExecutor,
                 max_concurrent: int = 5, output_manager: OutputManager = None):
        """
        ``output_manager`` must be the same store the executor's InputResolver reads.

        The scheduler used to construct its own, so finished results were stored in one
        OutputManager while InputResolver resolved dependencies from another, which
        stayed empty for the whole run. Every dependent task therefore started with no
        inputs at all, and did so silently -- the plan reported success for tasks that
        had never seen their predecessor's output. The executor's store is adopted when
        one is not passed, so existing call sites are correct without change.
        """
        self.plan = plan
        self.dep_manager = DependencyManager(plan)
        self.queue = ReadyQueue()
        self.resource_manager = ResourceManager(max_concurrent)
        self.executor = executor
        self.output_manager = (output_manager
                               or getattr(executor, "output_manager", None)
                               or OutputManager(plan.plan_id))
        self.is_paused = False
        self.is_cancelled = False
        self.task_map = {t.task_id: t for t in plan.tasks}
        #: task_id -> CapabilityGap, filled by the pre-flight check.
        self.capability_gaps: dict = {}

    async def run(self) -> ExecutionResult:
        start_time = time.time()
        EventSystem.emit("PLAN_STARTED", details=self.plan.plan_id)

        # Before anything runs: which of these tasks can nobody here do? Asked
        # for the whole plan at once, so the user learns the full extent of the
        # gap now rather than discovering it one task at a time over the next
        # several minutes -- and so the tasks that *can* be done are not held up
        # behind three doomed retries of one that cannot.
        self._preflight()

        for task_id in self.dep_manager.get_ready_tasks():
            self.queue.push(task_id, self.task_map[task_id].priority)
            
        running_tasks = set()
        
        while not self.dep_manager.is_plan_complete() and not self.is_cancelled:
            if self.is_paused:
                await asyncio.sleep(0.5)
                continue
                
            while not self.queue.is_empty() and len(running_tasks) < self.resource_manager.semaphore._value:
                task_id = self.queue.pop()
                if self.dep_manager.states[task_id] == TaskState.READY:
                    self.dep_manager.mark_running(task_id)
                    task = asyncio.create_task(self._run_task(task_id))
                    running_tasks.add(task)
                    
            if not running_tasks:
                break
                
            done, running_tasks = await asyncio.wait(running_tasks, return_when=asyncio.FIRST_COMPLETED)
            
            for task in done:
                result = task.result()
                self.output_manager.store_result(result)
                
                if result.status == "success":
                    self.dep_manager.mark_succeeded(result.task_id)
                elif result.status == "unsupported":
                    # Reached only when the pre-flight did not see it. Its
                    # dependents are not going to happen either, and saying so
                    # now beats letting them start and fail for want of input.
                    gap = (result.metadata or {}).get("capability_gap") or {}
                    affected = self.dep_manager.mark_unsupported(result.task_id)
                    self._record_gap(result.task_id, gap.get("reason", ""), None)
                    for dependent in affected:
                        self._record_gap(dependent, gap.get("reason", ""),
                                         result.task_id)
                else:
                    self.dep_manager.mark_failed(result.task_id)
                    
                for ready_id in self.dep_manager.get_ready_tasks():
                    if self.dep_manager.states[ready_id] == TaskState.READY:
                        self.queue.push(ready_id, self.task_map[ready_id].priority)

        EventSystem.emit("PLAN_COMPLETED", details=self.plan.plan_id)
        return self._generate_result(time.time() - start_time)

    def _preflight(self) -> None:
        """Mark the tasks no agent can do, and everything waiting on them."""
        selector = getattr(self.executor, "agent_selector", None)
        registry = getattr(selector, "registry", None)
        agents = list(registry.get_all()) if registry is not None else []
        if not agents and selector is None:
            return

        gate = CapabilityGate(agents, agent_selector=selector)

        def dependents_of(task_id):
            try:
                return self.dep_manager.descendants(task_id)
            except Exception:  # noqa: BLE001 - a graph fault must not stop the run
                return []

        gaps = gate.assess_plan(list(self.plan.tasks), dependents_of=dependents_of)
        if not gaps:
            return

        self.capability_gaps = gaps
        self._publish_gaps()
        for task_id, gap in sorted(gaps.items()):
            self.dep_manager.mark_unsupported(task_id)
            EventSystem.emit("TASK_UNSUPPORTED", task_id, gap.reason)
            # Stored as a result so the report, the UI and the output manager all
            # see it. A task nobody ran but that the user asked for must appear
            # somewhere, or the run quietly answers a smaller question.
            self.output_manager.store_result(TaskResult(
                task_id=task_id,
                status="unsupported",
                output=None,
                error=gap.sentence(self.task_map[task_id].description
                                   if task_id in self.task_map else ""),
                metadata={"capability_gap": gap.as_dict()},
            ))

    def _publish_gaps(self) -> None:
        """Hand the gaps to every agent that has yet to run.

        A reporting task is the one that most needs them, and it cannot learn
        them any other way: an unsupported task produces no upstream result to
        read.
        """
        store = getattr(self.executor, "run_metadata", None)
        if store is None:
            return
        store["capability_gaps"] = [gap.as_dict()
                                    for gap in self.capability_gaps.values()]

    def _record_gap(self, task_id: str, reason: str,
                    caused_by) -> None:
        """Remember a gap found at dispatch, as the pre-flight would have."""
        if task_id in self.capability_gaps:
            return
        gap = CapabilityGap(task_id=task_id, reason=reason or "work it cannot do",
                            caused_by=caused_by)
        self.capability_gaps[task_id] = gap
        self._publish_gaps()
        if caused_by is not None:
            EventSystem.emit("TASK_UNSUPPORTED", task_id,
                             f"depends on {caused_by}, which cannot be done")
            self.output_manager.store_result(TaskResult(
                task_id=task_id, status="unsupported", output=None,
                error=gap.sentence(self.task_map[task_id].description
                                   if task_id in self.task_map else ""),
                metadata={"capability_gap": gap.as_dict()}))

    async def _run_task(self, task_id: str):
        await self.resource_manager.acquire()
        try:
            task = self.task_map[task_id]
            return await self.executor.execute(task, self.plan.user_goal)
        finally:
            self.resource_manager.release()

    def _final_output(self):
        """The plan's answer: everything the terminal tasks produced.

        This used to take the first terminal task that happened to succeed and stop.
        With one terminal task that is right; with five running in parallel it threw
        four answers away and returned whichever finished first, so a five-agent run
        reported a single number as the whole result. Failures never appeared at all.

        A reporting task (one producing a ``report`` contract -- see the writing
        agent) is the plan's own answer and is returned on its own, because it already
        contains the others. Otherwise every terminal task is labelled and joined, and
        tasks that failed or were blocked are named rather than omitted: a final output
        that silently drops them misreports the run.
        """
        terminal = self.dep_manager.get_final_tasks()
        if not terminal:
            return None

        reports = []
        others = []
        missing = []
        for task_id in sorted(terminal):
            result = self.output_manager.get_result(task_id)
            if result is None:
                missing.append((task_id, "did not run"))
                continue
            if result.status == "unsupported":
                missing.append((task_id, "outside this system's capabilities"))
                continue
            if result.status != "success":
                missing.append((task_id, result.error or result.status))
                continue
            contract = (result.metadata or {}).get("output_contract") or {}
            if isinstance(contract, dict) and contract.get("kind") == "report":
                reports.append(result.output)
            else:
                others.append((task_id, result.output))

        if reports:
            return reports[0] if len(reports) == 1 else "\n\n".join(
                str(report) for report in reports)

        if not others and not missing:
            return None
        if len(others) == 1 and not missing:
            return others[0][1]

        parts = [f"[{task_id}] {output}" for task_id, output in others]
        parts += [f"[{task_id}] not produced: {reason}" for task_id, reason in missing]
        return "\n\n".join(parts)

    def _generate_result(self, total_time: float) -> ExecutionResult:
        states = self.dep_manager.states
        completed = [tid for tid, st in states.items() if st == TaskState.SUCCEEDED]
        failed = [tid for tid, st in states.items() if st == TaskState.FAILED]
        blocked = [tid for tid, st in states.items() if st == TaskState.BLOCKED]
        unsupported = [tid for tid, st in states.items()
                       if st == TaskState.UNSUPPORTED]

        final_output = self._final_output()

        # The gap goes in the answer, not only in a field. A user reading the
        # output must not have to notice that one of the things they asked for
        # is missing; it is stated.
        if self.capability_gaps:
            note = summarise(self.capability_gaps,
                             {tid: task.description
                              for tid, task in self.task_map.items()})
            final_output = (f"{final_output}\n\n{note}" if final_output else note)

        if unsupported and not completed and not failed:
            # Nothing in the plan was within reach. Saying "failed" would invite
            # a retry that cannot work.
            status = "unsupported"
        elif failed or blocked or unsupported:
            status = "partial_success" if completed else "failed"
        else:
            status = "completed"

        return ExecutionResult(
            plan_id=self.plan.plan_id,
            status=status,
            completed_tasks=completed,
            failed_tasks=failed,
            blocked_tasks=blocked,
            unsupported_tasks=unsupported,
            capability_gaps=[gap.as_dict()
                             for gap in self.capability_gaps.values()],
            task_results=self.output_manager.get_all_results(),
            final_output=final_output,
            total_execution_time=total_time
        )

    def pause(self): self.is_paused = True
    def resume(self): self.is_paused = False
    def cancel(self): self.is_cancelled = True