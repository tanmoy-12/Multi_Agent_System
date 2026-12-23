# multi_agent_brain/scheduler/dependency_manager.py
import logging

import networkx as nx
from typing import Dict, List
from ..models.execution_plan import ExecutionPlan
from .task_state import TaskState

logger = logging.getLogger(__name__)

#: Keys of ``dependency_graph`` that describe the plan rather than its edges.
_PLAN_METADATA_KEYS = frozenset({"edges", "planner", "notes", "understanding"})


class DependencyManager:
    def __init__(self, plan: ExecutionPlan):
        self.plan = plan
        self.graph = nx.DiGraph()
        self.states: Dict[str, TaskState] = {}
        #: Task objects by id, so state transitions can read a task's own flags
        #: without walking plan.tasks on every edge.
        self._task_index = {task.task_id: task for task in plan.tasks}
        
        for task in plan.tasks:
            self.graph.add_node(task.task_id)
            self.states[task.task_id] = TaskState.PENDING
            
        for u, v in self._collect_edges(plan):
            self.graph.add_edge(u, v)

        self._initialize_states()

    def _collect_edges(self, plan: ExecutionPlan) -> List[tuple]:
        """Gather dependency edges from every place a plan may declare them.

        Ordering used to come only from ``dependency_graph["edges"]`` while
        InputResolver read ``task.dependencies`` -- two halves of the scheduler
        reading different fields. A plan that declared dependencies per task
        therefore ran fully parallel, with no error: the dependent task started
        before its producer finished and saw none of its output. The planner
        derives one from the other so its own plans were consistent, but any
        hand-written plan silently lost its ordering.

        Both sources are read and unioned here. Edges naming a task that is not in
        the plan are skipped rather than inventing a node, which would otherwise
        appear as a task that never runs and leave the plan permanently incomplete.
        """
        known = {task.task_id for task in plan.tasks}
        edges: set = set()

        def add(producer, consumer) -> None:
            if not producer or not consumer or producer == consumer:
                return
            if producer in known and consumer in known:
                edges.add((producer, consumer))
            else:
                missing = [t for t in (producer, consumer) if t not in known]
                logger.warning(
                    "Dependency edge %s -> %s names unknown task(s) %s; ignoring it.",
                    producer, consumer, missing)

        graph = plan.dependency_graph or {}

        # Form 1: {"edges": [{"from": "A1", "to": "A2"}, ...]}
        for edge in graph.get("edges", []) or []:
            if isinstance(edge, dict):
                add(edge.get("from") or edge.get("from_task"),
                    edge.get("to") or edge.get("to_task"))
            elif isinstance(edge, (list, tuple)) and len(edge) == 2:
                add(edge[0], edge[1])
            else:
                add(getattr(edge, "from_task", None), getattr(edge, "to_task", None))

        # Form 2: adjacency, {"A2": ["A1"]} -- a task mapped to what it waits on.
        # The brain also records how the plan was made in this dict -- which
        # planner, the doctor's notes, the request as understood -- and a list
        # of notes is not a task's dependencies.
        for consumer, producers in graph.items():
            if consumer in _PLAN_METADATA_KEYS or \
                    not isinstance(producers, (list, tuple, set)):
                continue
            for producer in producers:
                add(producer, consumer)

        # Form 3: each task's own `dependencies`, which InputResolver already trusts.
        for task in plan.tasks:
            for producer in getattr(task, "dependencies", None) or []:
                add(producer, task.task_id)

        return sorted(edges)

    def _initialize_states(self):
        for task_id in self.graph.nodes:
            if self.graph.in_degree(task_id) == 0:
                self.states[task_id] = TaskState.READY
            else:
                self.states[task_id] = TaskState.WAITING_FOR_DEPENDENCIES

    def get_ready_tasks(self) -> List[str]:
        return [tid for tid, state in self.states.items() if state == TaskState.READY]

    #: States a dependency can be in that mean it will not run again.
    _TERMINAL = (TaskState.SUCCEEDED, TaskState.FAILED, TaskState.BLOCKED,
                 TaskState.UNSUPPORTED)

    def _always_run(self, task_id: str) -> bool:
        """Does this task run regardless of whether its dependencies succeeded?"""
        task = self._task_index.get(task_id)
        return bool(task is not None and getattr(task, "always_run", False))

    def _release_successors(self, task_id: str):
        """Promote any successor whose dependencies have all finished.

        An ordinary task needs every dependency to have SUCCEEDED. One marked
        ``always_run`` needs them only to have finished, in any state, so a report
        on the run can still be written when part of the run failed.
        """
        for successor in self.graph.successors(task_id):
            if self.states[successor] != TaskState.WAITING_FOR_DEPENDENCIES:
                continue
            preds = list(self.graph.predecessors(successor))
            if self._always_run(successor):
                if all(self.states[p] in self._TERMINAL for p in preds):
                    self.states[successor] = TaskState.READY
            elif all(self.states[p] == TaskState.SUCCEEDED for p in preds):
                self.states[successor] = TaskState.READY

    def mark_succeeded(self, task_id: str):
        self.states[task_id] = TaskState.SUCCEEDED
        self._release_successors(task_id)

    def mark_failed(self, task_id: str):
        self.states[task_id] = TaskState.FAILED
        self._block_descendants(task_id)
        # A failure finishes a dependency too, so a reporting task may now be ready.
        self._release_successors(task_id)

    def _block_descendants(self, task_id: str):
        for descendant in nx.descendants(self.graph, task_id):
            if self.states[descendant] in self._TERMINAL:
                continue
            if self._always_run(descendant):
                continue      # it exists to report on exactly this situation
            self.states[descendant] = TaskState.BLOCKED
        # Blocking may have finished the last dependency of a reporting task.
        for descendant in nx.descendants(self.graph, task_id):
            if self._always_run(descendant):
                self._release_blocked_reporter(descendant)

    def _release_blocked_reporter(self, task_id: str):
        if self.states[task_id] != TaskState.WAITING_FOR_DEPENDENCIES:
            return
        preds = list(self.graph.predecessors(task_id))
        if all(self.states[p] in self._TERMINAL for p in preds):
            self.states[task_id] = TaskState.READY

    def mark_unsupported(self, task_id: str) -> List[str]:
        """No agent can do this task. Nor, therefore, anything that waits on it.

        Returns the descendants this marked, so the caller can record a reason
        for each. They are marked UNSUPPORTED and not BLOCKED: blocked reads as
        "something upstream went wrong", and nothing went wrong here -- the work
        was out of scope before the run started.

        A reporting task is exempt, as it is for a failure. A report on a run
        that could not be done is the one thing the user can still be given.
        """
        self.states[task_id] = TaskState.UNSUPPORTED
        affected: List[str] = []
        for descendant in nx.descendants(self.graph, task_id):
            if self.states[descendant] in self._TERMINAL:
                continue
            if self._always_run(descendant):
                continue
            self.states[descendant] = TaskState.UNSUPPORTED
            affected.append(descendant)
        for descendant in nx.descendants(self.graph, task_id):
            if self._always_run(descendant):
                self._release_blocked_reporter(descendant)
        self._release_successors(task_id)
        return affected

    def mark_running(self, task_id: str):
        self.states[task_id] = TaskState.RUNNING

    def is_plan_complete(self) -> bool:
        active_states = {TaskState.PENDING, TaskState.WAITING_FOR_DEPENDENCIES, 
                         TaskState.READY, TaskState.ASSIGNED, TaskState.RUNNING, TaskState.RETRYING}
        return not any(state in active_states for state in self.states.values())
        
    def descendants(self, task_id: str) -> List[str]:
        """Every task that waits on this one, directly or through a chain."""
        if task_id not in self.graph:
            return []
        return sorted(nx.descendants(self.graph, task_id))

    def get_final_tasks(self) -> List[str]:
        return [n for n in self.graph.nodes if self.graph.out_degree(n) == 0]