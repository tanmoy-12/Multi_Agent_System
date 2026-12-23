"""Run state, and the fan-out that keeps every viewer looking at the same thing.

The scheduler emits flat strings -- ``AGENT_ASSIGNED S1 -> research_agent``. A
dashboard needs something else: the current state of every task at once, so a browser
that connects halfway through a run does not show an empty screen until the next event
happens to arrive.

``RunSession`` therefore keeps the canonical state and treats events as edits to it.
A new viewer is sent a snapshot of that state and then the deltas, so a reconnect, a
second browser tab and the TUI all show the same run. Nothing here imports Starlette
or Rich: both renderers subscribe to the same session.
"""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Dict, List, Optional, Set

#: Task lifecycle states the UI draws. "pending" is the resting state: a task that has
#: not been reached yet. The scheduler's own TaskState has more members (READY, for
#: one) that make no visual difference, so they are not mirrored here.
PENDING = "pending"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
BLOCKED = "blocked"
#: No agent here can do it. Drawn apart from "failed" and "blocked" because the
#: reader's next move differs: retry, fix what came before, or do this part some
#: other way.
UNSUPPORTED = "unsupported"

#: How many log lines a session keeps for replay to a late viewer. A long research run
#: emits a few hundred; keeping all of them would grow without bound across a session.
LOG_LIMIT = 500


class RunSession:
    """One execution of one plan, as the UI sees it."""

    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None):
        self._loop = loop
        self._subscribers: Set[asyncio.Queue] = set()
        self._lock = threading.Lock()

        self.phase: str = "idle"          # idle | planning | executing | done | error
        self.goal: str = ""
        self.plan_id: str = ""
        self.source: str = ""             # "goal" or the plan file that was loaded
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.order: List[str] = []        # task ids in plan order, for stable display
        self.stages: List[Dict[str, Any]] = []
        self.log: List[Dict[str, str]] = []
        self.final_output: Optional[str] = None
        self.summary: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None

    # ---- viewer plumbing ----------------------------------------------------

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(queue)

    def _dispatch(self, message: Dict[str, Any]) -> None:
        """Hand a message to every viewer.

        Called from the event loop for scheduler events, but an agent is free to emit
        from a worker thread, so the put is bounced onto the loop when the caller is
        not already on it. Without that, ``put_nowait`` from another thread would
        either be lost or wake nobody.
        """
        with self._lock:
            queues = list(self._subscribers)
        if not queues:
            return

        loop = self._loop
        on_loop = False
        if loop is not None:
            try:
                on_loop = asyncio.get_running_loop() is loop
            except RuntimeError:
                on_loop = False

        for queue in queues:
            if on_loop or loop is None:
                try:
                    queue.put_nowait(message)
                except Exception:
                    pass
            else:
                loop.call_soon_threadsafe(_safe_put, queue, message)

    # ---- state edits --------------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """Everything a viewer needs to draw the current state from nothing."""
        return {
            "type": "snapshot",
            "phase": self.phase,
            "goal": self.goal,
            "plan_id": self.plan_id,
            "source": self.source,
            "tasks": [dict(self.tasks[tid]) for tid in self.order if tid in self.tasks],
            "stages": list(self.stages),
            "log": list(self.log[-LOG_LIMIT:]),
            "final_output": self.final_output,
            "summary": self.summary,
            "error": self.error,
            "elapsed": self.elapsed(),
        }

    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.time()
        return round(end - self.started_at, 2)

    def reset(self, goal: str, source: str) -> None:
        self.phase = "planning"
        self.goal = goal
        self.plan_id = ""
        self.source = source
        self.tasks = {}
        self.order = []
        self.stages = []
        self.log = []
        self.final_output = None
        self.summary = None
        self.error = None
        self.started_at = time.time()
        self.finished_at = None
        self._dispatch(self.snapshot())

    def set_phase(self, phase: str, detail: str = "") -> None:
        self.phase = phase
        self._dispatch({"type": "phase", "phase": phase, "detail": detail,
                        "elapsed": self.elapsed()})

    def set_plan(self, plan_id: str, goal: str, tasks: List[Dict[str, Any]],
                 stages: List[Dict[str, Any]]) -> None:
        """Register the plan: this is what turns an empty screen into a task list."""
        self.plan_id = plan_id
        self.goal = goal or self.goal
        self.order = [t["task_id"] for t in tasks]
        self.tasks = {
            t["task_id"]: {
                "task_id": t["task_id"],
                "description": t.get("description", ""),
                "agent_type": t.get("agent_type", ""),
                "agent_id": "",
                "dependencies": t.get("dependencies", []),
                "state": PENDING,
                "detail": "",
                "elapsed": None,
                "attempt": 1,
                "always_run": t.get("always_run", False),
                "started_at": None,
            }
            for t in tasks
        }
        self.stages = stages
        self._dispatch(self.snapshot())

    def update_task(self, task_id: str, **fields: Any) -> None:
        task = self.tasks.get(task_id)
        if task is None:
            # An event for a task the UI never heard about. Better to show it than to
            # drop it: a plan whose task ids disagree with the scheduler's is exactly
            # the kind of thing someone watching the dashboard needs to see.
            task = {
                "task_id": task_id, "description": "", "agent_type": "", "agent_id": "",
                "dependencies": [], "state": PENDING, "detail": "", "elapsed": None,
                "attempt": 1, "always_run": False, "started_at": None,
            }
            self.tasks[task_id] = task
            self.order.append(task_id)
        task.update(fields)
        # A copy, not the live dict. Messages are serialised by each viewer's pump
        # coroutine some time after they are queued, so a reference would be rendered
        # as whatever the task had become by then -- a fast task would appear to jump
        # straight to its final state, and an unlucky interleaving could even show a
        # stale one. Snapshotting here is what makes the stream a history.
        self._dispatch({"type": "task", "task": dict(task),
                        "elapsed": self.elapsed()})

    def add_log(self, event: str, task_id: str, details: str, timestamp: str) -> None:
        entry = {"ts": timestamp, "event": event, "task_id": task_id,
                 "details": details}
        self.log.append(entry)
        if len(self.log) > LOG_LIMIT * 2:
            del self.log[:-LOG_LIMIT]
        self._dispatch({"type": "log", "entry": entry, "elapsed": self.elapsed()})

    def finish(self, summary: Dict[str, Any], final_output: Optional[str]) -> None:
        self.phase = "done"
        self.finished_at = time.time()
        self.summary = summary
        self.final_output = final_output
        self._dispatch({"type": "finished", "summary": summary,
                        "final_output": final_output, "elapsed": self.elapsed()})

    def fail(self, message: str) -> None:
        self.phase = "error"
        self.finished_at = time.time()
        self.error = message
        self._dispatch({"type": "error", "message": message,
                        "elapsed": self.elapsed()})


def _safe_put(queue: asyncio.Queue, message: Dict[str, Any]) -> None:
    try:
        queue.put_nowait(message)
    except Exception:
        pass
