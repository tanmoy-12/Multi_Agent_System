"""Drives one run and narrates it into a RunSession.

Two entry points, matching the two ways a run can start:

* ``run_goal``  -- a free-text instruction. Decomposes it with the brain, then
  executes the plan it produced.
* ``run_plan_file`` -- a plan JSON straight off disk, skipping the brain.

Both end in ``_execute``, which subscribes to the scheduler's event tap for the
duration of the run and turns each flat event into a state edit on the session.
Only one run happens at a time: ``EventSystem`` is process-wide, so two concurrent
runs would interleave their events with no way to tell them apart, and the installed
Ollama models do not fit in memory together anyway.
"""
from __future__ import annotations

import logging
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..models.execution_plan import ExecutionPlan
from ..runtime import build_system
from ..scheduler.events import EventSystem
from .artifacts import describe_all
from .bus import (RunSession, BLOCKED, FAILED, RUNNING, SUCCEEDED,
                  UNSUPPORTED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PLAN_DIRS = [
    PROJECT_ROOT / "test_outputs" / "analysis_plans",
    PROJECT_ROOT / "outputs" / "generated_plans",
    PROJECT_ROOT / "multi_agent_brain" / "outputs",
]

#: Held for the whole of a run. See the module docstring.
_run_lock = asyncio.Lock()


class RunBusy(RuntimeError):
    """Raised when a run is requested while one is already going."""


def available_plans() -> List[Dict[str, str]]:
    """Plan JSON files the UI can offer in its dropdown.

    Only files that actually parse as an ExecutionPlan are listed: a half-written or
    unrelated JSON file in those directories should not appear as something runnable
    and then fail the moment it is picked.
    """
    found: List[Dict[str, str]] = []
    seen = set()
    for directory in PLAN_DIRS:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                plan = ExecutionPlan.model_validate(data)
            except Exception:
                continue
            if plan.plan_id in seen:
                continue
            seen.add(plan.plan_id)
            found.append({
                "plan_id": plan.plan_id,
                "path": str(path.relative_to(PROJECT_ROOT)),
                "goal": plan.user_goal,
                "task_count": len(plan.tasks),
                "agents": sorted({t.agent_type for t in plan.tasks}),
            })
    return found


def _plan_payload(plan: ExecutionPlan) -> Dict[str, Any]:
    return {
        "tasks": [
            {
                "task_id": t.task_id,
                "description": t.description,
                "agent_type": t.agent_type,
                "dependencies": list(t.dependencies),
                "always_run": t.always_run,
            }
            for t in plan.tasks
        ],
        "stages": [
            {"stage": s.stage, "parallel": s.parallel, "tasks": list(s.tasks)}
            for s in plan.execution_stages
        ],
    }


class _EventTranslator:
    """Turns the scheduler's flat events into task-state edits."""

    def __init__(self, session: RunSession):
        self.session = session
        self._started: Dict[str, float] = {}

    def __call__(self, event: str, task_id: str, details: str, timestamp: str) -> None:
        self.session.add_log(event, task_id, details, timestamp)

        if event == "PLAN_STARTED":
            self.session.set_phase("executing", details)
        elif event == "AGENT_ASSIGNED" and task_id:
            self.session.update_task(task_id, agent_id=details)
        elif event == "TASK_STARTED" and task_id:
            self._started[task_id] = time.time()
            self.session.update_task(task_id, state=RUNNING, detail="",
                                     started_at=self._started[task_id])
        elif event == "TASK_RETRYING" and task_id:
            attempt = 1
            # details reads "Attempt 3"; the number is the only part worth showing.
            parts = details.split()
            if parts and parts[-1].isdigit():
                attempt = int(parts[-1])
            self.session.update_task(task_id, state=RUNNING, detail=details,
                                     attempt=attempt)
        elif event == "TASK_SUCCEEDED" and task_id:
            self.session.update_task(
                task_id, state=SUCCEEDED, detail="",
                elapsed=self._elapsed_for(task_id))
        elif event == "TASK_FAILED" and task_id:
            # A failure may be followed by a retry that succeeds, so this is not
            # necessarily the task's final state; the UI overwrites it if so.
            self.session.update_task(
                task_id, state=FAILED, detail=details,
                elapsed=self._elapsed_for(task_id))

    def _elapsed_for(self, task_id: str) -> Optional[float]:
        start = self._started.get(task_id)
        return round(time.time() - start, 2) if start else None


async def _execute(session: RunSession, plan: ExecutionPlan,
                   max_concurrent: int = 5,
                   uploaded_files: Optional[List[str]] = None,
                   run_context: Optional[Dict[str, Any]] = None) -> None:
    """Run a plan, narrating it onto the session."""
    session.set_plan(plan.plan_id, plan.user_goal, **_plan_payload(plan))

    scheduler, output_manager = build_system(plan, max_concurrent=max_concurrent,
                                             uploaded_files=uploaded_files,
                                             run_context=run_context)
    translator = _EventTranslator(session)
    EventSystem.subscribe(translator)
    try:
        result = await scheduler.run()
    finally:
        EventSystem.unsubscribe(translator)
        # Every MCP server this run started is a subprocess. Left behind they
        # accumulate one per run, each holding a pipe and, for an npx server,
        # a few tens of megabytes.
        try:
            from ..mcp.gateway import shutdown_all
            await shutdown_all()
        except Exception:  # noqa: BLE001 - never fail a finished run on cleanup
            logging.getLogger(__name__).debug(
                "stopping MCP servers failed", exc_info=True)

    # The scheduler is the authority on the final state. Blocked tasks in particular
    # are never announced by an event -- they are the tasks that never ran -- so
    # without this pass they would sit at "pending" forever on screen.
    for task_id in result.blocked_tasks:
        session.update_task(task_id, state=BLOCKED,
                            detail="never ran: a dependency did not succeed")
    # Unsupported tasks are likewise never announced as finished -- they never
    # started. Each carries why, so the screen says what the system cannot do
    # rather than leaving a grey row the user has to interpret.
    gap_by_task = {gap.get("task_id"): gap
                   for gap in (result.capability_gaps or [])}
    for task_id in result.unsupported_tasks:
        gap = gap_by_task.get(task_id) or {}
        if gap.get("caused_by"):
            detail = (f"not possible here: waits on {gap['caused_by']}, "
                      f"which this system cannot do")
        else:
            detail = f"not possible here: cannot do {gap.get('reason', 'this')}"
        session.update_task(task_id, state=UNSUPPORTED, detail=detail)
    for task_id in result.completed_tasks:
        stored = output_manager.get_result(task_id)
        session.update_task(
            task_id, state=SUCCEEDED,
            agent_id=(stored.agent_id if stored else "") or
                     session.tasks.get(task_id, {}).get("agent_id", ""),
            elapsed=round(stored.execution_time, 2) if stored else None)
    for task_id in result.failed_tasks:
        stored = output_manager.get_result(task_id)
        session.update_task(
            task_id, state=FAILED,
            detail=(stored.error if stored and stored.error else
                    session.tasks.get(task_id, {}).get("detail", "")) or "failed",
            elapsed=round(stored.execution_time, 2) if stored else None)

    summary = {
        "plan_id": result.plan_id,
        "status": result.status,
        "completed": len(result.completed_tasks),
        "failed": len(result.failed_tasks),
        "blocked": len(result.blocked_tasks),
        "unsupported": len(result.unsupported_tasks),
        "capability_gaps": list(result.capability_gaps or []),
        "total": len(plan.tasks),
        "total_execution_time": round(result.total_execution_time, 2),
        # Described rather than listed: the screen needs to know which of these
        # the user can actually be handed. An agent's artifact list mixes the
        # files it wrote with the files it read, and both with the records it
        # kept, so the file the person asked for is named explicitly.
        "artifacts": describe_all(
            {artifact
             for stored in output_manager.get_all_results().values()
             for artifact in (stored.artifacts or [])},
            documents=_documents_produced(output_manager),
        ),
    }
    final = result.final_output
    session.finish(summary, None if final is None else str(final))

    # Same place scheduler_main writes, so the two entry points leave the same trail.
    try:
        os.makedirs("outputs", exist_ok=True)
        with open(f"outputs/{plan.plan_id}_result.json", "w", encoding="utf-8") as fh:
            json.dump(result.model_dump(), fh, indent=2, default=str)
    except Exception:
        pass


def _documents_produced(output_manager) -> List[str]:
    """The files the request asked for, as the agents that wrote them report.

    Taken from each result's ``exported_paths`` rather than guessed from
    extensions: that field holds exactly the files an agent produced *because
    the task asked for them*, which is the distinction the screen needs. A run
    whose answer was a PDF should not present it as the eleventh row of a list
    of working files.
    """
    produced: List[str] = []
    for stored in output_manager.get_all_results().values():
        contract = (getattr(stored, "metadata", None) or {}).get("output_contract")
        if not isinstance(contract, dict):
            continue
        for path in contract.get("exported_paths") or []:
            if isinstance(path, str) and path not in produced:
                produced.append(path)
    return produced


async def run_plan_file(session: RunSession, plan_path: str,
                        max_concurrent: int = 5) -> None:
    """Execute a plan JSON from disk."""
    if _run_lock.locked():
        raise RunBusy("A run is already in progress.")
    async with _run_lock:
        path = Path(plan_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        session.reset(goal="", source=str(path.name))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            plan = ExecutionPlan.model_validate(data)
        except Exception as exc:
            session.fail(f"Could not load {path.name}: {type(exc).__name__}: {exc}")
            return

        session.goal = plan.user_goal
        try:
            await _execute(session, plan, max_concurrent=max_concurrent)
        except Exception as exc:
            session.fail(f"{type(exc).__name__}: {exc}")


def _build_brain(on_progress, on_event=None):
    from ..main import AgentBrain
    return AgentBrain(on_progress=on_progress, on_event=on_event)


async def run_goal(session: RunSession, goal: str,
                   max_concurrent: int = 5,
                   uploaded_files: Optional[List[str]] = None) -> None:
    """Plan a free-text goal with the brain, then execute it.

    ``uploaded_files`` are paths the dashboard resolved from upload ids. They are
    named in the log so the run record shows which files it was given, and so a
    later reader can tell "analyse the spreadsheet" apart from a run that found a
    spreadsheet by searching the disk.
    """
    if _run_lock.locked():
        raise RunBusy("A run is already in progress.")
    async with _run_lock:
        session.reset(goal=goal, source="goal")
        for path in uploaded_files or []:
            session.add_log("UPLOAD_ATTACHED", "", Path(path).name,
                            time.strftime("%H:%M:%S"))
        try:
            def on_progress(step: int, total: int, message: str) -> None:
                session.set_phase("planning", f"[{step}/{total}] {message}")

            def on_event(kind: str, message: str) -> None:
                # What the brain read and understood, in the run log: each
                # file's contents in a line, and the request as restated. The
                # person can see what the plan was made from -- and spot it
                # when the brain misread them.
                session.add_log(kind, "", message, time.strftime("%H:%M:%S"))

            session.set_phase("planning", "Starting the brain...")
            # Imported and built on a worker thread, not on the event loop. The
            # first import pulls in the agent catalogue (sympy and friends) and
            # used to pull in torch and matplotlib too: measured at 50 s on a
            # machine short of memory, during which the loop could not answer
            # the dashboard's websocket pings and the page showed
            # "reconnecting" before planning had even begun.
            brain = await asyncio.to_thread(_build_brain, on_progress, on_event)
            plan = await brain.plan(goal, uploads=uploaded_files)
            run_context = brain.run_context()
        except Exception as exc:
            session.fail(f"Planning failed -- {type(exc).__name__}: {exc}")
            return

        # Keep the plan. A run started from the box used to leave nothing behind, so
        # when one failed there was no way to see what the brain had actually decided
        # -- which agent it picked, which tools it asked for, which way the edges
        # pointed. Saving it costs nothing and makes the failure reproducible, and
        # the file then shows up in the dropdown to re-run without re-planning.
        try:
            target = PROJECT_ROOT / "outputs" / "generated_plans" / f"{plan.plan_id}.json"
            plan.save(str(target))
            session.add_log("PLAN_SAVED", "", str(target.relative_to(PROJECT_ROOT)),
                            time.strftime("%H:%M:%S"))
        except Exception as exc:
            session.add_log("PLAN_SAVE_FAILED", "", f"{type(exc).__name__}: {exc}",
                            time.strftime("%H:%M:%S"))

        try:
            await _execute(session, plan, max_concurrent=max_concurrent,
                           uploaded_files=uploaded_files,
                           run_context=run_context)
        except Exception as exc:
            session.fail(f"{type(exc).__name__}: {exc}")
