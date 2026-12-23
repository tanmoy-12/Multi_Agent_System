"""Run plan subtasks against the deterministic engines.

Every engine call is bounded by a timeout and run off the event loop. SymPy is
synchronous and a symbolic integral can spin for minutes on an innocuous-looking
expression, which would otherwise stall the whole scheduler: these agents run in
parallel, and one blocked thread holding the loop stops the others from making
progress too.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Callable, Dict

from .engines import graph_engine, logic_engine, math_engine, numeric_engine
from .schemas import Evidence, Subtask, SubtaskResult

logger = logging.getLogger(__name__)


class EngineTimeout(RuntimeError):
    """Raised when one engine call exceeds its budget."""


def _spawn(fn: Callable[[], Any], loop: asyncio.AbstractEventLoop) -> "asyncio.Future":
    """Run ``fn`` on a daemon thread and deliver the outcome to ``loop``.

    Deliberately not ``asyncio.to_thread``: its executor threads are not daemons and
    are joined when the loop shuts down, so abandoning a runaway SymPy call did not
    actually abandon it -- the process waited for the call it had already given up on.
    That was measured: one pathological integral held teardown for 138 seconds. A
    daemon thread lets the interpreter exit regardless.

    The abandoned call still burns a core until SymPy returns, which only process
    isolation would fix; what matters here is that it no longer blocks the scheduler
    or the three agents running beside it.
    """
    future: "asyncio.Future" = loop.create_future()

    def _set_exception(error: BaseException) -> None:
        if not future.done():       # the waiter may already have timed out
            future.set_exception(error)

    def _set_result(value: Any) -> None:
        if not future.done():
            future.set_result(value)

    def worker() -> None:
        try:
            result = fn()
        except BaseException as exc:  # noqa: BLE001 - relayed to the awaiting task
            # The exception object is passed as an argument, never captured in a
            # closure: `except ... as exc` unbinds `exc` when the block exits, so a
            # lambda reading it raised NameError inside the loop callback whenever the
            # thread got there first. The future then stayed unresolved until the
            # timeout, which looked like a slow engine rather than a lost error -- and
            # it was a race, so it only showed up sometimes.
            loop.call_soon_threadsafe(_set_exception, exc)
        else:
            loop.call_soon_threadsafe(_set_result, result)

    threading.Thread(target=worker, daemon=True,
                     name="reasoning-engine").start()
    return future


async def _run_bounded(fn: Callable[[], Any], timeout: float) -> Any:
    """Run a blocking engine call on a daemon thread under a timeout."""
    loop = asyncio.get_running_loop()
    future = _spawn(fn, loop)
    if timeout <= 0:
        return await future
    try:
        return await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError as exc:
        raise EngineTimeout(
            f"engine call exceeded {timeout:g}s and was abandoned") from exc


def _math_call(inputs: Dict[str, Any]) -> Callable[[], Any]:
    operation = inputs.get("operation", "evaluate")
    expression = str(inputs.get("expression", ""))
    if operation == "equivalence":
        return lambda: math_engine.verify_equivalence(
            str(inputs["left"]), str(inputs["right"]))
    if operation == "verify_value":
        return lambda: math_engine.verify_value(expression, inputs.get("expected"))
    if operation == "derivative":
        return lambda: math_engine.derivative(
            expression, str(inputs.get("symbol", "x")), int(inputs.get("order", 1)))
    if operation == "integral":
        return lambda: math_engine.integrate(expression, str(inputs.get("symbol", "x")))
    if operation == "solve":
        return lambda: math_engine.solve_equation(
            expression, symbol=str(inputs.get("symbol", "x")))
    return lambda: math_engine.evaluate(expression, inputs.get("variables"))


def _logic_call(inputs: Dict[str, Any]) -> Callable[[], Any]:
    operation = inputs.get("operation", "propositional")
    if operation == "smt2":
        return lambda: logic_engine.solve_smt2(str(inputs["smt2"]))
    if operation == "claims":
        return lambda: logic_engine.analyze_claims(list(inputs.get("claims") or []))
    return lambda: logic_engine.check_propositional(
        list(inputs.get("premises") or []), inputs.get("conclusion"))


def _graph_call(inputs: Dict[str, Any]) -> Callable[[], Any]:
    kwargs = {k: v for k, v in inputs.items() if k not in ("operation", "edges")}
    return lambda: graph_engine.analyze(
        edges=inputs.get("edges") or [],
        operation=str(inputs.get("operation", "summary")), **kwargs)


def _stats_call(inputs: Dict[str, Any]) -> Callable[[], Any]:
    operation = inputs.get("operation", "describe")
    if operation == "regression":
        return lambda: numeric_engine.linear_regression(inputs["x"], inputs["y"])
    if operation == "correlation":
        return lambda: numeric_engine.correlation(inputs["x"], inputs["y"])
    return lambda: numeric_engine.describe(inputs.get("values") or [])


_DISPATCH = {
    "math": _math_call,
    "logic": _logic_call,
    "graph": _graph_call,
    "compose": _stats_call,
}


def _evidence_for(subtask: Subtask, output: Any) -> Evidence:
    return Evidence(
        kind="computation",
        source=f"{subtask.kind}_engine",
        detail=f"{subtask.capability} computed by the deterministic engine",
        verified=None,
        confidence=0.9,
        metadata={"subtask": subtask.id},
    )


async def execute_subtask(subtask: Subtask, timeout: float) -> SubtaskResult:
    """Execute one subtask, never raising: a failure is a reported result."""
    started = time.perf_counter()
    builder = _DISPATCH.get(subtask.kind)
    if builder is None:
        return SubtaskResult(
            subtask_id=subtask.id, status="unavailable", classification="unusable",
            error=f"no engine handles subtask kind '{subtask.kind}'",
            duration_ms=0.0)

    try:
        output = await _run_bounded(builder(subtask.inputs), timeout)
    except EngineTimeout as exc:
        logger.warning("[REASONING] subtask %s timed out: %s", subtask.id, exc)
        return SubtaskResult(
            subtask_id=subtask.id, status="error", classification="failed",
            error=str(exc), duration_ms=(time.perf_counter() - started) * 1000)
    except (math_engine.UnsafeExpressionError, logic_engine.LogicError,
            graph_engine.GraphError, numeric_engine.NumericError) as exc:
        return SubtaskResult(
            subtask_id=subtask.id, status="error", classification="failed",
            error=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000)
    except Exception as exc:  # noqa: BLE001 - an engine fault must not kill the agent
        logger.exception("[REASONING] subtask %s raised", subtask.id)
        return SubtaskResult(
            subtask_id=subtask.id, status="error", classification="failed",
            error=f"{type(exc).__name__}: {exc}",
            duration_ms=(time.perf_counter() - started) * 1000)

    return SubtaskResult(
        subtask_id=subtask.id, status="ok", output=output, classification="success",
        evidence=[_evidence_for(subtask, output)],
        duration_ms=(time.perf_counter() - started) * 1000)


async def execute_plan(subtasks, timeout: float) -> Dict[str, SubtaskResult]:
    """Run the plan's subtasks.

    They are run one after another rather than gathered: the subtasks of a single
    reasoning task are few and fast, while four agents already run concurrently above
    this, and spawning more threads here would compete with them for no gain.
    """
    results: Dict[str, SubtaskResult] = {}
    for subtask in subtasks:
        if any(dep not in results or results[dep].status != "ok"
               for dep in subtask.depends_on):
            results[subtask.id] = SubtaskResult(
                subtask_id=subtask.id, status="skipped", classification="failed",
                error="a dependency did not succeed")
            continue
        results[subtask.id] = await execute_subtask(subtask, timeout)
    return results
