# multi_agent_brain/scheduler/events.py
"""The scheduler's event tap.

``emit`` is called from the scheduler and the task executor at every point where
something observable happens: a plan starts, an agent is assigned, a task starts,
succeeds, fails or is retried. It printed to stdout and logged, which is all a
terminal run needs.

A live UI needs the same events without screen-scraping stdout, so ``emit`` now also
hands each event to any registered subscriber. Subscribers are additive: with none
registered the behaviour is exactly what it was, so every existing call site and test
is unaffected.

Printing can be turned off with ``set_printing(False)``. A full-screen renderer (the
Rich TUI) draws its own frame, and a stray ``print`` from inside the scheduler tears
that frame apart; the web dashboard, by contrast, leaves printing on so the server
console still shows the run.
"""
import logging
import time
from typing import Callable, List

logger = logging.getLogger("scheduler.events")

#: Callables invoked with (event, task_id, details, timestamp) for every emit.
_subscribers: List[Callable[[str, str, str, str], None]] = []

#: Whether emit writes to stdout. See the module docstring.
_printing: bool = True


class EventSystem:
    @staticmethod
    def emit(event: str, task_id: str = "", details: str = ""):
        timestamp = time.strftime("%H:%M:%S")
        msg = f"[{timestamp}] {event}"
        if task_id: msg += f" {task_id}"
        if details: msg += f" -> {details}"
        if _printing:
            print(msg)
        logger.info(msg)

        # A broken subscriber must not take the run down with it: the scheduler's job
        # is to execute the plan, and a UI that has gone away (a closed browser tab, a
        # cancelled TUI) is not a reason to fail a task that is running fine.
        for subscriber in list(_subscribers):
            try:
                subscriber(event, task_id, details, timestamp)
            except Exception:
                logger.exception("Event subscriber raised; continuing the run.")

    @staticmethod
    def subscribe(subscriber: Callable[[str, str, str, str], None]) -> None:
        """Register a callable to receive every subsequent event."""
        if subscriber not in _subscribers:
            _subscribers.append(subscriber)

    @staticmethod
    def unsubscribe(subscriber: Callable[[str, str, str, str], None]) -> None:
        """Remove a subscriber. Removing one that was never added is not an error."""
        try:
            _subscribers.remove(subscriber)
        except ValueError:
            pass

    @staticmethod
    def clear_subscribers() -> None:
        """Drop every subscriber. Used by tests to isolate runs from each other."""
        _subscribers.clear()

    @staticmethod
    def set_printing(enabled: bool) -> None:
        """Turn stdout printing on or off. Logging is unaffected."""
        global _printing
        _printing = bool(enabled)

    @staticmethod
    def is_printing() -> bool:
        return _printing
