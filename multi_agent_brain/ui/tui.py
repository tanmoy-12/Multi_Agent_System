"""The terminal renderer.

Same RunSession as the web dashboard, drawn with Rich instead of HTML. It reads the
session's state on a timer rather than consuming the event queue: the session already
holds the whole picture, and a full redraw at 8 fps is both simpler and immune to a
dropped message.

Printing from ``EventSystem`` is turned off for the duration -- a stray ``print`` from
inside the scheduler lands in the middle of a Live frame and tears it apart.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import re
import sys
from typing import Optional

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from ..scheduler.events import EventSystem
from .bus import RunSession
from .runner import run_goal, run_plan_file

GLYPH = {
    "pending":   ("\u25cb", "grey39"),
    "running":   ("\u25d0", "yellow"),
    "succeeded": ("\u2713", "green"),
    "failed":    ("\u2715", "red"),
    "blocked":   ("\u2014", "grey50"),
    "unsupported": ("\u2298", "yellow"),
}

BAR_WIDTH = 34

#: A ``**`` that genuinely opens or closes bold: preceded by the start of the line,
#: whitespace or an opening bracket (CommonMark's left-flanking rule, in miniature).
#:
#: The content class is the flat ``[^*\n]+`` deliberately. A cleverer
#: ``\S(?:[^*]*\S)?`` lets its two quantifiers match the same characters, so a long
#: line with an opening ``**`` and no closing one sends the engine through every
#: split -- the first line of a real report hung on it for minutes.
_REAL_BOLD = re.compile(r'(^|[\s(\[{])\*\*([^*\n]+)\*\*(?=[\s).,;:!?\]}]|$)')


def _tame_markdown(text: str) -> str:
    """Stop Python expressions being read as bold.

    The reasoning agent answers ``d/dx of x**3 + 2*x is 3*x**2 + 2``. A markdown
    renderer pairs the two ``**`` and prints ``d/dx of x3 + 2x is 3x2 + 2`` -- it
    silently deletes the exponents, which in an answer about exponents is the worst
    possible corruption. Real bold runs are protected first, then whatever ``**`` and
    ``*`` are left are escaped as the literal operators they are.
    """
    protected: list[str] = []

    def keep(match: re.Match) -> str:
        protected.append(match.group(2))
        return f"{match.group(1)}\x00{len(protected) - 1}\x00"

    text = _REAL_BOLD.sub(keep, text)
    text = text.replace("*", r"\*")
    for index, content in enumerate(protected):
        text = text.replace(f"\x00{index}\x00", f"**{content}**")
    return text


@contextlib.contextmanager
def _quiet_logging(buffer: io.StringIO):
    """Point every stream log handler at ``buffer`` for the duration.

    ``redirect_stdout`` is not enough on its own. ``logging.StreamHandler(sys.stdout)``
    captures the stream object when the handler is built, which happens at import --
    long before the redirect -- so the handler keeps writing to the real terminal and
    shreds the Live frame. The research agent logs a dozen lines per run and made the
    display unreadable. Swapping the stream on each handler catches them wherever the
    handler was created, and the records are kept for the replay afterwards.
    """
    swapped = []
    seen = {logging.getLogger()}
    seen.update(logging.Logger.manager.loggerDict.values())
    for candidate in seen:
        for handler in list(getattr(candidate, "handlers", []) or []):
            stream = getattr(handler, "stream", None)
            if stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
                swapped.append((handler, handler.stream))
                handler.stream = buffer

    # When no handler is configured at all -- which is the case on the plan path,
    # since nothing imports main.py to call setup_logger() -- logging falls back to
    # `logging.lastResort`, a WARNING-level handler that writes straight to stderr.
    # It belongs to no logger, so the sweep above cannot find it, and it is how the
    # analysis agent's failure line kept appearing on top of the frame.
    previous_last_resort = logging.lastResort
    logging.lastResort = logging.StreamHandler(buffer)
    logging.lastResort.setLevel(
        previous_last_resort.level if previous_last_resort else logging.WARNING)
    try:
        yield
    finally:
        logging.lastResort = previous_last_resort
        for handler, original in swapped:
            handler.stream = original


def _bar(done: int, total: int) -> Text:
    if total <= 0:
        return Text("")
    filled = int(round(BAR_WIDTH * done / total))
    bar = Text()
    bar.append("\u2501" * filled, style="yellow")
    bar.append("\u2501" * (BAR_WIDTH - filled), style="grey23")
    return bar


def _render(session: RunSession) -> Group:
    header = Table.grid(expand=True)
    header.add_column(justify="left")
    header.add_column(justify="right")
    status = Text(session.phase, style={
        "idle": "grey50", "planning": "yellow", "executing": "yellow",
        "done": "green", "error": "red",
    }.get(session.phase, "grey50"))
    header.add_row(Text("MULTI-AGENT OS", style="bold"), status)

    blocks = [header, Rule(style="grey23")]

    if session.goal:
        blocks.append(Text(session.goal, style="grey70"))
        blocks.append(Text(""))

    tasks = [session.tasks[t] for t in session.order if t in session.tasks]
    if tasks:
        settled = sum(1 for t in tasks
                      if t["state"] in ("succeeded", "failed", "blocked",
                                        "unsupported"))
        done = sum(1 for t in tasks if t["state"] == "succeeded")
        failed = sum(1 for t in tasks if t["state"] == "failed")
        blocked = sum(1 for t in tasks if t["state"] == "blocked")

        line = Table.grid(expand=True)
        line.add_column(justify="left")
        line.add_column(justify="right")
        counts = f"{done}/{len(tasks)} done"
        if failed:
            counts += f"  \u00b7  {failed} failed"
        if blocked:
            counts += f"  \u00b7  {blocked} blocked"
        unsupported = sum(1 for t in tasks if t["state"] == "unsupported")
        if unsupported:
            counts += f"  \u00b7  {unsupported} not possible here"
        line.add_row(_bar(settled, len(tasks)),
                     Text(f"{counts}   {session.elapsed():.1f}s", style="grey50"))
        blocks.extend([line, Text("")])

        table = Table.grid(padding=(0, 2), expand=True)
        table.add_column(width=1)
        table.add_column(width=4)
        table.add_column(ratio=1)
        table.add_column(justify="right", width=9)
        for task in tasks:
            glyph, colour = GLYPH.get(task["state"], GLYPH["pending"])
            agent = task["agent_id"] or task["agent_type"] or "unassigned"
            label = Text(agent, style="white" if task["state"] != "pending" else "grey42")
            if task["attempt"] > 1:
                label.append(f"  retry {task['attempt']}", style="grey42")
            took = (f"{task['elapsed']:.1f}s" if task["elapsed"] is not None
                    else ("\u2026" if task["state"] == "running" else ""))
            table.add_row(Text(glyph, style=colour),
                          Text(task["task_id"], style="grey50"),
                          label, Text(took, style="grey42"))
            if task["detail"] and task["state"] in ("failed", "blocked",
                                                    "unsupported"):
                table.add_row(Text(""), Text(""),
                              Text(task["detail"][:160],
                                   style="red" if task["state"] == "failed" else "grey42"),
                              Text(""))
        blocks.extend([table, Text("")])

    for entry in session.log[-6:]:
        row = Text()
        row.append(f"{entry['ts']}  ", style="grey30")
        row.append(f"{entry['event']:<16}", style="grey54")
        if entry["task_id"]:
            row.append(f"{entry['task_id']:<4}", style="yellow")
        row.append(entry["details"][:70], style="grey37")
        blocks.append(row)

    if session.error:
        blocks.extend([Text(""), Text(session.error, style="red")])

    return Group(*blocks)


async def _drive(session: RunSession, coro) -> None:
    # Bound to the real stdout before it is redirected, so Rich keeps drawing to the
    # terminal while everything else written during the run is captured.
    console = Console(file=sys.stdout)
    EventSystem.set_printing(False)
    session.attach_loop(asyncio.get_running_loop())
    runner = asyncio.create_task(coro)

    # Agents print their own progress ("[ANALYSIS_AGENT:A1] FAILED ..."). Silencing
    # EventSystem is not enough: any one of those lands mid-frame and splits the Live
    # display in half. They are kept, not discarded, and replayed underneath the
    # final render for anyone who wants them.
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured), \
                contextlib.redirect_stderr(captured), \
                _quiet_logging(captured):
            with Live(_render(session), console=console, refresh_per_second=8,
                      transient=False) as live:
                while not runner.done():
                    live.update(_render(session))
                    await asyncio.sleep(0.12)
                live.update(_render(session))
        await runner
    finally:
        EventSystem.set_printing(True)

    if session.final_output:
        console.print()
        console.print(Rule("Result", style="grey23"))
        console.print()
        try:
            console.print(Markdown(_tame_markdown(session.final_output)))
        except Exception:
            console.print(session.final_output)

    summary = session.summary or {}
    if summary:
        console.print()
        console.print(Text(
            f"{summary.get('completed', 0)} completed  \u00b7  "
            f"{summary.get('failed', 0)} failed  \u00b7  "
            f"{summary.get('blocked', 0)} blocked  \u00b7  "
            f"{summary.get('total_execution_time', 0)}s",
            style="grey50"))

        # A run that wrote a PDF and said nothing about it has not delivered it.
        # In a terminal the path is the handover: it can be opened from here.
        # The file that was asked for is named first and on its own, the way the
        # dashboard shows it, so it is not the eleventh line of a list.
        written = [a for a in summary.get("artifacts", [])
                   if isinstance(a, dict) and a.get("downloadable")]

        def show(items, heading, style):
            console.print()
            console.print(Text(heading, style="grey50"))
            for item in items:
                size = item.get("size")
                detail = f"  ({item.get('kind')}" + (
                    f", {size:,} bytes)" if isinstance(size, int) else ")")
                console.print(Text(f"  {item.get('path')}{detail}", style=style))

        documents = [a for a in written if a.get("role") == "document"]
        rest = [a for a in written if a.get("role") != "document"]
        if documents:
            show(documents, "your file" if len(documents) == 1 else "your files",
                 "default")
        if rest:
            show(rest, "working files" if documents else "files written", "grey37")

    noise = captured.getvalue().strip()
    if noise:
        console.print()
        console.print(Rule("Agent output", style="grey23"))
        console.print(Text(noise, style="grey37"))


def run_tui(goal: Optional[str] = None, plan_path: Optional[str] = None,
            max_concurrent: int = 5) -> None:
    """Render one run in the terminal. Exactly one of goal/plan_path is used."""
    session = RunSession()
    if plan_path:
        coro = run_plan_file(session, plan_path, max_concurrent=max_concurrent)
    else:
        coro = run_goal(session, goal or "", max_concurrent=max_concurrent)
    asyncio.run(_drive(session, coro))
