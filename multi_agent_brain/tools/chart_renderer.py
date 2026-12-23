# multi_agent_brain/tools/chart_renderer.py
"""Draw a chart to a PNG file.

The analysis agent can tell you a column is skewed and give you the skewness. A
histogram shows it in one glance, and a report that claims a trend without a picture
of it asks the reader to take the trend on trust. This is also the piece
``document_export`` needs before a generated report can contain a figure.

matplotlib is already required -- it draws the planner's dependency graph -- so this
adds nothing. The Agg backend is selected before pyplot is imported: on a machine
with no display, the default backend tries to open a window and the process dies,
and inside the scheduler that would take a worker thread with it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from ..config import settings
from .base import BaseTool, tool_error

CHART_TYPES = ("line", "bar", "barh", "scatter", "pie", "histogram", "area", "box")
MAX_POINTS = 20_000

#: Colour-blind-safe and legible on white; chosen once so every chart the system
#: produces looks like it came from the same system.
_PALETTE = ["#4269d0", "#efb118", "#ff725c", "#6cc5b0", "#3ca951",
            "#ff8ab7", "#a463f2", "#97bbf5", "#9c6b4e", "#9498a0"]


class ChartRendererTool(BaseTool):
    tool_id = "chart_renderer"
    name = "Chart Renderer"
    description = (
        "Draws a chart as a PNG. Types: line, bar, barh, scatter, pie, histogram, "
        "area, box. Give 'values' (and optionally 'labels'), or 'series' for "
        "several lines. Returns the image path."
    )
    side_effects = ("writes_file",)

    parameters = {
        "type": "object",
        "properties": {
            "chart_type": {"type": "string", "enum": list(CHART_TYPES),
                           "description": "Default line."},
            "values": {"type": "array", "description": "Numbers to plot."},
            "labels": {"type": "array",
                       "description": "Category or x-axis labels, one per value."},
            "series": {"type": "object",
                       "description": "Named series: {'2024': [1,2], '2025': [2,3]}. "
                                      "Use instead of 'values' for several lines."},
            "title": {"type": "string", "description": "Chart title."},
            "x_label": {"type": "string", "description": "X-axis label."},
            "y_label": {"type": "string", "description": "Y-axis label."},
            "filename": {"type": "string", "description": "Output .png path or name."},
            "output_dir": {"type": "string", "description": "Directory to write into."},
            "bins": {"type": "integer", "description": "Histogram bins. Default 20."},
        },
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        chart_type = str(arguments.get("chart_type") or "line").lower()
        if chart_type not in CHART_TYPES:
            return tool_error(
                f"chart_type must be one of {', '.join(CHART_TYPES)}; "
                f"got {chart_type!r}")

        series = arguments.get("series")
        values = arguments.get("values")
        if series is not None and not isinstance(series, dict):
            return tool_error("'series' must be an object of name -> list of numbers")
        if not series and not values:
            return tool_error("give 'values' (a list of numbers) or 'series'")

        try:
            named = self._numeric_series(series, values)
        except ValueError as exc:
            return tool_error(str(exc))

        total = sum(len(v) for v in named.values())
        if total == 0:
            return tool_error("there are no numbers to plot")
        if total > MAX_POINTS:
            return tool_error(f"{total} points is more than the {MAX_POINTS} limit; "
                              "aggregate the data first")

        labels = [str(x) for x in (arguments.get("labels") or [])]
        if chart_type in ("pie", "bar", "barh") and len(named) > 1 and not labels:
            return tool_error(f"a {chart_type} chart takes one series, "
                              f"or 'labels' to distinguish them")

        target = self._target_path(arguments)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return tool_error(f"cannot create {target.parent}: {exc}",
                              "EXECUTION_ERROR")

        try:
            self._draw(chart_type, named, labels, arguments, target)
        except Exception as exc:
            return tool_error(f"drawing failed: {type(exc).__name__}: {exc}",
                              "EXECUTION_ERROR")

        return {
            "path": str(target),
            "absolute_path": str(target.resolve()),
            "chart_type": chart_type,
            "series": list(named),
            "points": total,
            "bytes": target.stat().st_size if target.exists() else 0,
        }

    # ---- helpers ---------------------------------------------------------

    @staticmethod
    def _numeric_series(series, values) -> Dict[str, List[float]]:
        def numbers(raw, where: str) -> List[float]:
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"{where} must be a list of numbers")
            out: List[float] = []
            for item in raw:
                if isinstance(item, bool) or item is None:
                    raise ValueError(f"{where} contains a non-number: {item!r}")
                try:
                    out.append(float(item))
                except (TypeError, ValueError):
                    raise ValueError(f"{where} contains a non-number: {item!r}")
            return out

        if series:
            return {str(name): numbers(points, f"series[{name!r}]")
                    for name, points in series.items()}
        return {"series": numbers(values, "'values'")}

    @staticmethod
    def _target_path(arguments: Dict[str, Any]) -> Path:
        raw = str(arguments.get("filename") or "").strip() or "chart.png"
        candidate = Path(raw)
        if candidate.suffix.lower() != ".png":
            candidate = candidate.with_suffix(".png")
        if candidate.is_absolute():
            return candidate
        base = Path(str(arguments.get("output_dir")
                        or getattr(settings, "CHART_OUTPUT_DIR", "outputs/charts")))
        return base / candidate

    @staticmethod
    def _draw(chart_type, named, labels, arguments, target: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")           # before pyplot; see the module docstring
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(figsize=(9, 5), dpi=140)
        try:
            names = list(named)
            first = named[names[0]]

            if chart_type == "pie":
                slices = labels[:len(first)] or [str(i + 1) for i in range(len(first))]
                axes.pie(first, labels=slices, autopct="%1.1f%%",
                         colors=_PALETTE[:len(first)], startangle=90,
                         wedgeprops={"edgecolor": "white", "linewidth": 1.2})
                axes.axis("equal")
            elif chart_type == "histogram":
                bins = int(arguments.get("bins") or 20)
                for index, name in enumerate(names):
                    axes.hist(named[name], bins=max(1, min(bins, 200)),
                              color=_PALETTE[index % len(_PALETTE)],
                              alpha=0.75 if len(names) > 1 else 1.0,
                              label=name, edgecolor="white")
            elif chart_type == "box":
                axes.boxplot([named[n] for n in names], tick_labels=names)
            elif chart_type in ("bar", "barh"):
                ticks = labels[:len(first)] or [str(i + 1) for i in range(len(first))]
                plot = axes.bar if chart_type == "bar" else axes.barh
                plot(ticks, first, color=_PALETTE[0])
                if chart_type == "bar" and max(len(t) for t in ticks) > 6:
                    axes.tick_params(axis="x", rotation=30)
            elif chart_type == "scatter":
                for index, name in enumerate(names):
                    points = named[name]
                    x = ([float(v) for v in labels[:len(points)]]
                         if labels and _all_numeric(labels)
                         else list(range(len(points))))
                    axes.scatter(x, points, label=name, s=28,
                                 color=_PALETTE[index % len(_PALETTE)])
            else:  # line, area
                for index, name in enumerate(names):
                    points = named[name]
                    x = labels[:len(points)] or list(range(len(points)))
                    colour = _PALETTE[index % len(_PALETTE)]
                    axes.plot(x, points, label=name, color=colour, linewidth=2)
                    if chart_type == "area":
                        axes.fill_between(range(len(points)), points, alpha=0.25,
                                          color=colour)
                if labels and len(labels) > 8:
                    axes.tick_params(axis="x", rotation=30)

            if arguments.get("title"):
                axes.set_title(str(arguments["title"]), fontsize=13, pad=12)
            if arguments.get("x_label"):
                axes.set_xlabel(str(arguments["x_label"]))
            if arguments.get("y_label"):
                axes.set_ylabel(str(arguments["y_label"]))
            if len(names) > 1 and chart_type not in ("pie", "box", "bar", "barh"):
                axes.legend(frameon=False)
            if chart_type not in ("pie",):
                axes.spines["top"].set_visible(False)
                axes.spines["right"].set_visible(False)
                axes.grid(axis="y", alpha=0.25, linewidth=0.6)
                axes.set_axisbelow(True)

            figure.tight_layout()
            figure.savefig(target, format="png", bbox_inches="tight")
        finally:
            # Figures are global state in pyplot; one left open per chart is a leak
            # that eventually warns and then exhausts memory in a long run.
            plt.close(figure)


def _all_numeric(items) -> bool:
    try:
        [float(i) for i in items]
        return True
    except (TypeError, ValueError):
        return False
