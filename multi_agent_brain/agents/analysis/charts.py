"""Which charts a dataset actually warrants, decided from the computed statistics.

A data analysis agent that reports a skewness of 2.4 and draws nothing is asking the
reader to take the shape of the distribution on trust. But a chart of everything is
worse than none: a bar chart of 4,000 distinct order ids is noise with axes.

So the choice is deterministic and made from figures that were already computed:

* a **bar chart** of a categorical column, only when it has few enough distinct
  values to read and more than one to compare;
* a **histogram** of the numeric column whose distribution is least symmetric,
  because that is the one a table of quartiles describes worst;
* a **scatter** of the most strongly correlated pair, because a correlation
  coefficient is the one statistic most often produced by a shape that is not a
  line at all.

Nothing here asks a model what to draw. Every chart names the statistic it came
from, so a figure in the report can be traced back the same way a number can.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

#: A bar chart of more categories than this is unreadable; of fewer than two,
#: pointless.
MIN_CATEGORIES = 2
MAX_CATEGORIES = 12

#: Below this the scatter would be showing a relationship the statistics do not
#: claim exists.
MIN_CORRELATION = 0.5

#: Enough to show a shape, few enough to stay legible.
HISTOGRAM_BINS = 20

#: A table gets at most this many charts, and a run at most the second.
MAX_CHARTS_PER_TABLE = 3
MAX_CHARTS_TOTAL = 6

#: Fewer rows than this and a histogram is a bar chart with the labels hidden.
MIN_ROWS_FOR_HISTOGRAM = 12

#: Scatter points are capped so a 200k-row table does not render a black square.
MAX_SCATTER_POINTS = 2_000


@dataclass
class ChartSpec:
    """One chart, as arguments for the ``chart_renderer`` tool."""
    chart_type: str
    title: str
    arguments: Dict[str, Any]
    #: What the picture says, in words, for the report body.
    caption: str
    #: The statistic this was derived from, so a figure can be traced like a number.
    grounded_in: str
    table: str = ""
    path: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {"chart_type": self.chart_type, "title": self.title,
                "caption": self.caption, "grounded_in": self.grounded_in,
                "table": self.table, "path": self.path}


def _finite(values) -> List[float]:
    out: List[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number and number not in (float("inf"), float("-inf")):
            out.append(number)
    return out


def _categorical_chart(statistics: Dict[str, Any]) -> Optional[ChartSpec]:
    """A bar chart of the clearest categorical breakdown, if there is one."""
    candidates = statistics.get("categorical_top_values")
    if not isinstance(candidates, dict):
        return None

    best: Optional[Tuple[str, Dict[str, Any]]] = None
    for column, summary in candidates.items():
        if not isinstance(summary, dict):
            continue
        counts = summary.get("top_values")
        distinct = summary.get("distinct")
        if not isinstance(counts, dict) or not counts:
            continue
        if not isinstance(distinct, int):
            continue
        if not MIN_CATEGORIES <= distinct <= MAX_CATEGORIES:
            continue
        # Prefer the column whose categories are most evenly spread: a column that
        # is 99% one value says less than one that splits the rows.
        if best is None or summary.get("top_share", 1.0) < best[1].get("top_share", 1.0):
            best = (str(column), summary)

    if best is None:
        return None

    column, summary = best
    counts = {str(k): v for k, v in summary["top_values"].items()}
    values = _finite(counts.values())
    if len(values) != len(counts) or not values:
        return None

    leader = max(counts, key=lambda k: counts[k])
    return ChartSpec(
        chart_type="bar",
        title=f"Rows by {column}",
        arguments={"chart_type": "bar", "values": values, "labels": list(counts),
                   "title": f"Rows by {column}", "x_label": column,
                   "y_label": "rows"},
        caption=(f"{column} splits the rows across {summary['distinct']} values; "
                 f"{leader} is the largest at {counts[leader]} "
                 f"({summary.get('top_share', 0):.0%} of rows)."),
        grounded_in=f"categorical_top_values.{column}",
    )


def _histogram_chart(statistics: Dict[str, Any], frame) -> Optional[ChartSpec]:
    """A histogram of the least symmetric numeric column."""
    descriptive = statistics.get("descriptive_statistics")
    if not isinstance(descriptive, dict) or frame is None:
        return None

    best: Optional[Tuple[str, float, Dict[str, Any]]] = None
    for column, summary in descriptive.items():
        if not isinstance(summary, dict):
            continue
        count = summary.get("count")
        if not isinstance(count, int) or count < MIN_ROWS_FOR_HISTOGRAM:
            continue
        if summary.get("unique") in (0, 1):
            continue
        try:
            skew = abs(float(summary.get("skewness") or 0.0))
        except (TypeError, ValueError):
            skew = 0.0
        if best is None or skew > best[1]:
            best = (str(column), skew, summary)

    if best is None:
        return None

    column, skew, summary = best
    if column not in getattr(frame, "columns", []):
        return None
    values = _finite(frame[column].dropna().tolist())
    if len(values) < MIN_ROWS_FOR_HISTOGRAM:
        return None

    shape = ("roughly symmetric" if skew < 0.5
             else "moderately skewed" if skew < 1.0 else "strongly skewed")
    return ChartSpec(
        chart_type="histogram",
        title=f"Distribution of {column}",
        arguments={"chart_type": "histogram", "values": values,
                   "bins": HISTOGRAM_BINS, "title": f"Distribution of {column}",
                   "x_label": column, "y_label": "rows"},
        caption=(f"{column} runs from {summary.get('min')} to {summary.get('max')} "
                 f"with a median of {summary.get('median')}; the distribution is "
                 f"{shape} (skewness {skew:.2f})."),
        grounded_in=f"descriptive_statistics.{column}",
    )


def _scatter_chart(statistics: Dict[str, Any], frame) -> Optional[ChartSpec]:
    """A scatter of the most strongly correlated pair of columns."""
    correlations = statistics.get("correlations")
    if not isinstance(correlations, dict) or frame is None:
        return None
    matrix = correlations.get("pearson_matrix")
    if not isinstance(matrix, dict) or not matrix:
        return None

    best: Optional[Tuple[str, str, float]] = None
    for left, row in matrix.items():
        if not isinstance(row, dict):
            continue
        for right, value in row.items():
            if str(left) >= str(right):      # each pair once, never a column with itself
                continue
            try:
                coefficient = float(value)
            except (TypeError, ValueError):
                continue
            if coefficient != coefficient:
                continue
            if abs(coefficient) < MIN_CORRELATION:
                continue
            if best is None or abs(coefficient) > abs(best[2]):
                best = (str(left), str(right), coefficient)

    if best is None:
        return None

    left, right, coefficient = best
    columns = list(getattr(frame, "columns", []))
    if left not in columns or right not in columns:
        return None

    pairs = frame[[left, right]].dropna()
    if pairs.empty:
        return None
    if len(pairs) > MAX_SCATTER_POINTS:
        pairs = pairs.iloc[:MAX_SCATTER_POINTS]

    xs = _finite(pairs[left].tolist())
    ys = _finite(pairs[right].tolist())
    if len(xs) != len(ys) or len(xs) < 3:
        return None

    direction = "rises with" if coefficient > 0 else "falls as"
    return ChartSpec(
        chart_type="scatter",
        title=f"{right} against {left}",
        arguments={"chart_type": "scatter", "values": ys,
                   "labels": [str(x) for x in xs],
                   "title": f"{right} against {left}",
                   "x_label": left, "y_label": right},
        caption=(f"{right} {direction} {left} with a Pearson correlation of "
                 f"{coefficient:.2f} over {len(xs)} rows. Correlation is not "
                 f"causation, and the shape in the plot is what the coefficient "
                 f"summarises."),
        grounded_in=f"correlations.pearson_matrix.{left}.{right}",
    )


def plan_charts(table_name: str, statistics: Dict[str, Any], frame=None, *,
                limit: int = MAX_CHARTS_PER_TABLE) -> List[ChartSpec]:
    """The charts this table warrants, best first. Possibly none."""
    if not isinstance(statistics, dict) or statistics.get("error"):
        return []

    specs: List[ChartSpec] = []
    for builder in (_categorical_chart,
                    lambda stats: _histogram_chart(stats, frame),
                    lambda stats: _scatter_chart(stats, frame)):
        try:
            spec = builder(statistics)
        except Exception:
            # A chart is a courtesy. Never let one stop an analysis that is done.
            spec = None
        if spec is not None:
            spec.table = table_name
            specs.append(spec)
        if len(specs) >= limit:
            break
    return specs


def chart_block(specs: List[ChartSpec]) -> str:
    """The figures as markdown, for the report. Empty when nothing was drawn."""
    drawn = [spec for spec in specs if spec.path]
    if not drawn:
        return ""
    lines = ["## Figures", ""]
    for index, spec in enumerate(drawn, start=1):
        label = f"Figure {index}. {spec.title}"
        if spec.table:
            label += f" ({spec.table})"
        lines.append(f"![{label}]({spec.path})")
        lines.append("")
        lines.append(f"*{label} -- {spec.caption}*")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
