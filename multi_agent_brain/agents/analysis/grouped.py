"""Per-group aggregates: the question the statistics profile cannot answer.

``answer_directly`` answers "what is the average order value" from figures already
computed. Asked "what is the average order value **by region**", it matches the same
words, finds the same column, and returns the overall mean -- the right statistic
for the wrong question, stated with no hint that the grouping was dropped. That is
the worst kind of wrong answer, because nothing in it looks wrong.

SQL answers it exactly. The question is parsed deterministically and the statement
is **built here**, never written by a model: a 7B model writing SQL produces a
confidently wrong number as readily as a right one, and a number from a query nobody
can check is no better than a guess. The statement is returned alongside the rows so
a reader can check the arithmetic the same way they would check a cited quote.

Only columns that exist in the loaded table are ever named, so the SQL contains no
text taken from the question.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

#: SQL aggregate per statistic word. ``median`` is absent on purpose: sqlite has no
#: median, and faking one with a window function would be a different statistic
#: under the same name.
_AGGREGATES: List[Tuple[str, str, str]] = [
    (r"\b(?:average|mean)\b", "AVG", "average"),
    (r"\b(?:total|sum|sum\s+of)\b", "SUM", "total"),
    (r"\b(?:count|number\s+of|how\s+many)\b", "COUNT", "count"),
    (r"\b(?:max|maximum|highest|largest|biggest|top)\b", "MAX", "maximum"),
    (r"\b(?:min|minimum|lowest|smallest)\b", "MIN", "minimum"),
]

#: "by region", "per customer", "for each country", "grouped by status",
#: "across regions", "broken down by team".
_GROUPING_RE = re.compile(
    r"\b(?:by|per|for\s+each|grouped\s+by|group\s+by|across|broken\s+down\s+by)\s+"
    r"(?:the\s+|each\s+|every\s+)?([A-Za-z][\w ]{0,40})",
    re.IGNORECASE)

#: A group-by over this many groups is a listing, not an answer.
MAX_GROUPS = 50

#: Returned rows. Enough to see the shape, few enough to read.
DEFAULT_LIMIT = 25


@dataclass
class GroupedAnswer:
    """One aggregate per group, with the statement that produced it."""
    aggregate: str                      # AVG, SUM, ...
    aggregate_word: str                 # "average", "total", ...
    value_column: str
    group_column: str
    sql: str
    rows: List[Dict[str, Any]] = field(default_factory=list)
    truncated: bool = False

    @property
    def answer(self) -> str:
        if not self.rows:
            return (f"No rows were returned for the {self.aggregate_word} of "
                    f"'{self.value_column}' by '{self.group_column}'.")
        head = self.rows[0]
        keys = list(head)
        leader, figure = head.get(keys[0]), head.get(keys[-1])
        shown = ", ".join(
            f"{row.get(keys[0])}: {_round(row.get(keys[-1]))}" for row in self.rows[:8])
        more = f", and {len(self.rows) - 8} more" if len(self.rows) > 8 else ""
        return (f"The {self.aggregate_word} of '{self.value_column}' by "
                f"'{self.group_column}' is highest for {leader} at "
                f"{_round(figure)}. Full breakdown: {shown}{more}.")

    def as_dict(self) -> Dict[str, Any]:
        return {"aggregate": self.aggregate, "statistic": self.aggregate_word,
                "value_column": self.value_column,
                "group_column": self.group_column, "sql": self.sql,
                "rows": list(self.rows), "truncated": self.truncated,
                "answer": self.answer}

    def chart_arguments(self) -> Optional[Dict[str, Any]]:
        """A bar chart of the breakdown, when it is small enough to read."""
        if not self.rows or len(self.rows) > 12:
            return None
        keys = list(self.rows[0])
        labels, values = [], []
        for row in self.rows:
            try:
                values.append(float(row.get(keys[-1])))
            except (TypeError, ValueError):
                return None
            labels.append(str(row.get(keys[0])))
        title = (f"{self.aggregate_word.title()} {self.value_column} "
                 f"by {self.group_column}")
        return {"chart_type": "bar", "values": values, "labels": labels,
                "title": title, "x_label": self.group_column,
                "y_label": f"{self.aggregate_word} {self.value_column}"}


def _round(value: Any) -> Any:
    return round(value, 4) if isinstance(value, float) else value


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _match_column(phrase: str, columns: List[str]) -> Optional[str]:
    """The column the phrase names, by exact then token match. None if ambiguous."""
    target = _normalise(phrase)
    if not target:
        return None

    normalised = {column: _normalise(column) for column in columns}
    for column, name in normalised.items():
        if name == target:
            return column

    # The phrase is a run of words after "by"; the column may be its first word.
    words = target.split()
    for size in range(min(len(words), 4), 0, -1):
        head = " ".join(words[:size])
        hits = [column for column, name in normalised.items() if name == head]
        if len(hits) == 1:
            return hits[0]

    hits = [column for column, name in normalised.items()
            if name and (name in target or target in name)]
    return hits[0] if len(hits) == 1 else None


def detect_grouping(question: str, statistics: Dict[str, Any]
                    ) -> Optional[Tuple[str, str, str, str]]:
    """``(aggregate, word, value_column, group_column)``, or None.

    None means this is not a per-group question, or the columns it names cannot be
    identified -- in which case guessing would answer a question nobody asked.
    """
    if not question or not isinstance(statistics, dict):
        return None

    grouping = _GROUPING_RE.search(question)
    if not grouping:
        return None

    profile = statistics.get("profile") or {}
    descriptive = statistics.get("descriptive_statistics") or {}
    columns = [str(c) for c in (profile.get("column_names") or [])]
    if not columns:
        return None

    group_column = _match_column(grouping.group(1), columns)
    if group_column is None:
        return None

    aggregate = word = None
    for pattern, sql_function, label in _AGGREGATES:
        if re.search(pattern, question, re.IGNORECASE):
            aggregate, word = sql_function, label
            break
    if aggregate is None:
        return None

    # The value column is looked for in the text before the grouping phrase, so
    # "average amount by region" does not match "region" as the value column.
    before = question[:grouping.start()]
    numeric = [c for c in columns if c in descriptive and c != group_column]
    value_column = _match_column(before, numeric) if numeric else None

    if value_column is None:
        if aggregate == "COUNT":
            # "how many orders per region" needs no value column.
            return (aggregate, word, "*", group_column)
        if len(numeric) == 1:
            value_column = numeric[0]
        else:
            return None

    return (aggregate, word, value_column, group_column)


def build_sql(aggregate: str, value_column: str, group_column: str, table: str,
              limit: int = DEFAULT_LIMIT) -> str:
    """The statement, with every identifier quoted. No question text reaches it."""
    def quoted(name: str) -> str:
        return '"' + str(name).replace('"', '""') + '"'

    target = "*" if value_column == "*" else quoted(value_column)
    alias = quoted(f"{aggregate.lower()}_{'rows' if value_column == '*' else value_column}")
    return (f"SELECT {quoted(group_column)}, {aggregate}({target}) AS {alias} "
            f"FROM {quoted(table)} "
            f"GROUP BY {quoted(group_column)} "
            f"ORDER BY 2 DESC "
            f"LIMIT {int(limit)}")
