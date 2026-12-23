"""Answering direct statistical questions from computed values, without a model.

"What is the average price?" has one correct answer, and it is already in the statistics
dict. Sending it to a language model can only introduce error, cost latency, and produce
a figure that then has to be verified back against the number we started with. So these
questions are matched and answered arithmetically; anything open-ended falls through to
narration.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

# Statistic synonyms -> the key used in analytics.describe_numeric output.
_STATISTIC_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(?:standard deviation|std\.?\s*dev\.?|stdev|std)\b", "std_sample"),
    (r"\bvariance\b", "variance_sample"),
    (r"\b(?:average|mean)\b", "mean"),
    (r"\bmedian\b", "median"),
    (r"\b(?:maximum|max|highest|largest|biggest|peak)\b", "max"),
    (r"\b(?:minimum|min|lowest|smallest)\b", "min"),
    (r"\b(?:sum|total)\b", "sum"),
    (r"\b(?:number of unique|unique|distinct)\b", "unique"),
    (r"\b(?:missing|null|blank|empty)\b", "missing"),
    (r"\bskew(?:ness)?\b", "skewness"),
    (r"\b(?:kurtosis)\b", "kurtosis_excess"),
    (r"\b(?:iqr|interquartile)\b", "iqr"),
    (r"\b(?:q1|first quartile|25th percentile)\b", "q1"),
    (r"\b(?:q3|third quartile|75th percentile)\b", "q3"),
    (r"\b(?:count|how many values|non-?null)\b", "count"),
    (r"\b(?:range)\b", "__range"),
]

_HUMAN_NAMES = {
    "mean": "mean", "median": "median", "std_sample": "sample standard deviation",
    "variance_sample": "sample variance", "max": "maximum", "min": "minimum",
    "sum": "sum", "unique": "number of distinct values", "missing": "missing values",
    "skewness": "skewness", "kurtosis_excess": "excess kurtosis", "iqr": "interquartile range",
    "q1": "first quartile", "q3": "third quartile", "count": "non-null count",
}

_ROW_COUNT_RE = re.compile(
    r"\bhow many (?:rows|records|entries|observations)\b|\b(?:row|record) count\b",
    re.IGNORECASE)
_COLUMN_COUNT_RE = re.compile(
    r"\bhow many (?:columns|fields|variables)\b|\bcolumn count\b", re.IGNORECASE)
_CORRELATION_RE = re.compile(
    r"\bcorrelat\w*\b.*?\bbetween\b\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)\s*[?.]?$",
    re.IGNORECASE)
_DUPLICATE_RE = re.compile(r"\bduplicat\w*\b", re.IGNORECASE)


@dataclass
class DirectAnswer:
    """A question answered from computed values alone."""
    text: str
    value: Any
    statistic: str
    columns: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text, "value": self.value, "statistic": self.statistic,
            "columns": list(self.columns), "evidence": dict(self.evidence),
            "method": "computed",
        }


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def match_column(question: str, columns: List[str]) -> Optional[str]:
    """Find the column a question refers to.

    Longest literal match wins, so "unit price" is preferred over "price" when both
    exist. Fuzzy matching is a last resort and deliberately strict: answering about the
    wrong column is worse than declining to answer.
    """
    question_norm = f" {_normalise(question)} "
    literal: List[Tuple[int, str]] = []
    for column in columns:
        column_norm = _normalise(column)
        if column_norm and f" {column_norm} " in question_norm:
            literal.append((len(column_norm), column))
    if literal:
        literal.sort(reverse=True)
        return literal[0][1]

    best, best_score = None, 0.0
    tokens = [t for t in _normalise(question).split() if len(t) > 2]
    for column in columns:
        column_norm = _normalise(column)
        if not column_norm:
            continue
        for token in tokens:
            score = SequenceMatcher(None, token, column_norm).ratio()
            if score > best_score:
                best, best_score = column, score
    return best if best_score >= 0.86 else None


def detect_statistic(question: str) -> Optional[str]:
    for pattern, key in _STATISTIC_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            return key
    return None


def answer_directly(question: str, statistics: Dict[str, Any]) -> Optional[DirectAnswer]:
    """Answer a direct statistical question, or return None to fall through."""
    if not question or not statistics or "profile" not in statistics:
        return None

    profile = statistics.get("profile") or {}
    descriptive = statistics.get("descriptive_statistics") or {}
    columns = [str(c) for c in (profile.get("column_names") or [])]

    if _ROW_COUNT_RE.search(question):
        rows = int(profile.get("rows") or 0)
        return DirectAnswer(f"The dataset has {rows} rows.", rows, "rows",
                            evidence={"rows": rows})

    if _COLUMN_COUNT_RE.search(question):
        count = int(profile.get("columns") or 0)
        return DirectAnswer(
            f"The dataset has {count} columns: {', '.join(columns[:25])}"
            + ("..." if len(columns) > 25 else "") + ".",
            count, "columns", evidence={"columns": count, "column_names": columns})

    if _DUPLICATE_RE.search(question):
        duplicates = int(profile.get("duplicate_rows") or 0)
        return DirectAnswer(
            f"There are {duplicates} fully duplicated rows.", duplicates,
            "duplicate_rows", evidence={"duplicate_rows": duplicates})

    correlation = _correlation_answer(question, statistics, columns)
    if correlation is not None:
        return correlation

    statistic = detect_statistic(question)
    if statistic is None:
        return None
    column = match_column(question, columns)
    if column is None:
        return DirectAnswer(
            f"No column matching this question was found, so the "
            f"{_HUMAN_NAMES.get(statistic, statistic)} could not be computed. "
            f"Available columns: {', '.join(columns[:25])}"
            + ("..." if len(columns) > 25 else "") + ".",
            None, statistic, [], {"available_columns": columns})

    if statistic == "missing":
        missing = (profile.get("missing_by_column") or {}).get(column)
        if missing is None:
            return None
        rows = int(profile.get("rows") or 0)
        share = f" ({int(missing) / rows:.1%} of rows)" if rows else ""
        return DirectAnswer(
            f"Column '{column}' has {int(missing)} missing values{share}.",
            int(missing), "missing", [column],
            {"column": column, "missing": int(missing), "rows": rows})

    stats = descriptive.get(column)
    if stats is None:
        # The column exists but is not numeric, which is itself the answer.
        if column in (profile.get("categorical_columns") or []):
            return DirectAnswer(
                f"Column '{column}' is not numeric, so a "
                f"{_HUMAN_NAMES.get(statistic, statistic)} cannot be computed for it.",
                None, statistic, [column],
                {"column": column, "dtype": (profile.get("dtypes") or {}).get(column)})
        return None

    if statistic == "__range":
        low, high = stats.get("min"), stats.get("max")
        if low is None or high is None:
            return None
        return DirectAnswer(
            f"Column '{column}' ranges from {low} to {high} "
            f"(a span of {round(high - low, 6)}).",
            [low, high], "range", [column],
            {"column": column, "min": low, "max": high})

    if statistic not in stats:
        return None
    value = stats[statistic]
    if value is None:
        return DirectAnswer(
            f"The {_HUMAN_NAMES.get(statistic, statistic)} of '{column}' could not be "
            f"computed from {stats.get('count')} value(s).",
            None, statistic, [column], {"column": column, "count": stats.get("count")})

    return DirectAnswer(
        f"The {_HUMAN_NAMES.get(statistic, statistic)} of '{column}' is {value} "
        f"(computed from {stats.get('count')} non-null values).",
        value, statistic, [column],
        {"column": column, statistic: value, "count": stats.get("count")})


def _correlation_answer(question: str, statistics: Dict[str, Any],
                        columns: List[str]) -> Optional[DirectAnswer]:
    match = _CORRELATION_RE.search(question)
    if not match:
        return None
    correlations = statistics.get("correlations") or {}
    if not correlations.get("available"):
        return None

    left = match_column(match.group(1), columns)
    right = match_column(match.group(2), columns)
    if not left or not right or left == right:
        return None

    for pair in correlations.get("strongest_pairs") or []:
        if set(pair.get("columns", [])) == {left, right}:
            r = pair.get("pearson")
            n = pair.get("paired_observations")
            caveat = ("" if pair.get("reliable") else
                      " This estimate is unreliable at this sample size.")
            return DirectAnswer(
                f"The Pearson correlation between '{left}' and '{right}' is {r} "
                f"(Spearman {pair.get('spearman')}, n = {n}). Correlation shows "
                f"association, not causation.{caveat}",
                r, "pearson_correlation", [left, right], dict(pair))
    return None
