"""Deterministic statistics over tabular data.

Everything in this module is computed, never generated. The language model downstream is
only allowed to narrate the numbers produced here, and every figure it prints is checked
back against this output, so these functions are the single source of numeric truth.

Each result carries the sample size it was computed from. A correlation over eight rows
and one over eight thousand are not the same claim, and a report that hides the difference
invites a confident conclusion from almost no evidence.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Below this many paired observations a correlation is reported but marked unreliable.
MIN_CORRELATION_SAMPLE = 30
# Correlating hundreds of columns produces an unreadable matrix and mostly noise.
MAX_CORRELATION_COLUMNS = 40
MAX_CATEGORICAL_LEVELS = 15


def json_safe(value: Any) -> Any:
    """Convert NumPy/pandas scalars into JSON-serialisable Python values.

    Order matters here: containers are handled before any null test, because calling
    pd.isna on a list or array returns an elementwise array, and using that in a boolean
    context raises instead of answering the question.
    """
    import numpy as np
    import pandas as pd

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, pd.Series):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is None or value is pd.NaT:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if math.isfinite(number) else None


def profile_table(df) -> Dict[str, Any]:
    numeric = df.select_dtypes(include="number")
    datetimes = df.select_dtypes(include=["datetime", "datetimetz"])
    other = df.select_dtypes(exclude=["number", "datetime", "datetimetz"])
    total_cells = int(df.shape[0] * df.shape[1]) or 1
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
        "missing_by_column": {str(k): int(v) for k, v in df.isna().sum().items()},
        "missing_fraction_overall": _round(float(df.isna().sum().sum()) / total_cells, 4),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": [str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1],
        "numeric_columns": [str(c) for c in numeric.columns],
        "datetime_columns": [str(c) for c in datetimes.columns],
        "categorical_columns": [str(c) for c in other.columns],
    }


def describe_numeric(df) -> Dict[str, Any]:
    """Descriptive statistics per numeric column."""
    import pandas as pd

    numeric = df.select_dtypes(include="number")
    result: Dict[str, Any] = {}
    for column in numeric.columns:
        series = pd.to_numeric(numeric[column], errors="coerce").dropna()
        if series.empty:
            continue
        count = int(series.count())
        mean = float(series.mean())
        std = float(series.std(ddof=1)) if count > 1 else None

        entry: Dict[str, Any] = {
            "count": count,
            "missing": int(len(df) - count),
            "mean": _round(mean),
            "median": _round(float(series.median())),
            "std_sample": _round(std),
            "variance_sample": _round(float(series.var(ddof=1))) if count > 1 else None,
            "min": _round(float(series.min())),
            "max": _round(float(series.max())),
            "q1": _round(float(series.quantile(0.25))),
            "q3": _round(float(series.quantile(0.75))),
            "sum": _round(float(series.sum())),
            "unique": int(series.nunique()),
            "zeros": int((series == 0).sum()),
            "negatives": int((series < 0).sum()),
        }
        entry["iqr"] = (_round(entry["q3"] - entry["q1"])
                        if entry["q1"] is not None and entry["q3"] is not None else None)

        # Skewness and kurtosis are the standardised third and fourth moments. The
        # previous implementation used sign(mean - median) * (std / mean), which is a
        # signed coefficient of variation, not skewness: it returned NaN whenever the
        # mean was zero, exploded as the mean approached zero (44722 for data whose true
        # skewness is 0), and was wrong by a factor of six on left-skewed samples.
        entry["skewness"] = _round(float(series.skew())) if count >= 3 else None
        entry["kurtosis_excess"] = _round(float(series.kurt())) if count >= 4 else None
        entry["coefficient_of_variation"] = (
            _round(std / mean) if std is not None and mean not in (0, None) else None)
        result[str(column)] = entry
    return result


def describe_datetime(df) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for column in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        series = df[column].dropna()
        if series.empty:
            continue
        span = series.max() - series.min()
        result[str(column)] = {
            "count": int(series.count()),
            "min": series.min().isoformat(),
            "max": series.max().isoformat(),
            "span_days": _round(float(span.total_seconds()) / 86400.0, 3),
            "unique": int(series.nunique()),
        }
    return result


def describe_categorical(df) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    excluded = ["number", "datetime", "datetimetz"]
    for column in df.select_dtypes(exclude=excluded).columns:
        series = df[column].astype("string")
        counts = series.value_counts(dropna=True)
        total = int(counts.sum())
        top = counts.head(MAX_CATEGORICAL_LEVELS)
        result[str(column)] = {
            "distinct": int(series.nunique(dropna=True)),
            "missing": int(series.isna().sum()),
            "top_values": {str(k): int(v) for k, v in top.items()},
            "top_share": _round(float(top.iloc[0]) / total, 4) if total and len(top) else None,
            "truncated": bool(len(counts) > MAX_CATEGORICAL_LEVELS),
        }
    return result


def correlations(df) -> Dict[str, Any]:
    """Pearson and Spearman correlations with the sample size behind them."""
    numeric = df.select_dtypes(include="number")
    # A constant column has no variance, so its correlation is undefined rather than zero.
    usable = [c for c in numeric.columns if numeric[c].nunique(dropna=True) > 1]
    if len(usable) < 2:
        return {"available": False,
                "reason": "fewer than two numeric columns with variation"}

    truncated = False
    if len(usable) > MAX_CORRELATION_COLUMNS:
        usable = usable[:MAX_CORRELATION_COLUMNS]
        truncated = True

    subset = numeric[usable]
    pearson = subset.corr(method="pearson")
    spearman = subset.corr(method="spearman")

    pairs: List[Dict[str, Any]] = []
    columns = list(subset.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1:]:
            paired = int(subset[[left, right]].dropna().shape[0])
            value = pearson.loc[left, right]
            if value is None or not math.isfinite(float(value)):
                continue
            pairs.append({
                "columns": [str(left), str(right)],
                "pearson": _round(float(value), 4),
                "spearman": _round(float(spearman.loc[left, right]), 4),
                "paired_observations": paired,
                "reliable": paired >= MIN_CORRELATION_SAMPLE,
            })
    pairs.sort(key=lambda p: abs(p["pearson"] or 0), reverse=True)

    return {
        "available": True,
        "truncated_to_columns": usable if truncated else None,
        "pearson_matrix": {str(k): {str(k2): _round(float(v2), 4)
                                    for k2, v2 in v.items()}
                           for k, v in pearson.to_dict().items()},
        "spearman_matrix": {str(k): {str(k2): _round(float(v2), 4)
                                     for k2, v2 in v.items()}
                            for k, v in spearman.to_dict().items()},
        "strongest_pairs": pairs[:20],
        "note": ("Correlation measures association, not causation. Values from fewer "
                 f"than {MIN_CORRELATION_SAMPLE} paired observations are marked "
                 "unreliable and can be dominated by a single point."),
    }


def screen_outliers(df) -> Dict[str, Any]:
    """Flag candidate outliers by the 1.5*IQR screening rule."""
    import pandas as pd

    result: Dict[str, Any] = {}
    for column in df.select_dtypes(include="number").columns:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(series) < 4:
            result[str(column)] = {"method": "IQR", "count": 0,
                                   "note": "too few values to screen"}
            continue
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        if iqr == 0:
            result[str(column)] = {"method": "IQR", "count": 0,
                                   "note": "IQR is zero; no flags generated"}
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (series < low) | (series > high)
        flagged = series[mask]
        result[str(column)] = {
            "method": "1.5*IQR screening rule",
            "count": int(mask.sum()),
            "fraction": _round(float(mask.sum()) / len(series), 4),
            "lower_bound": _round(low),
            "upper_bound": _round(high),
            "example_values": [_round(float(v)) for v in flagged.head(10)],
            "row_indices": [str(i) for i in flagged.index[:100]],
            "note": "Flags are screening candidates for review, not proof of error.",
        }
    return result


def analyze_dataframe(df) -> Dict[str, Any]:
    """Full statistical profile of one DataFrame."""
    if df is None or len(df) == 0:
        return {"error": "No tabular rows available."}
    return json_safe({
        "profile": profile_table(df),
        "descriptive_statistics": describe_numeric(df),
        "datetime_summary": describe_datetime(df),
        "categorical_top_values": describe_categorical(df),
        "correlations": correlations(df),
        "outlier_screening": screen_outliers(df),
    })


def combine_tables(tables: List[Any]) -> Tuple[Any, List[str]]:
    """Stack tables that share a schema, recording which file each row came from.

    Only tables with substantially overlapping columns are combined. Concatenating
    unrelated datasets would produce a frame that is mostly nulls and whose cross-column
    correlations compare quantities that never co-occur in any real row.
    """
    import pandas as pd

    warnings: List[str] = []
    frames = []
    signatures: List[set] = []

    for table in tables:
        df = table.data
        if df is None or df.empty:
            warnings.append(f"{table.source} ({table.name}) contains no rows")
            continue
        columns = {str(c).strip() for c in df.columns}
        signatures.append(columns)
        copy = df.copy()
        copy.columns = [str(c).strip() for c in copy.columns]
        copy["__source_file"] = table.source
        copy["__source_table"] = table.name
        frames.append(copy)

    if not frames:
        return None, warnings
    if len(frames) == 1:
        return frames[0], warnings

    shared = set.intersection(*signatures) if signatures else set()
    union = set.union(*signatures) if signatures else set()
    overlap = len(shared) / len(union) if union else 0.0
    if overlap < 0.5:
        warnings.append(
            f"tables were not combined: their columns overlap only "
            f"{overlap:.0%} ({sorted(shared)[:5]} shared). Each table was analysed "
            "separately instead, because stacking unrelated schemas produces a mostly "
            "empty frame and meaningless cross-column statistics.")
        return None, warnings

    try:
        combined = pd.concat(frames, ignore_index=True, sort=False)
    except Exception as exc:
        warnings.append(f"could not combine tables: {exc}")
        return None, warnings
    if overlap < 1.0:
        warnings.append(
            f"combined tables share {overlap:.0%} of their columns; "
            "non-shared columns are null for rows from the other tables")
    return combined, warnings
