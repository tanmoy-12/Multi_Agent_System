"""Numerical / statistical operations (NumPy + SciPy)."""

from __future__ import annotations

from typing import Any

import numpy as np


class NumericError(ValueError):
    pass


def _array(values: Any, name: str = "values") -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise NumericError(f"{name} must be numeric: {exc}") from exc
    if arr.ndim != 1 or arr.size == 0:
        raise NumericError(f"{name} must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(arr)):
        raise NumericError(f"{name} contains non-finite values")
    return arr


def describe(values: Any) -> dict[str, Any]:
    arr = _array(values)
    q1, q2, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "stdev": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "variance": float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "q1": float(q1),
        "q3": float(q3),
        "sum": float(np.sum(arr)),
    }


def correlation(x: Any, y: Any) -> dict[str, Any]:
    xa, ya = _array(x, "x"), _array(y, "y")
    if xa.size != ya.size:
        raise NumericError("x and y must have equal length")
    if xa.size < 2:
        raise NumericError("need at least two points")
    if np.std(xa) == 0 or np.std(ya) == 0:
        raise NumericError("correlation undefined for constant input")
    return {
        "pearson_r": float(np.corrcoef(xa, ya)[0, 1]),
        "count": int(xa.size),
    }


def linear_regression(x: Any, y: Any) -> dict[str, Any]:
    xa, ya = _array(x, "x"), _array(y, "y")
    if xa.size != ya.size or xa.size < 2:
        raise NumericError("x and y must have equal length >= 2")
    slope, intercept = np.polyfit(xa, ya, 1)
    predicted = slope * xa + intercept
    ss_res = float(np.sum((ya - predicted) ** 2))
    ss_tot = float(np.sum((ya - np.mean(ya)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_squared),
        "equation": f"y = {slope:.6g}x + {intercept:.6g}",
        "count": int(xa.size),
    }


def minimize_scalar(expression: str, lower: float, upper: float, symbol: str = "x") -> dict[str, Any]:
    """Minimize a SymPy expression numerically on [lower, upper] with SciPy."""

    import sympy as sp
    from scipy.optimize import minimize_scalar as scipy_minimize

    from .math_engine import safe_parse

    expr = safe_parse(expression, [symbol])
    sym = sp.Symbol(symbol)
    func = sp.lambdify(sym, expr, modules=["numpy"])
    result = scipy_minimize(lambda v: float(func(v)), bounds=(lower, upper), method="bounded")
    if not result.success:
        raise NumericError(f"minimization failed: {result.message}")
    return {
        "expression": expression,
        "minimum": float(result.fun),
        "argmin": float(result.x),
        "bounds": [lower, upper],
    }
