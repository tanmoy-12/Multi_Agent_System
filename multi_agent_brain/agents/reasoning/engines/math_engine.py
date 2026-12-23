"""Safe symbolic mathematics.

User-supplied expressions are validated with a strict AST allow-list *before*
being handed to SymPy. This blocks attribute access, subscripting, lambdas,
imports, comprehensions and arbitrary calls. It is a practical guard, not a
security sandbox.
"""

from __future__ import annotations

import ast
import math
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

MAX_EXPRESSION_LENGTH = 1200

ALLOWED_NAMES: set[str] = {
    # constants
    "pi", "E", "I", "oo", "zoo", "nan", "True", "False",
    # functions
    "sqrt", "exp", "log", "ln", "sin", "cos", "tan", "asin", "acos", "atan",
    "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "Abs", "factorial", "gamma", "floor", "ceiling", "sign", "Min", "Max",
    "Rational", "Pow", "Eq", "Ne", "Lt", "Le", "Gt", "Ge",
    "And", "Or", "Not", "Xor", "Implies", "Equivalent",
    "integrate", "diff", "sin", "cos", "tan", "re", "im", "conjugate",
}

_ALLOWED_CALLS = {
    "sqrt", "exp", "log", "ln", "sin", "cos", "tan", "asin", "acos", "atan",
    "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
    "Abs", "factorial", "gamma", "floor", "ceiling", "sign", "Min", "Max",
    "Rational", "Pow", "Eq", "Ne", "Lt", "Le", "Gt", "Ge",
    "And", "Or", "Not", "Xor", "Implies", "Equivalent",
    "integrate", "diff", "re", "im", "conjugate",
}

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load, ast.Constant,
    ast.Call, ast.operator, ast.unaryop, ast.Compare, ast.BoolOp, ast.cmpop,
    ast.boolop, ast.Tuple,
)


class UnsafeExpressionError(ValueError):
    """Raised when an expression fails the AST safety validation."""


def _validate_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            raise UnsafeExpressionError("attribute access is not allowed")
        if isinstance(node, ast.Subscript):
            raise UnsafeExpressionError("subscripting is not allowed")
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                             ast.GeneratorExp, ast.Await, ast.Yield, ast.NamedExpr)):
            raise UnsafeExpressionError(f"{type(node).__name__} is not allowed")
        if isinstance(node, (ast.JoinedStr, ast.FormattedValue)):
            raise UnsafeExpressionError("string interpolation is not allowed")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, complex, bool)):
            raise UnsafeExpressionError("only numeric constants are allowed")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise UnsafeExpressionError("private names are not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_CALLS:
                raise UnsafeExpressionError("only whitelisted function calls are allowed")
            if node.keywords:
                raise UnsafeExpressionError("keyword arguments are not allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp = node.right
            if isinstance(exp, ast.Constant) and isinstance(exp.value, (int, float)):
                if abs(exp.value) > 10_000:
                    raise UnsafeExpressionError("exponent too large")


def validate_expression(expression: str) -> None:
    if not isinstance(expression, str) or not expression.strip():
        raise UnsafeExpressionError("expression must be a non-empty string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise UnsafeExpressionError("expression is too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:  # pragma: no cover - message passthrough
        raise UnsafeExpressionError(f"invalid expression syntax: {exc.msg}") from exc
    _validate_ast(tree)


def _symbols_for(expression: str, extra_symbols: list[str] | None = None) -> dict[str, Any]:
    tree = ast.parse(expression, mode="eval")
    names: set[str] = set()
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            called.add(node.func.id)
        if isinstance(node, ast.Name):
            names.add(node.id)
    local: dict[str, Any] = {name: getattr(sp, name) for name in ALLOWED_NAMES if hasattr(sp, name)}
    local.update({"ln": sp.log, "ceiling": sp.ceiling})
    for name in names:
        if name in called or name in ALLOWED_NAMES:
            continue
        local[name] = sp.Symbol(name)
    for name in extra_symbols or []:
        local.setdefault(name, sp.Symbol(name))
    return local


def safe_parse(expression: str, symbols: list[str] | None = None) -> sp.Expr:
    """Parse a user expression into a SymPy expression after strict validation."""

    validate_expression(expression)
    local = _symbols_for(expression, symbols)
    try:
        parsed = parse_expr(expression, local_dict=local, evaluate=True)
    except Exception as exc:  # noqa: BLE001 - normalize parser errors
        raise UnsafeExpressionError(f"could not parse expression: {exc}") from exc
    if not isinstance(parsed, sp.Basic):
        raise UnsafeExpressionError("expression did not evaluate to a symbolic object")
    return parsed


def _numeric(value: sp.Basic) -> float | None:
    try:
        evaluated = complex(value.evalf())
    except Exception:  # noqa: BLE001
        return None
    if abs(evaluated.imag) > 1e-12:
        return None
    result = evaluated.real
    if math.isnan(result) or math.isinf(result):
        return None
    return float(result)


def evaluate(expression: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate an expression, optionally substituting variables."""

    symbols = list((variables or {}).keys())
    expr = safe_parse(expression, symbols=symbols)
    substituted = expr
    if variables:
        mapping = {}
        for key, value in variables.items():
            parsed_value = value
            if isinstance(value, str):
                parsed_value = safe_parse(value)
            mapping[sp.Symbol(key)] = parsed_value
        substituted = expr.subs(mapping)
    simplified = sp.simplify(substituted)
    return {
        "input": expression,
        "expression": str(expr),
        "substituted": str(substituted),
        "value": str(simplified),
        "numeric": _numeric(simplified),
        "free_symbols": sorted(str(s) for s in simplified.free_symbols),
        "is_number": bool(simplified.is_number),
    }


def verify_equivalence(left: str, right: str, samples: int = 8) -> dict[str, Any]:
    """Prove (symbolically) whether two expressions are equivalent.

    If symbolic simplification cannot decide, numeric sampling is used as a
    *supporting* check only; the reported verdict records which method decided.
    """

    left_expr = safe_parse(left)
    right_expr = safe_parse(right)
    difference = sp.simplify(left_expr - right_expr)
    symbolically_equal = difference == 0
    method = "symbolic"
    sampled_ok: bool | None = None

    if not symbolically_equal and difference.free_symbols:
        symbols = sorted(difference.free_symbols, key=str)
        sampled_ok = True
        for index in range(samples):
            point = {sym: sp.Rational(2 + index, 7) for sym in symbols}
            try:
                if abs(complex(difference.subs(point).evalf())) > 1e-9:
                    sampled_ok = False
                    break
            except Exception:  # noqa: BLE001
                sampled_ok = None
                break

    equal = symbolically_equal if symbolically_equal else bool(sampled_ok)
    if not symbolically_equal and sampled_ok:
        method = "numeric_sampling (indicative only)"
    return {
        "left": str(left_expr),
        "right": str(right_expr),
        "difference": str(difference),
        "equal": equal,
        "symbolically_equal": symbolically_equal,
        "sampled_ok": sampled_ok,
        "method": method,
    }


def verify_value(
    expression: str,
    expected: Any,
    tolerance: float = 1e-9,
    variables: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify that an expression equals an expected value (exact + numeric)."""

    result = evaluate(expression, variables=variables)
    expr = safe_parse(expression, symbols=list((variables or {}).keys()))
    if variables:
        expr = expr.subs({sp.Symbol(k): sp.sympify(v) for k, v in variables.items()})
    try:
        expected_expr = sp.sympify(expected)
    except Exception as exc:  # noqa: BLE001
        raise UnsafeExpressionError(f"invalid expected value: {exc}") from exc

    exact_equal = sp.simplify(expr - expected_expr) == 0
    numeric = result["numeric"]
    expected_numeric = _numeric(expected_expr)
    numeric_equal: bool | None = None
    if numeric is not None and expected_numeric is not None:
        numeric_equal = abs(numeric - expected_numeric) <= tolerance

    equal = exact_equal or bool(numeric_equal)
    result.update(
        {
            "expected": str(expected_expr),
            "expected_numeric": expected_numeric,
            "exact_equal": exact_equal,
            "numeric_equal": numeric_equal,
            "tolerance": tolerance,
            "equal": equal,
            "method": "exact" if exact_equal else ("numeric" if numeric_equal else "mismatch"),
        }
    )
    return result


def solve_equation(
    lhs: str,
    rhs: str = "0",
    symbol: str = "x",
    domain: str | None = None,
) -> dict[str, Any]:
    """Solve ``lhs = rhs`` for ``symbol``."""

    local_symbol = sp.Symbol(symbol)
    equation = sp.Eq(safe_parse(lhs, [symbol]), safe_parse(rhs, [symbol]))
    kwargs: dict[str, Any] = {}
    if domain:
        domains = {"reals": sp.S.Reals, "complex": sp.S.Complexes, "integers": sp.S.Integers}
        if domain not in domains:
            raise ValueError(f"unsupported domain {domain!r}")
        kwargs["domain"] = domains[domain]
    solutions = sp.solve(equation, local_symbol, **kwargs)
    return {
        "equation": str(equation),
        "symbol": symbol,
        "solutions": [str(s) for s in solutions],
        "numeric_solutions": [
            n for n in (_numeric(s) for s in solutions) if n is not None
        ],
        "solution_count": len(solutions),
    }


def derivative(expression: str, symbol: str = "x", order: int = 1) -> dict[str, Any]:
    expr = safe_parse(expression, [symbol])
    result = sp.diff(expr, sp.Symbol(symbol), order)
    return {"input": expression, "derivative": str(result), "order": order}


def integrate(
    expression: str,
    symbol: str = "x",
    lower: Any | None = None,
    upper: Any | None = None,
) -> dict[str, Any]:
    expr = safe_parse(expression, [symbol])
    sym = sp.Symbol(symbol)
    if lower is not None and upper is not None:
        result = sp.integrate(expr, (sym, sp.sympify(lower), sp.sympify(upper)))
        return {"input": expression, "definite_integral": str(result), "numeric": _numeric(result)}
    result = sp.integrate(expr, sym)
    return {"input": expression, "antiderivative": str(result)}
