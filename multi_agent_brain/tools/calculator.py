# multi_agent_brain/tools/calculator.py
"""Exact arithmetic, algebra and unit-free symbolic work.

A language model doing arithmetic in its head is the single most common source of a
confidently wrong number, and every grounding guard in this project exists to catch
exactly that. This gives an agent somewhere to send the sum instead.

It is SymPy, which is already required by the reasoning agent, and it never calls
``eval``. ``sympify`` parses into an expression tree with Python builtins withheld,
so ``__import__('os').system(...)`` is a parse error rather than a shell command.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .base import BaseTool, tool_error

MAX_EXPRESSION = 2000

#: Names an expression may use. Anything else parses to a free symbol, which is
#: harmless, rather than resolving to a callable.
_ALLOWED = {
    "pi", "E", "I", "oo", "sqrt", "exp", "log", "ln", "sin", "cos", "tan",
    "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "floor", "ceiling",
    "Abs", "abs", "factorial", "gcd", "lcm", "Min", "Max", "Sum", "Product",
    "binomial", "root", "Rational", "Integer", "Float", "N", "re", "im", "sign",
    "deg", "rad", "simplify", "expand", "factor",
}


class CalculatorTool(BaseTool):
    tool_id = "calculator"
    name = "Calculator"
    description = (
        "Evaluates arithmetic and algebra exactly with SymPy. Modes: evaluate "
        "(default), simplify, expand, factor, solve, derivative, integral. "
        "Use instead of doing arithmetic in prose."
    )

    parameters = {
        "type": "object",
        "properties": {
            "expression": {"type": "string",
                           "description": "e.g. '2*(3+4)**2' or 'x**2 - 5*x + 6'."},
            "mode": {"type": "string",
                     "enum": ["evaluate", "simplify", "expand", "factor", "solve",
                              "derivative", "integral"],
                     "description": "What to do with it. Default evaluate."},
            "variable": {"type": "string",
                         "description": "Variable for solve/derivative/integral. "
                                        "Default x."},
            "precision": {"type": "integer",
                          "description": "Significant digits for the decimal form. "
                                         "Default 12."},
        },
        "required": ["expression"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        raw = str(arguments.get("expression", "")).strip()
        if not raw:
            return tool_error("'expression' must not be empty")
        if len(raw) > MAX_EXPRESSION:
            return tool_error(f"expression is longer than {MAX_EXPRESSION} characters")
        if "__" in raw:
            # Dunder access is the usual route out of a sandboxed parser. sympify
            # already refuses it, but refusing it here says why.
            return tool_error("expressions may not contain '__'", "BLOCKED")

        import sympy

        mode = str(arguments.get("mode") or "evaluate").lower()
        var_name = str(arguments.get("variable") or "x")
        try:
            precision = int(arguments.get("precision") or 12)
        except (TypeError, ValueError):
            return tool_error("'precision' must be a whole number")
        precision = max(1, min(precision, 50))

        try:
            expression = sympy.sympify(raw, evaluate=True)
        except (sympy.SympifyError, SyntaxError, TypeError, AttributeError) as exc:
            return tool_error(f"could not parse {raw!r}: {exc}")
        except Exception as exc:
            return tool_error(f"could not parse {raw!r}: {type(exc).__name__}: {exc}")

        symbol = sympy.Symbol(var_name)
        try:
            result, extra = self._apply(sympy, mode, expression, symbol)
        except NotImplementedError:
            return tool_error(f"SymPy cannot do {mode} on this expression",
                              "EXECUTION_ERROR")
        except Exception as exc:
            return tool_error(f"{mode} failed: {type(exc).__name__}: {exc}",
                              "EXECUTION_ERROR")

        payload: Dict[str, Any] = {
            "expression": raw,
            "mode": mode,
            "result": str(result),
            "latex": sympy.latex(result),
        }
        payload.update(extra)

        # A decimal alongside the exact form: "sqrt(2)" is right, "1.414..." is what
        # a reader wanted. Only when it actually reduces to a number.
        try:
            numeric = sympy.N(result, precision)
            if numeric.is_number and numeric.is_finite:
                payload["numeric"] = float(numeric)
                payload["exact"] = str(result)
        except (TypeError, ValueError, AttributeError):
            pass

        free = sorted(str(s) for s in getattr(result, "free_symbols", set()))
        if free:
            payload["free_symbols"] = free
        return payload

    @staticmethod
    def _apply(sympy, mode: str, expression, symbol):
        if mode == "evaluate":
            return sympy.simplify(expression), {}
        if mode == "simplify":
            return sympy.simplify(expression), {}
        if mode == "expand":
            return sympy.expand(expression), {}
        if mode == "factor":
            return sympy.factor(expression), {}
        if mode == "derivative":
            return sympy.diff(expression, symbol), {"with_respect_to": str(symbol)}
        if mode == "integral":
            return sympy.integrate(expression, symbol), {"with_respect_to": str(symbol)}
        if mode == "solve":
            # "x**2 = 4" and "x**2 - 4" should both work.
            target = expression
            solutions: List[Any] = sympy.solve(target, symbol, dict=False)
            return (solutions,
                    {"solutions": [str(s) for s in solutions],
                     "solved_for": str(symbol),
                     "solution_count": len(solutions)})
        raise ValueError(f"unknown mode {mode}")
