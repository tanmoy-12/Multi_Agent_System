"""Turn an interpretation into a dependency-ordered plan of deterministic subtasks.

The planner is deliberately boring: it maps recognised intents onto engine calls and
nothing else. It never invents a subtask the engines cannot execute, because a plan step
with no executor becomes either a crash or a fabricated result, and both are worse than
admitting the question was not understood.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from .effort import EffortProfile
from .interpreter import (
    detect_math_operation, equivalence_pair, symbolic_expression,
)
from .schemas import Interpretation, Plan, Subtask


def _new_id(prefix: str, index: int) -> str:
    return f"{prefix}{index}"


def _math_subtasks(interp: Interpretation, query: str, context: Dict[str, Any],
                   start: int) -> List[Subtask]:
    """Subtasks for the symbolic maths engine."""
    extracted = interp.extracted.get("math") or {}
    subtasks: List[Subtask] = []

    # Two sides to compare, from explicit context or from "the same as" phrasing.
    left = context.get("left") or extracted.get("left")
    right = context.get("right") or extracted.get("right")
    if not (left and right):
        pair = equivalence_pair(query)
        if pair:
            left, right = pair
    if left and right:
        subtasks.append(Subtask(
            id=_new_id("m", start), kind="math", capability="math.equivalence",
            description=f"Check whether {left} and {right} are equivalent",
            inputs={"operation": "equivalence", "left": str(left), "right": str(right)},
            expected_output="equivalence verdict with the symbolic difference"))
        return subtasks

    expression = (context.get("expression") or extracted.get("expression")
                  or symbolic_expression(query))
    if not expression:
        return subtasks

    operation = detect_math_operation(query) or "evaluate"
    expected = context.get("expected", extracted.get("expected"))

    if operation == "derivative":
        inputs = {"operation": "derivative", "expression": str(expression),
                  "symbol": str(context.get("symbol", "x")),
                  "order": int(context.get("order", 1))}
        description = f"Differentiate {expression}"
    elif operation == "integral":
        inputs = {"operation": "integral", "expression": str(expression),
                  "symbol": str(context.get("symbol", "x"))}
        description = f"Integrate {expression}"
    elif operation == "solve":
        inputs = {"operation": "solve", "expression": str(expression),
                  "symbol": str(context.get("symbol", "x"))}
        description = f"Solve {expression} = 0"
    elif operation == "simplify":
        inputs = {"operation": "evaluate", "expression": str(expression)}
        description = f"Simplify {expression}"
    elif expected is not None:
        inputs = {"operation": "verify_value", "expression": str(expression),
                  "expected": expected}
        description = f"Check whether {expression} equals {expected}"
    else:
        inputs = {"operation": "evaluate", "expression": str(expression)}
        description = f"Evaluate {expression}"

    if context.get("variables"):
        inputs["variables"] = context["variables"]

    subtasks.append(Subtask(
        id=_new_id("m", start), kind="math", capability=f"math.{inputs['operation']}",
        description=description, inputs=inputs,
        expected_output="the computed value, recomputed independently"))
    return subtasks


def _logic_subtasks(interp: Interpretation, context: Dict[str, Any],
                    start: int) -> List[Subtask]:
    subtasks: List[Subtask] = []
    premises = context.get("premises")
    if isinstance(premises, list) and premises:
        conclusion = context.get("conclusion")
        subtasks.append(Subtask(
            id=_new_id("l", start), kind="logic", capability="logic.propositional",
            description=("Check the premises for consistency"
                         + (f" and whether they entail {conclusion}" if conclusion else "")),
            inputs={"operation": "propositional",
                    "premises": [str(p) for p in premises],
                    "conclusion": str(conclusion) if conclusion else None},
            expected_output="consistency, entailment and any counterexample"))

    smt2 = context.get("smt2")
    if smt2:
        subtasks.append(Subtask(
            id=_new_id("l", start + len(subtasks)), kind="logic",
            capability="logic.smt", description="Solve the SMT-LIB2 constraints",
            inputs={"operation": "smt2", "smt2": str(smt2)},
            expected_output="satisfiability and a model if one exists"))

    claims = context.get("claims") or interp.extracted.get("claims")
    if isinstance(claims, list) and claims:
        subtasks.append(Subtask(
            id=_new_id("l", start + len(subtasks)), kind="logic",
            capability="logic.claims",
            description="Check the stated claims for contradictions",
            inputs={"operation": "claims", "claims": [str(c) for c in claims]},
            expected_output="any conflicting claims found"))
    return subtasks


def _graph_subtasks(context: Dict[str, Any], start: int) -> List[Subtask]:
    edges = context.get("edges")
    if not edges:
        return []
    inputs: Dict[str, Any] = {
        "operation": context.get("operation", "summary"),
        "edges": edges,
        "directed": bool(context.get("directed", False)),
    }
    for key in ("nodes", "source", "target", "weight_attr", "top_k"):
        if context.get(key) is not None:
            inputs[key] = context[key]
    return [Subtask(
        id=_new_id("g", start), kind="graph", capability="graph.analysis",
        description=f"Analyse the graph ({inputs['operation']})", inputs=inputs,
        expected_output="the requested graph property")]


def _stats_subtasks(interp: Interpretation, context: Dict[str, Any],
                    start: int) -> List[Subtask]:
    intents = set(interp.intents)
    if "stats.regression" in intents and context.get("x") and context.get("y"):
        return [Subtask(
            id=_new_id("s", start), kind="compose", capability="stats.regression",
            description="Fit a straight line to the points",
            inputs={"operation": "regression", "x": context["x"], "y": context["y"]},
            expected_output="slope, intercept and r squared")]
    if "stats.correlation" in intents and context.get("x") and context.get("y"):
        return [Subtask(
            id=_new_id("s", start), kind="compose", capability="stats.correlation",
            description="Correlate the two series",
            inputs={"operation": "correlation", "x": context["x"], "y": context["y"]},
            expected_output="Pearson and Spearman correlation")]
    values = context.get("values")
    if values:
        return [Subtask(
            id=_new_id("s", start), kind="compose", capability="stats.describe",
            description="Describe the values",
            inputs={"operation": "describe", "values": values},
            expected_output="count, mean, median, spread")]
    return []


def build_plan(interp: Interpretation, query: str, context: Dict[str, Any],
               profile: EffortProfile) -> Plan:
    """Build the plan, capped at what the effort mode allows."""
    context = context or {}
    subtasks: List[Subtask] = []
    intents = set(interp.intents)

    if any(i.startswith("math.") for i in intents) or interp.extracted.get("math"):
        subtasks += _math_subtasks(interp, query, context, len(subtasks) + 1)
    if any(i.startswith("logic.") for i in intents) or context.get("premises"):
        subtasks += _logic_subtasks(interp, context, len(subtasks) + 1)
    if "graph.analysis" in intents or context.get("edges"):
        subtasks += _graph_subtasks(context, len(subtasks) + 1)
    if any(i.startswith("stats.") for i in intents):
        subtasks += _stats_subtasks(interp, context, len(subtasks) + 1)

    truncated = False
    if len(subtasks) > profile.max_subtasks:
        subtasks = subtasks[: profile.max_subtasks]
        truncated = True

    if subtasks:
        rationale = (f"{len(subtasks)} deterministic subtask(s) from intents "
                     f"{sorted(intents)}")
    else:
        rationale = ("No deterministic engine covers this question, so there is nothing "
                     "to compute; the answer can only be reasoned in prose and must say so.")
    if truncated:
        rationale += f" (capped at {profile.max_subtasks} by {profile.name} effort)"

    return Plan(plan_id=uuid.uuid4().hex[:12], goal=query, rationale=rationale,
                subtasks=subtasks)


def plan_is_empty(plan: Optional[Plan]) -> bool:
    return plan is None or not plan.subtasks
