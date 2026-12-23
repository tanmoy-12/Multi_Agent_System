"""Independently recompute what the engines reported.

This is the part that makes the agent trustworthy, and it is why the model is never
asked for an answer. Each result is recomputed from its own inputs by a second call
into the engines, and the two are compared. A disagreement is reported as a failed
check rather than hidden, even though in practice it should never happen: the value of
the check is that it would catch a bad engine, a bad plan, or a result that was quietly
mutated between computing and reporting.

The model's prose is checked separately, by the numeric guard, which refuses any figure
that does not appear in the computed results.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Set

from .engines import graph_engine, logic_engine, math_engine, numeric_engine
from .schemas import CheckResult, Plan, Subtask, SubtaskResult, VerificationReport

logger = logging.getLogger(__name__)

#: Figures this small are formatting noise, not claims.
_TOLERANCE = 1e-9


def _close(left: Any, right: Any) -> bool:
    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        return str(left) == str(right)
    if math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=_TOLERANCE)


def _recheck_math(subtask: Subtask, output: Any, report: VerificationReport
                  ) -> CheckResult:
    inputs = subtask.inputs
    operation = inputs.get("operation", "evaluate")
    if not isinstance(output, dict):
        return CheckResult(name="math:recompute", passed=False,
                           detail="math output is not an object", severity="error")
    try:
        if operation == "equivalence":
            again = math_engine.verify_equivalence(str(inputs["left"]), str(inputs["right"]))
            agree = bool(again["equal"]) == bool(output.get("equal"))
        elif operation == "verify_value":
            again = math_engine.verify_value(str(inputs["expression"]), inputs.get("expected"))
            agree = bool(again["equal"]) == bool(output.get("equal"))
        elif operation == "derivative":
            again = math_engine.derivative(str(inputs["expression"]),
                                           str(inputs.get("symbol", "x")),
                                           int(inputs.get("order", 1)))
            agree = str(again.get("derivative")) == str(output.get("derivative"))
        elif operation == "integral":
            again = math_engine.integrate(str(inputs["expression"]),
                                          str(inputs.get("symbol", "x")))
            agree = str(again) == str(output)
        elif operation == "solve":
            again = math_engine.solve_equation(str(inputs["expression"]),
                                               symbol=str(inputs.get("symbol", "x")))
            agree = sorted(map(str, again.get("solutions", []))) == \
                sorted(map(str, output.get("solutions", [])))
        else:
            again = math_engine.evaluate(str(inputs.get("expression", "")),
                                          inputs.get("variables"))
            agree = (str(again.get("value")) == str(output.get("value"))
                     or _close(again.get("numeric"), output.get("numeric")))
        report.recomputed[subtask.id] = again
    except Exception as exc:  # noqa: BLE001
        return CheckResult(name="math:recompute", passed=False,
                           detail=f"recomputation failed: {exc}", severity="error")

    return CheckResult(
        name="math:recompute", passed=agree,
        detail=("independent recomputation agrees" if agree
                else "independent recomputation disagrees with the reported result"),
        severity="info" if agree else "error")


def _recheck_logic(subtask: Subtask, output: Any, report: VerificationReport
                   ) -> CheckResult:
    inputs = subtask.inputs
    operation = inputs.get("operation", "propositional")
    if not isinstance(output, dict):
        return CheckResult(name="logic:recompute", passed=False,
                           detail="logic output is not an object", severity="error")
    try:
        if operation == "propositional":
            again = logic_engine.check_propositional(
                list(inputs.get("premises") or []), inputs.get("conclusion"))
            agree = (bool(again["consistent"]) == bool(output.get("consistent"))
                     and again.get("entails") == output.get("entails"))
        elif operation == "smt2":
            again = logic_engine.solve_smt2(str(inputs["smt2"]))
            agree = again.get("satisfiable") == output.get("satisfiable")
        else:
            again = logic_engine.analyze_claims(list(inputs.get("claims") or []))
            agree = str(again) == str(output)
        report.recomputed[subtask.id] = again
    except Exception as exc:  # noqa: BLE001
        return CheckResult(name="logic:recompute", passed=False,
                           detail=f"re-check failed: {exc}", severity="error")

    return CheckResult(
        name="logic:recompute", passed=agree,
        detail=("the logical verdict reproduced" if agree
                else "the logical verdict differs on re-check"),
        severity="info" if agree else "error")


def _recheck_graph(subtask: Subtask, output: Any, report: VerificationReport
                   ) -> CheckResult:
    inputs = subtask.inputs
    try:
        kwargs = {k: v for k, v in inputs.items() if k not in ("operation", "edges")}
        again = graph_engine.analyze(edges=inputs.get("edges") or [],
                                     operation=str(inputs.get("operation", "summary")),
                                     **kwargs)
        report.recomputed[subtask.id] = again
        agree = str(again) == str(output)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(name="graph:recompute", passed=False,
                           detail=f"re-check failed: {exc}", severity="error")
    return CheckResult(
        name="graph:recompute", passed=agree,
        detail="graph result reproduced" if agree else "graph result differs on re-check",
        severity="info" if agree else "error")


def _recheck_stats(subtask: Subtask, output: Any, report: VerificationReport
                   ) -> CheckResult:
    inputs = subtask.inputs
    operation = inputs.get("operation", "describe")
    try:
        if operation == "regression":
            again = numeric_engine.linear_regression(inputs["x"], inputs["y"])
        elif operation == "correlation":
            again = numeric_engine.correlation(inputs["x"], inputs["y"])
        else:
            again = numeric_engine.describe(inputs.get("values") or [])
        report.recomputed[subtask.id] = again
        agree = all(_close(again[k], output.get(k)) for k in again
                    if isinstance(again[k], (int, float)))
    except Exception as exc:  # noqa: BLE001
        return CheckResult(name="stats:recompute", passed=False,
                           detail=f"re-check failed: {exc}", severity="error")
    return CheckResult(
        name="stats:recompute", passed=agree,
        detail="statistics reproduced" if agree else "statistics differ on re-check",
        severity="info" if agree else "error")


_RECHECKERS = {
    "math": _recheck_math,
    "logic": _recheck_logic,
    "graph": _recheck_graph,
    "compose": _recheck_stats,
}


def verify_results(plan: Plan, results: Dict[str, SubtaskResult]) -> VerificationReport:
    """Recompute every successful subtask and report whether it held up."""
    report = VerificationReport(passed=True, confidence=0.0)

    executed = 0
    agreed = 0
    for subtask in plan.subtasks:
        result = results.get(subtask.id)
        if result is None:
            continue
        checks: List[CheckResult] = []
        if result.status != "ok":
            checks.append(CheckResult(
                name=f"{subtask.kind}:executed", passed=False,
                detail=result.error or f"subtask {subtask.id} did not succeed",
                severity="error" if result.status == "error" else "warning"))
        else:
            executed += 1
            checker = _RECHECKERS.get(subtask.kind)
            check = (checker(subtask, result.output, report) if checker
                     else CheckResult(name=f"{subtask.kind}:recompute", passed=False,
                                      detail="no independent check for this kind",
                                      severity="warning"))
            checks.append(check)
            if check.passed:
                agreed += 1
                for item in result.evidence:
                    item.verified = True
        report.subtask_checks[subtask.id] = checks
        for check in checks:
            report.add(check)

    if executed == 0:
        report.passed = False
        report.confidence = 0.0
        report.limitations.append(
            "No subtask produced a result, so nothing could be verified.")
        return report

    report.passed = not any(c.severity == "error" and not c.passed
                            for c in report.checks)
    report.confidence = round(agreed / executed, 4) if executed else 0.0
    if agreed < executed:
        report.limitations.append(
            f"{executed - agreed} of {executed} results did not survive recomputation.")
    return report


# ----------------------------------------------------------------- narration grounding

_NUMBER_RE = re.compile(r"(?<![\w.])([-+]?\d[\d,]*(?:\.\d+)?)(?![\w])")
#: Figures nobody needs evidence for.
_TRIVIAL: Set[float] = {0.0, 1.0, 2.0, 100.0}


def collect_numbers(payload: Any, into: Optional[Set[float]] = None) -> Set[float]:
    """Every number anywhere in the computed results, for checking prose against."""
    values: Set[float] = set() if into is None else into
    if isinstance(payload, dict):
        for item in payload.values():
            collect_numbers(item, values)
    elif isinstance(payload, (list, tuple, set)):
        for item in payload:
            collect_numbers(item, values)
    elif isinstance(payload, bool):
        pass
    elif isinstance(payload, (int, float)):
        if not (isinstance(payload, float) and math.isnan(payload)):
            values.add(float(payload))
    elif isinstance(payload, str):
        # Engine outputs are stringified SymPy ("3*x**2", "-2"); the figures inside
        # them are still computed values a narration may legitimately quote.
        for match in _NUMBER_RE.finditer(payload):
            try:
                values.add(float(match.group(1).replace(",", "")))
            except ValueError:
                continue
    return values


class NumericGuard:
    """Refuses a narration that states a figure the engines never produced."""

    def __init__(self, mode: str = "strict"):
        self.mode = mode if mode in ("strict", "warn", "off") else "strict"

    def check(self, text: str, computed: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {"grounded": True, "verified": [], "unsupported": []}
        if self.mode == "off" or not text:
            return result
        values = collect_numbers(computed)
        for match in _NUMBER_RE.finditer(text):
            written = match.group(1)
            try:
                claimed = float(written.replace(",", ""))
            except ValueError:
                continue
            if abs(claimed) in _TRIVIAL:
                continue
            decimals = len(written.split(".")[1]) if "." in written else 0
            if any(round(v, decimals) == round(claimed, decimals) for v in values):
                result["verified"].append(written)
            else:
                result["unsupported"].append(written)
        if result["unsupported"] and self.mode == "strict":
            result["grounded"] = False
        return result


# ------------------------------------------------------------------- claim grounding

#: Engine fields that carry a yes/no verdict, mapped to the wording that states them.
#: Each entry is (field, affirmative phrase, negative phrase).
_VERDICT_FIELDS = (
    ("consistent", "consistent", "inconsistent"),
    ("entails", "entails", "does not entail"),
    ("equal", "equivalent", "not equivalent"),
    ("satisfiable", "satisfiable", "unsatisfiable"),
    ("is_dag", "acyclic", "cyclic"),
)

_NEGATORS = (
    "not", "no", "never", "cannot", "can't", "don't", "doesn't", "do", "does",
    "isn't", "aren't", "nor", "without", "fails", "fail",
)

_CLAIM_PATTERNS = {
    "consistent": re.compile(
        r"\b(?P<neg>not\s+|in)?consisten(?:t|cy)\b", re.IGNORECASE),
    "entails": re.compile(
        r"\b(?P<neg>do(?:es)?\s+not\s+|not\s+)?entail(?:s|ed|ment)?\b", re.IGNORECASE),
    "equal": re.compile(
        r"\b(?P<neg>not\s+|in)?(?:equivalent|identical)\b", re.IGNORECASE),
    "satisfiable": re.compile(
        r"\b(?P<neg>not\s+|un)?satisfiab(?:le|ility)\b", re.IGNORECASE),
}


def _computed_verdicts(computed: Any) -> Dict[str, bool]:
    """Collect the yes/no verdicts the engines actually produced."""
    verdicts: Dict[str, bool] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for field, _, _ in _VERDICT_FIELDS:
                value = node.get(field)
                if isinstance(value, bool):
                    # Last writer wins; a single reasoning task asks one such question.
                    verdicts[field] = value
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(computed)
    return verdicts


class ClaimGuard:
    """Refuses a narration whose yes/no verdict contradicts the engines.

    The numeric guard catches invented figures, but a logical answer may carry no
    figures at all. llama3.2 wrote "the premises contain a statement and its negation,
    they are inconsistent" about a premise set the solver had just found *consistent* --
    a fabricated justification attached to a correct answer, which is more misleading
    than a wrong number because it reads as reasoning.

    Only explicit contradictions of a computed boolean are flagged. Wording the engines
    said nothing about is left alone: this guard is not a style checker.
    """

    def __init__(self, mode: str = "strict"):
        self.mode = mode if mode in ("strict", "warn", "off") else "strict"

    def check(self, text: str, computed: Any) -> Dict[str, Any]:
        result: Dict[str, Any] = {"grounded": True, "contradictions": []}
        if self.mode == "off" or not text:
            return result

        verdicts = _computed_verdicts(computed)
        if not verdicts:
            return result

        for field, affirmative, negative in _VERDICT_FIELDS:
            if field not in verdicts:
                continue
            pattern = _CLAIM_PATTERNS.get(field)
            if pattern is None:
                continue
            truth = verdicts[field]
            for match in pattern.finditer(text):
                negated = bool(match.group("neg"))
                # "do"/"does" alone ("do entail") is affirmative, not a negation.
                claimed = not negated if truth is not None else None
                if claimed == truth:
                    continue
                result["contradictions"].append({
                    "field": field,
                    "written": match.group(0).strip(),
                    "computed": affirmative if truth else negative,
                })
        if result["contradictions"] and self.mode == "strict":
            result["grounded"] = False
        return result
