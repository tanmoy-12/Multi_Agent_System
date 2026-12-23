"""Deterministic logic and constraint reasoning.

- SMT-LIB2 constraint solving through Z3 (real solver, real model).
- Propositional entailment/contradiction through SymPy's SAT solver.
- A small deterministic claim-consistency checker (string + numeric conflicts).
"""

from __future__ import annotations

import ast
import re
from typing import Any

import sympy as sp
# Z3 is used only by solve_smt2. Propositional logic runs on SymPy's satisfiable(),
# so the whole engine must not fail to import when the solver is absent: an optional
# SMT backend is a missing feature, not a broken agent.
try:
    import z3
except ImportError:  # pragma: no cover - exercised by the no-z3 test
    z3 = None

Z3_AVAILABLE = z3 is not None
from sympy.logic.inference import satisfiable
from sympy.parsing.sympy_parser import parse_expr

MAX_SMT2_LENGTH = 20000


class LogicError(ValueError):
    pass


def solve_smt2(smt2: str, timeout_ms: int = 5000) -> dict[str, Any]:
    """Solve an SMT-LIB2 script. Returns satisfiability and a model when SAT."""

    if not isinstance(smt2, str) or not smt2.strip():
        raise LogicError("smt2 must be a non-empty string")
    if len(smt2) > MAX_SMT2_LENGTH:
        raise LogicError("smt2 script is too large")
    if z3 is None:
        raise LogicError(
            "SMT constraint solving needs the z3-solver package, which is not "
            "installed. Propositional logic (check_propositional) works without it. "
            "Install with: pip install z3-solver")
    try:
        assertions = z3.parse_smt2_string(smt2)
    except z3.Z3Exception as exc:
        raise LogicError(f"invalid SMT-LIB2: {exc}") from exc

    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    solver.add(assertions)
    result = solver.check()
    if result == z3.sat:
        model = solver.model()
        assignments = {}
        for decl in model.decls():
            assignments[str(decl)] = str(model[decl])
        return {
            "status": "sat",
            "satisfiable": True,
            "model": assignments,
            "statistics": {"timeout_ms": timeout_ms},
        }
    if result == z3.unsat:
        return {"status": "unsat", "satisfiable": False, "model": {}, "reason": "constraints unsatisfiable"}
    return {
        "status": "unknown",
        "satisfiable": None,
        "model": {},
        "reason": solver.reason_unknown(),
    }


# SymPy callables and literals that a formula may name; never propositions.
_RESERVED_LOGIC_NAMES = {
    "Implies", "And", "Or", "Not", "Xor", "Xnor", "Nand", "Nor", "Equivalent",
    "ITE", "true", "false", "True", "False", "Symbol", "S",
}


def _parse_prop(formula: str, symbols: dict[str, sp.Symbol]) -> sp.logic.boolalg.Boolean:
    try:
        expr = parse_expr(formula, local_dict=symbols, evaluate=False)
    except Exception as exc:  # noqa: BLE001
        raise LogicError(f"could not parse formula {formula!r}: {exc}") from exc
    if not isinstance(expr, sp.logic.boolalg.Boolean):
        raise LogicError(f"formula is not boolean: {formula!r}")
    return expr


def check_propositional(premises: list[str], conclusion: str | None = None) -> dict[str, Any]:
    """Check consistency of premises and (optionally) entailment of a conclusion."""

    if not isinstance(premises, list) or not all(isinstance(p, str) for p in premises):
        raise LogicError("premises must be a list of strings")
    names: set[str] = set()
    for text in premises + ([conclusion] if conclusion else []):
        names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
    # Connective names must stay callable. Treating every identifier as a proposition
    # turned Implies into a Symbol, so `Implies(A, B)` raised "'Symbol' object is not
    # callable" and only the operator spelling (A >> B) worked.
    names -= _RESERVED_LOGIC_NAMES
    symbols = {name: sp.Symbol(name) for name in names}
    parsed = [_parse_prop(p, symbols) for p in premises]
    conjunction = sp.And(*parsed) if parsed else sp.true

    consistent = satisfiable(conjunction, all_models=False) is not False
    witness = None
    if consistent:
        model = satisfiable(conjunction, all_models=False)
        if isinstance(model, dict):
            witness = {str(k): bool(v) for k, v in model.items()}

    result: dict[str, Any] = {
        "premises": premises,
        "consistent": consistent,
        "witness": witness,
    }
    if conclusion:
        parsed_conclusion = _parse_prop(conclusion, symbols)
        counterexample = satisfiable(sp.And(conjunction, sp.Not(parsed_conclusion)), all_models=False)
        entails = counterexample is False
        result.update(
            {
                "conclusion": conclusion,
                "entails": entails,
                "counterexample": (
                    {str(k): bool(v) for k, v in counterexample.items()}
                    if isinstance(counterexample, dict)
                    else None
                ),
            }
        )
    return result


_SMT_OPS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "mod",
}
_SMT_CMP = {
    ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "=", ast.NotEq: "distinct",
}


def _smt_term(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return str(node.value).lower()
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.BinOp) and type(node.op) in _SMT_OPS:
        return f"({_SMT_OPS[type(node.op)]} {_smt_term(node.left)} {_smt_term(node.right)})"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return f"(- {_smt_term(node.operand)})"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return f"(not {_smt_term(node.operand)})"
    if isinstance(node, ast.BoolOp):
        op = "and" if isinstance(node.op, ast.And) else "or"
        return f"({op} {' '.join(_smt_term(v) for v in node.values)})"
    if isinstance(node, ast.Compare):
        parts = []
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            if type(op) not in _SMT_CMP:
                raise LogicError(f"unsupported comparison operator: {type(op).__name__}")
            parts.append(f"({_SMT_CMP[type(op)]} {_smt_term(left)} {_smt_term(right)})")
            left = right
        return parts[0] if len(parts) == 1 else f"(and {' '.join(parts)})"
    raise LogicError(f"unsupported constraint syntax: {type(node).__name__}")


def constraints_to_smt2(
    constraints: list[str],
    variable_types: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Translate simple Python infix constraints into an SMT-LIB2 script.

    Example: ``["x + y <= 5", "x > 0"]`` with ``{"x": "Int", "y": "Int"}``.
    Supported: arithmetic, comparisons, and/or/not. This is intentionally a
    small, auditable translator - not a general Python-to-SMT compiler.
    """

    if not isinstance(constraints, list) or not all(isinstance(c, str) for c in constraints):
        raise LogicError("constraints must be a list of strings")
    types = {k: v for k, v in (variable_types or {}).items()}
    names: set[str] = set()
    parsed: list[ast.AST] = []
    for text in constraints:
        if len(text) > 1000:
            raise LogicError("constraint too long")
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as exc:
            raise LogicError(f"invalid constraint {text!r}: {exc.msg}") from exc
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            if isinstance(node, (ast.Attribute, ast.Subscript, ast.Call, ast.Lambda)):
                raise LogicError(f"unsupported construct in constraint {text!r}")
        parsed.append(tree.body)

    lines = []
    for name in sorted(names):
        sort = types.get(name, "Int")
        if sort not in {"Int", "Real", "Bool"}:
            raise LogicError(f"invalid sort for {name!r}: {sort}")
        lines.append(f"(declare-const {name} {sort})")
    for body in parsed:
        lines.append(f"(assert {_smt_term(body)})")
    script = "\n".join(lines)
    return {"smt2": script, "variables": {name: types.get(name, "Int") for name in sorted(names)}}


_NEGATION_PREFIXES = (
    "it is not the case that ",
    "it is false that ",
    "not ",
)

_NEGATION_SUFFIXES = (" is false", " is not true", " is incorrect", " is not the case")


def _normalize_claim(claim: str) -> str:
    text = " ".join(claim.strip().lower().rstrip(".").split())
    return text


def _strip_negation(claim: str) -> tuple[str, bool]:
    """Return (positive_form, negated)."""

    text = _normalize_claim(claim)
    for prefix in _NEGATION_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix):].strip(), True
    for suffix in _NEGATION_SUFFIXES:
        if text.endswith(suffix):
            return text[: -len(suffix)].strip(), True
    return text, False


_NUMERIC_CLAIM = re.compile(
    r"^(?P<key>[a-z][a-z0-9 _-]*?)\s*(?:=|is|equals|of|:)\s*"
    r"(?P<value>-?\d+(?:\.\d+)?)\s*(?P<scale>thousand|million|billion|trillion|k|m|bn)?"
    r"(?P<rest>(?:\s+.*)?)$"
)

_ATTRIBUTION = re.compile(
    r"^(?P<source>[a-z][a-z0-9 _.-]{0,40}?)\s+"
    r"(?:reports|says|claims|states|extracts|gives|indicates)\s+(?:that\s+)?(?P<body>.+)$"
)

_VALUE_FIRST = re.compile(
    r"^(?P<value>-?\d+(?:\.\d+)?)\s*(?P<scale>thousand|million|billion|trillion|k|m|bn)?"
    r"(?:\s+(?:of\s+)?(?P<subject>[a-z][a-z0-9 _-]*))?$"
)

_SCALES = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
    "k": 1e3,
    "m": 1e6,
    "bn": 1e9,
}

_CONTEXT_QUALIFIERS = ("city proper", "metro", "metropolitan", "urban", "estimate", "census", "projection")

CLAIM_CONFLICT_WORDS = {
    "conflict", "conflicting", "contradict", "contradiction", "contradictory",
    "disagree", "disagreement", "inconsistent", "inconsistency", "differ", "different",
}
CLAIM_REPORTING_WORDS = {"reports", "report", "says", "claims", "states", "extracts", "indicates"}


def claim_candidates(query: str) -> list[str]:
    """Split a query into claim-sized fragments that contain numbers."""

    parts = re.split(r"(?<=[.!?;])\s+|\s+and\s+(?=[^.;]*\d)", query)
    claims = [part.strip(" .;") for part in parts if part.strip() and re.search(r"\d", part)]
    return claims or [query]


def has_conflicting_numeric_evidence(query: str) -> bool:
    """Conservative conflict signal: explicit words or 2+ reporting attributions."""

    lowered = query.lower()
    words = set(re.findall(r"[a-z0-9_]+", lowered))
    reporting = len(words & CLAIM_REPORTING_WORDS)
    if not (words & CLAIM_CONFLICT_WORDS) and reporting < 2:
        return False
    return len(re.findall(r"\d+(?:\.\d+)?", query)) >= 2


def _numeric_key(key: str) -> str:
    normalized = " ".join(key.strip().split())
    return normalized[4:] if normalized.startswith("the ") else normalized


def _claim_context(text: str) -> set[str]:
    context = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
    context.update(qualifier for qualifier in _CONTEXT_QUALIFIERS if qualifier in text)
    return context


def _split_subject_context(key: str) -> tuple[str, set[str]]:
    """Separate the measured subject from year/definition context."""

    text = _numeric_key(key)
    context = _claim_context(text)
    text = re.sub(r"\b(?:in|for|during|as of)\s+(?:19|20)\d{2}\b", "", text)
    for qualifier in _CONTEXT_QUALIFIERS:
        text = text.replace(qualifier, "")
    return " ".join(text.split()).strip(" ,"), context


def _parse_numeric(text: str) -> dict[str, Any] | None:
    """Extract subject, value, unit and context from one claim body."""

    match = _NUMERIC_CLAIM.match(text)
    if match:
        subject, context = _split_subject_context(match.group("key"))
        if match.group("rest"):
            context.update(_claim_context(match.group("rest")))
        unit = match.group("scale") or ""
        return {
            "subject": subject,
            "value": float(match.group("value")) * _SCALES.get(unit, 1.0),
            "unit": unit or None,
            "context": sorted(context),
        }
    value_first = _VALUE_FIRST.match(text)
    if value_first:
        unit = value_first.group("scale") or ""
        tail = value_first.group("subject") or ""
        tail = re.split(r"\s+(?:from|in|for|per|according to)\s+", tail)[0]
        subject, context = _split_subject_context(tail)
        return {
            "subject": subject or "reported value",
            "value": float(value_first.group("value")) * _SCALES.get(unit, 1.0),
            "unit": unit or None,
            "context": sorted(context | _claim_context(text)),
        }
    return None


def analyze_claims(claims: list[str]) -> dict[str, Any]:
    """Detect direct negation and numeric contradictions among plain claims.

    This is deliberately conservative: it only reports *direct* contradictions
    it can establish deterministically, never semantic contradictions that
    require world knowledge.
    """

    if not isinstance(claims, list) or not all(isinstance(c, str) for c in claims):
        raise LogicError("claims must be a list of strings")

    positives: dict[str, list[int]] = {}
    negated: dict[str, list[int]] = {}
    for index, claim in enumerate(claims):
        positive, is_negated = _strip_negation(claim)
        target = negated if is_negated else positives
        target.setdefault(positive, []).append(index)

    contradictions: list[dict[str, Any]] = []
    for positive, pos_idx in positives.items():
        for neg_idx in negated.get(positive, []):
            contradictions.append(
                {
                    "type": "negation",
                    "positive": claims[pos_idx[0]],
                    "negative": claims[neg_idx],
                    "indices": [pos_idx[0], neg_idx],
                }
            )

    numeric_entries: dict[str, list[dict[str, Any]]] = {}
    last_subject: str | None = None
    for index, claim in enumerate(claims):
        normalized = _normalize_claim(claim)
        source = None
        attribution = _ATTRIBUTION.match(normalized)
        if attribution:
            source = attribution.group("source").strip()
            normalized = attribution.group("body").strip()
        parsed = _parse_numeric(normalized)
        if not parsed:
            continue
        subject = parsed["subject"]
        if subject == "reported value" and last_subject:
            # A bare "1.5 million" continues the previous claim's subject.
            subject = last_subject
        elif subject != "reported value":
            last_subject = subject
        numeric_entries.setdefault(subject, []).append(
            {
                "index": index,
                "source": source,
                "value": parsed["value"],
                "unit": parsed["unit"],
                "context": parsed["context"],
                "claim": claims[index],
            }
        )

    numeric_groups: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    different_context: list[dict[str, Any]] = []
    for subject, entries in numeric_entries.items():
        values = {round(entry["value"], 10) for entry in entries}
        if len(values) <= 1:
            classification = "same_value"
        elif len({tuple(entry["context"]) for entry in entries}) > 1:
            classification = "different_context"
        else:
            classification = "unresolved_disagreement"
        group = {
            "subject": subject,
            "classification": classification,
            "entries": [
                {
                    "index": entry["index"],
                    "source": entry["source"],
                    "value": entry["value"],
                    "unit": entry["unit"],
                    "context": entry["context"],
                }
                for entry in entries
            ],
        }
        numeric_groups.append(group)
        if classification == "unresolved_disagreement":
            unresolved.append(group)
            # Backward compatibility: the old checker only saw unattributed
            # claims, so only those keep producing a "numeric" contradiction.
            if all(entry["source"] is None for entry in entries):
                contradictions.append(
                    {
                        "type": "numeric",
                        "key": subject,
                        "values": [{"index": e["index"], "value": e["value"]} for e in entries],
                    }
                )
        elif classification == "different_context":
            different_context.append(group)

    return {
        "claims": claims,
        "contradictions": contradictions,
        "consistent": not contradictions,
        "checked": len(claims),
        "numeric_groups": numeric_groups,
        "unresolved_disagreements": unresolved,
        "different_context": different_context,
        "has_unresolved_disagreements": bool(unresolved),
        "method": (
            "direct-negation + numeric-equality + source-attributed subject grouping "
            "(no world knowledge)"
        ),
    }
