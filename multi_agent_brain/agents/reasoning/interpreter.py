"""Deterministic task interpretation.

No LLM is required. The interpreter uses structure in the request plus explicit
keyword rules, and records ambiguities rather than guessing silently.
"""

from __future__ import annotations

import re
from typing import Any

from .schemas import Interpretation

from .engines.logic_engine import claim_candidates, has_conflicting_numeric_evidence

MATH_KEYWORDS = {
    "calculate", "compute", "evaluate", "verify", "equation", "integral", "derivative",
    "simplify", "factor", "solve for", "arithmetic", "sum of", "product of",
}
LOGIC_KEYWORDS = {
    "constraint", "satisf", "smt", "contradiction", "logical", "proposition", "inconsistent",
    "entail", "valid argument", "consistency",
}
GRAPH_KEYWORDS = {
    "graph", "shortest path", "topological", "dag", "node", "edge", "pagerank",
    "connected component", "cycle",
}
STATS_KEYWORDS = {
    "statistic", "statistics", "dataset", "correlation", "regression", "mean", "median",
    "standard deviation", "stdev", "variance", "distribution", "data analysis",
}
RESEARCH_KEYWORDS = {
    "research", "citation", "cite", "sources", "web search", "news", "find information",
    "look up", "latest on",
}
VISION_KEYWORDS = {
    "image", "ocr", "chart", "pdf", "picture", "screenshot", "visual", "diagram",
}
CODING_KEYWORDS = {
    "code", "debug", "implement", "function", "script", "program", "bug", "refactor",
    "unit test", "compile",
}
PLANNING_KEYWORDS = {"plan", "workflow", "decompose", "subtasks", "steps", "schedule"}

_AGENT_INTENTS = {
    "agent.web_research": "web_research",
    "agent.image_analysis": "image_analysis",
    "agent.data_analysis": "data_analysis",
    "agent.code_generation": "code_generation",
}

_EXPLICIT_TASK_INTENTS: dict[str, list[str]] = {
    "verify_math": ["math.verify"],
    "check_logic": ["logic.claims"],
    "solve_constraints": ["logic.solve"],
    "graph_analysis": ["graph.analysis"],
    "plan": ["planning"],
}

_MATH_EXPRESSION = re.compile(r"[-+]?\d[\d\s.+\-*/()^%]*")

# Named functions/constants the deterministic math engine understands
# (see app/mathlogic/math_engine.py ALLOWED_NAMES). Extraction stays an
# allowlist; the engine's AST validation remains the authoritative check.
_MATH_FUNCTION_WORDS = {
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "sqrt", "exp", "log", "ln", "abs", "factorial", "floor", "ceiling", "sign",
}
_MATH_CONSTANT_WORDS = {"pi", "e"}
_MATH_DEGREE_WORDS = {"degree", "degrees", "deg"}
_TRIG_WORDS = {"sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh"}
_MATH_TOKEN = re.compile(
    r"(?P<number>\d+(?:\.\d+)?|\.\d+)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>[+\-*/^%(),])"
    r"|(?P<degree>°)"
)


def _math_token_runs(text: str) -> list[list[str]]:
    """Maximal runs of math tokens; prose between tokens ends a run."""

    runs: list[list[str]] = []
    current: list[str] = []
    last_end = 0
    for match in _MATH_TOKEN.finditer(text):
        gap = text[last_end: match.start()]
        if gap.strip() and current:
            runs.append(current)
            current = []
        last_end = match.end()
        token = match.group(0)
        if match.group("name") is not None:
            lowered = token.lower()
            if lowered in _MATH_FUNCTION_WORDS | _MATH_CONSTANT_WORDS | _MATH_DEGREE_WORDS:
                current.append(lowered)
            else:
                # "sin30" tokenizes as one identifier: split a known function
                # prefix from a trailing number so it can be normalized.
                split = None
                for function in sorted(_MATH_FUNCTION_WORDS, key=len, reverse=True):
                    suffix = lowered[len(function):]
                    if lowered.startswith(function) and suffix.isdigit():
                        split = (function, suffix)
                        break
                if split:
                    current.extend(split)
                elif current:
                    runs.append(current)
                    current = []
        else:
            current.append(token)
    if current:
        runs.append(current)
    return runs


def _normalize_math_run(tokens: list[str]) -> str | None:
    """Turn one token run into a safe infix expression, or None.

    Conventions: trigonometric functions take radians (the engine's documented
    mathematical convention). Explicit degree notation (``°``, ``degrees``) is
    converted to radians only when a trigonometric function is involved.
    """

    names = {token for token in tokens if token in _MATH_FUNCTION_WORDS}
    constants = {token for token in tokens if token in _MATH_CONSTANT_WORDS}
    has_number = any(re.fullmatch(r"\d+(?:\.\d+)?|\.\d+", token) for token in tokens)
    has_degree_marker = "°" in tokens
    if not has_number and not constants:
        return None
    if not names and not constants:
        return None  # plain arithmetic keeps the existing extraction path
    if has_degree_marker and not (names & _TRIG_WORDS):
        # "30 degrees" outside trigonometry is not a radian conversion.
        return None
    expression = " ".join(tokens)
    expression = re.sub(r"\b(?:degrees?|deg)\b", "°", expression, flags=re.IGNORECASE)
    expression = re.sub(r"(?<![\w.])e(?![\w.])", "E", expression)
    if "°" in expression:
        expression = re.sub(r"(\d+(?:\.\d+)?)\s*°", r"(\1*pi/180)", expression)
    expression = re.sub(
        r"\b(" + "|".join(sorted(_MATH_FUNCTION_WORDS)) + r")\s+(\d+(?:\.\d+)?)",
        r"\1(\2)",
        expression,
    )
    # Implicit multiplication: "2 pi" -> "2*pi", "2 sin(30)" -> "2*sin(30)".
    expression = re.sub(r"(\d|\))\s+(?=[A-Za-z(])", r"\1*", expression)
    expression = " ".join(expression.split())
    try:
        from .engines.math_engine import validate_expression

        validate_expression(expression)
    except Exception:  # noqa: BLE001 - any validation error means "not math"
        return None
    return expression


def _function_expression(text: str) -> str | None:
    """Longest valid expression that uses a named function or constant."""

    candidates: list[str] = []
    for tokens in _math_token_runs(text):
        normalized = _normalize_math_run(tokens)
        if normalized:
            candidates.append(normalized)
    if not candidates:
        return None
    return max(candidates, key=len)

_CONTEXT_DATA_KEYS = (
    "expression", "left", "lhs", "values", "x", "y", "edges", "constraints", "smt2",
    "claims", "premises", "distance", "time", "speed", "data", "dataset",
)
_COMPUTATION_VERBS = {"calculate", "compute", "find", "determine", "estimate", "derive"}
_MEASUREMENT_NOUNS = {
    "speed", "distance", "time", "rate", "probability", "percentage", "percent", "average",
    "cost", "price", "budget", "total", "sum", "area", "volume", "interest", "profit",
    "margin", "discount",
}


def missing_information(query: str, context: dict[str, Any]) -> list[str]:
    """Conservatively name essential inputs that are absent, if any.

    Only fires when the request asks for a computation, supplies no numbers or
    structured data, and names a measurable quantity. Open-ended questions are
    never flagged. Shape formulas are checked even when some numbers exist
    (e.g. a rectangle area needs both length and width).
    """

    text = query.lower()
    available = set(context)

    if "rectangle" in text and any(word in text for word in ("area", "perimeter")):
        needs = {"length", "width"}
        present = {name for name in needs if _contains(text, {name}) or name in available}
        if present != needs:
            return sorted(needs - present)
    if "circle" in text and "area" in text and not (_contains(text, {"radius", "diameter"}) or "radius" in available):
        return ["radius"]
    if "triangle" in text and "area" in text:
        missing = [name for name in ("base", "height") if not _contains(text, {name}) and name not in available]
        if missing:
            return missing

    if any(key in context for key in _CONTEXT_DATA_KEYS):
        return []
    if not _contains(text, _COMPUTATION_VERBS) or re.search(r"\d", text):
        return []
    if "average speed" in text or ("speed" in text and ("average" in text or "calculate" in text)):
        return ["distance", "time"]
    nouns = sorted(noun for noun in _MEASUREMENT_NOUNS if _contains(text, {noun}))
    if nouns:
        return ["numeric values for " + ", ".join(nouns)]
    return []


def _contains(text: str, keywords: set[str]) -> bool:
    """Whole-word/phrase match so e.g. 'photograph' does not match 'graph'."""

    lowered = text.lower()
    for keyword in keywords:
        pattern = r"(?<![a-z0-9_])" + re.escape(keyword) + r"(?![a-z0-9_])"
        if re.search(pattern, lowered):
            return True
    return False


# --------------------------------------------------------------- symbolic extraction
#
# _MATH_EXPRESSION is anchored on a digit and its character class holds no letters, so
# any expression with a variable came out mangled: "x**3 + 2*x" extracted as "3 + 2*",
# and "solve x**2 - 4 = 0" became "verify that 2 - 4 equals 0" -- a confident wrong
# reading, which is worse than no reading. Candidates are now parsed by the engine
# before they are believed, and symbols are extracted properly rather than dropped.

_SYMBOLIC_RUN = re.compile(r"[A-Za-z_0-9.][A-Za-z_0-9.\s+\-*/()^%,]*")

#: Prose that may sit next to an expression but is never part of one.
_PROSE_WORDS = frozenset({
    "what", "whats", "is", "are", "the", "of", "for", "find", "compute", "calculate",
    "evaluate", "solve", "simplify", "expand", "factor", "derivative", "derive",
    "differentiate", "integral", "integrate", "antiderivative", "with", "respect",
    "to", "please", "value", "result", "answer", "and", "then", "a", "an", "me",
    "give", "work", "out", "equals", "equal", "be", "it", "this", "that", "wrt",
    "dx", "dy", "dt", "order", "second", "first", "third", "verify", "check",
    "show", "prove", "if", "when", "where", "how", "much", "many", "does",
    # Words that name the operation rather than part of the expression.
    "root", "roots", "zero", "zeros", "zeroes", "solution", "solutions",
    "same", "as", "equivalent", "identical", "respect", "versus", "vs",
})

_MATH_OPERATION_WORDS = (
    ("derivative", ("derivative", "differentiate", "derive", "d/dx")),
    ("integral", ("integral", "integrate", "antiderivative")),
    ("solve", ("solve", "root", "roots", "zeros", "zeroes")),
    ("simplify", ("simplify", "expand", "factor", "factorise", "factorize")),
)


#: Phrases that separate two expressions being compared for equivalence.
_EQUIVALENCE_SPLITS = (
    " the same as ", " equivalent to ", " equal to ", " equals ", " identical to ",
)


def equivalence_pair(text: str) -> tuple[str, str] | None:
    """Two expressions a question asks us to compare, written in words.

    "Is (x+1)**2 the same as x**2+2*x+1?" asks for verify_equivalence, but without an
    "=" the arithmetic path never sees two sides.
    """
    lowered = text.lower()
    for phrase in _EQUIVALENCE_SPLITS:
        index = lowered.find(phrase)
        if index == -1:
            continue
        left = symbolic_expression(text[:index])
        right = symbolic_expression(text[index + len(phrase):])
        if left and right:
            return left, right
    return None


def detect_math_operation(text: str) -> str | None:
    """Which symbolic operation the question asks for, if any."""
    lowered = text.lower()
    for operation, words in _MATH_OPERATION_WORDS:
        if any(word in lowered for word in words):
            return operation
    return None


_LEADING_WORD = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\b")
_TRAILING_WORD = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*$")


def _strip_prose(candidate: str) -> str:
    """Drop leading and trailing prose words, keeping the original spacing.

    Spacing matters: re-joining tokens dropped the space after a closing paren and
    glued "sin(x)*cos(x) with" into the single identifier "sin(x)*cos(x)with", which
    then failed to parse and lost the expression entirely.
    """
    text = candidate.strip()
    while True:
        match = _LEADING_WORD.match(text)
        if not match or match.group(1).lower() not in _PROSE_WORDS:
            break
        text = text[match.end():].lstrip()
    while True:
        match = _TRAILING_WORD.search(text)
        if not match or match.group(1).lower() not in _PROSE_WORDS:
            break
        text = text[: match.start()].rstrip()
    return text.strip()


def _is_computation(expression: str) -> bool:
    """A bare word is a noun, not a computation.

    SymPy parses any identifier as a symbol, so "Compare" and "capital" validate
    perfectly well and would be reported as expressions. An expression has to actually
    combine something: an operator, a function call, or a pure number.
    """
    body = expression.strip()
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", body):
        return True                       # a plain number is a valid trivial expression
    if re.search(r"[+\-*/^%]", body):
        return True                       # an operator combines terms
    if re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\(", body):
        return True                       # a call such as sqrt(2)
    return False


def _engine_accepts(expression: str) -> bool:
    """True when the deterministic engine can actually parse this expression."""
    if not expression or not any(ch.isdigit() or ch.isalpha() for ch in expression):
        return False
    if not _is_computation(expression):
        return False
    # A prose word anywhere inside becomes a free symbol and the expression stops
    # meaning what it says: "15% of" parses as Mod(15, of).
    for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression):
        if name.lower() in _PROSE_WORDS:
            return False
    try:
        from .engines.math_engine import safe_parse, validate_expression

        validate_expression(expression)
        safe_parse(expression)
        return True
    except Exception:  # noqa: BLE001 - anything unparseable is simply not an expression
        return False


def symbolic_expression(text: str) -> str | None:
    """Longest sub-expression of the text that the math engine accepts.

    Returns None rather than a guess: an unparseable fragment must not become a
    "verified" result.
    """
    candidates: list[str] = []
    for match in _SYMBOLIC_RUN.finditer(text.replace("^", "**")):
        raw = match.group(0).strip()
        stripped = _strip_prose(raw)
        for attempt in (stripped, raw):
            attempt = attempt.strip().strip(",")
            if not attempt:
                continue
            candidates.append(attempt)
            # Trim one trailing token at a time: "x**3 + 2*x dx" -> "x**3 + 2*x".
            parts = attempt.split()
            for cut in range(1, min(len(parts), 6)):
                candidates.append(" ".join(parts[:-cut]))
    best: str | None = None
    for candidate in candidates:
        cleaned = candidate.rstrip("+-*/^%,. ").strip()
        if not cleaned or not any(ch.isdigit() or ch.isalpha() for ch in cleaned):
            continue
        if cleaned.lower() in _PROSE_WORDS:
            continue
        if not _engine_accepts(cleaned):
            continue
        if best is None or len(cleaned) > len(best):
            best = cleaned
    return best


def extract_math(query: str, context: dict[str, Any]) -> dict[str, Any]:
    """Extract a maths problem, never returning something the engine cannot parse.

    The legacy digit-anchored extraction is kept because it handles prose arithmetic
    and percentage chains well, but anything it produces is now parsed by the engine
    before it is believed. Without that gate "solve x**2 - 4 = 0" came back as
    expression "2 - 4" with expected "0", and the agent confidently answered a question
    nobody asked.
    """
    raw = _extract_math_raw(query, context)
    explicit = any(key in context for key in
                   ("expression", "left", "right", "lhs", "expected"))

    def usable(value: object) -> bool:
        return _engine_accepts(str(value)) if value is not None else False

    if raw and not explicit:
        if "left" in raw and "right" in raw:
            if usable(raw["left"]) and usable(raw["right"]):
                return raw
        elif usable(raw.get("expression")):
            if "expected" not in raw or usable(raw["expected"]):
                # The digit-anchored regex truncates: "x**2 - 4 = 0" yields "2 - 4",
                # which parses perfectly and means something else entirely. When the
                # symbolic reading is strictly longer it recovered variables the regex
                # dropped, so it is the better reading of the same text.
                symbolic = symbolic_expression(query)
                if symbolic and len(symbolic) > len(str(raw["expression"])):
                    raw = dict(raw, expression=symbolic)
                return raw
        # Whatever came back does not parse; fall through to the symbolic path.
        raw = {}

    if raw:
        return raw

    pair = equivalence_pair(query)
    if pair:
        return {"left": pair[0], "right": pair[1]}
    expression = symbolic_expression(query)
    if expression:
        result: dict[str, Any] = {"expression": expression}
        if "expected" in context:
            result["expected"] = context["expected"]
        return result
    return {}


def _extract_math_raw(query: str, context: dict[str, Any]) -> dict[str, Any]:
    if "left" in context and "right" in context:
        return {"left": context["left"], "right": context["right"]}
    if "expression" in context:
        result = {"expression": context["expression"]}
        if "expected" in context:
            result["expected"] = context["expected"]
        return result
    if "lhs" in context:
        return {"lhs": context["lhs"], "rhs": context.get("rhs", "0"), "symbol": context.get("symbol", "x")}

    text = query.strip().rstrip("?.!")
    chain = _percentage_chain(text)
    if chain:
        return {"expression": chain}
    if "=" in text and re.search(r"\d", text):
        left, right = text.split("=", 1)
        left_match = _MATH_EXPRESSION.search(_translate_nl_math(left))
        right_match = _MATH_EXPRESSION.search(_translate_nl_math(right))
        if left_match and right_match:
            return {"expression": left_match.group(0).strip(), "expected": right_match.group(0).strip()}
        left_fn = _function_expression(_translate_nl_math(left))
        right_fn = _function_expression(_translate_nl_math(right))
        if left_fn and right_fn:
            return {"expression": left_fn, "expected": right_fn}

    translated = _translate_nl_math(text)
    function_expression = _function_expression(translated)
    if function_expression:
        result: dict[str, Any] = {"expression": function_expression.replace("^", "**")}
        if "expected" in context:
            result["expected"] = context["expected"]
        return result
    matches = [m for m in _MATH_EXPRESSION.finditer(translated) if any(ch.isdigit() for ch in m.group(0))]
    if matches:
        best = max(matches, key=lambda m: len(m.group(0)))
        expression = _clean_expression(best.group(0))
        # The digit-anchored regex can start inside a parenthesis ("(5+3)*4"
        # matches "5+3)*4"); restore only parens that are really adjacent.
        prefix = translated[: best.start()]
        while expression.count(")") > expression.count("(") and prefix.rstrip().endswith("("):
            expression = "(" + expression
            prefix = prefix.rstrip()[:-1]
        if (
            not re.search(r"[+\-*/^%]", expression.rstrip("%").lstrip("+-"))
            and "expected" not in context
            and text.strip() != expression
        ):
            # A lone number inside prose is not a meaningful computation; do not
            # turn it into a misleading "verified" result.
            return {}
        result: dict[str, Any] = {"expression": expression.replace("^", "**")}
        if "expected" in context:
            result["expected"] = context["expected"]
        return result
    return {}


_WORD_OPERATORS = [
    (r"\bmultiplied by\b", "*"),
    (r"\btimes\b", "*"),
    (r"\bdivided by\b", "/"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
    (r"\bto the power of\b", "**"),
]


def _translate_nl_math(text: str) -> str:
    """Translate common English arithmetic into an infix expression.

    Only explicit numeric patterns are translated; the result still goes
    through the AST-validated SymPy engine (no eval).
    """

    translated = text
    # "40% of 120" -> (40/100*120); never "40% of developers".
    translated = re.sub(
        r"(\d+(?:\.\d+)?)\s*%\s*of\s+(\d+(?:\.\d+)?)",
        r"(\1/100*\2)",
        translated,
        flags=re.IGNORECASE,
    )
    for pattern, operator in _WORD_OPERATORS:
        translated = re.sub(pattern, f" {operator} ", translated, flags=re.IGNORECASE)
    percent_count = len(re.findall(r"\d+(?:\.\d+)?\s*%", text))
    if percent_count == 1:
        translated = re.sub(
            r"(\d+(?:\.\d+)?)\s+(?:increased|increases|raised|goes up)\s+by\s+(\d+(?:\.\d+)?)\s*%",
            r"(\1*(1+\2/100))",
            translated,
            flags=re.IGNORECASE,
        )
        translated = re.sub(
            r"(\d+(?:\.\d+)?)\s+(?:decreased|decreases|reduced|reduces|down)\s+by\s+(\d+(?:\.\d+)?)\s*%",
            r"(\1*(1-\2/100))",
            translated,
            flags=re.IGNORECASE,
        )
        translated = re.sub(
            r"(\d+(?:\.\d+)?)\s+(?:with|after)\s+(?:a\s+)?(\d+(?:\.\d+)?)\s*%\s*(?:discount|off|reduction)",
            r"(\1*(1-\2/100))",
            translated,
            flags=re.IGNORECASE,
        )
    return translated


def _clean_expression(expression: str) -> str:
    expression = expression.strip(" ,;:.")
    while expression.count(")") > expression.count("(") and expression.endswith(")"):
        expression = expression[:-1].rstrip()
    if expression.count("(") > expression.count(")"):
        expression += ")" * (expression.count("(") - expression.count(")"))
    return " ".join(expression.split())


def _extract_number_list(text: str) -> list[float]:
    return [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", text)]


_PERCENT_CHAIN_BLOCKERS = {"each", "categories", "category", "respectively", "breakdown", "split"}
_PERCENT_CHAIN_TRIGGERS = re.compile(r"\b(how many|calculate|compute|what is|find)\b", re.IGNORECASE)


def _percentage_chain(text: str) -> str | None:
    """Bounded multi-step percentage chain (single requested quantity only).

    Example: "120 employees, 40% are developers, 25% of developers are backend"
    -> (120*40/100*25/100) = 12.
    """

    if not _PERCENT_CHAIN_TRIGGERS.search(text):
        return None
    lowered = text.lower()
    if any(word in lowered for word in _PERCENT_CHAIN_BLOCKERS):
        return None
    percents = list(re.finditer(r"(\d+(?:\.\d+)?)\s*%", text))
    if len(percents) < 2:
        return None
    base = None
    for match in re.finditer(r"\d+(?:\.\d+)?", text):
        if any(percent.start() <= match.start() < percent.end() for percent in percents):
            continue
        base = match.group(0)
        break
    if base is None:
        return None
    expression = base
    for percent in percents:
        value = percent.group(1)
        before = text[max(0, percent.start() - 30): percent.start()].lower()
        after = text[percent.end(): percent.end() + 30].lower()
        if "discount" in after or re.match(r"\s*(off|less|reduction)", after):
            expression = f"({expression}*(1-{value}/100))"
        elif "increase" in before or re.match(r"\s*(more|up)", after):
            expression = f"({expression}*(1+{value}/100))"
        else:
            expression = f"({expression}*{value}/100)"
    return expression


def interpret(task_type: str, query: str, context: dict[str, Any]) -> Interpretation:
    intents: list[str] = []
    capabilities: list[str] = []
    ambiguities: list[str] = []
    extracted: dict[str, Any] = {}
    normalized_type = (task_type or "auto").strip()

    if normalized_type in _EXPLICIT_TASK_INTENTS:
        intents.extend(_EXPLICIT_TASK_INTENTS[normalized_type])
    elif normalized_type == "delegate":
        capability = context.get("capability") or context.get("agent_capability")
        if not capability:
            if _contains(query, RESEARCH_KEYWORDS):
                capability = "web_research"
            elif _contains(query, VISION_KEYWORDS):
                capability = "image_analysis"
            elif _contains(query, CODING_KEYWORDS):
                capability = "code_generation"
            elif _contains(query, STATS_KEYWORDS):
                capability = "data_analysis"
        if capability:
            intents.append(f"agent.{capability}")
        else:
            ambiguities.append("delegate task type given but no target capability could be inferred")

    if normalized_type in {"auto", "general", "analyze"} or not intents:
        if "smt2" in context or "constraints" in context:
            intents.append("logic.solve")
        if "claims" in context:
            intents.append("logic.claims")
        if "premises" in context:
            intents.append("logic.propositional")
        if "edges" in context:
            intents.append("graph.analysis")
        if "values" in context or ("x" in context and "y" in context):
            if _contains(query, {"regression", "fit", "line"}):
                intents.append("stats.regression")
            elif _contains(query, {"correlation"}):
                intents.append("stats.correlation")
            else:
                intents.append("stats.describe")
        if any(key in context for key in ("expression", "left", "lhs")):
            intents.append("math.verify" if "expected" in context else "math.evaluate")
        elif (
            _contains(query, MATH_KEYWORDS)
            or re.search(r"\d\s*[+\-*/^]\s*\d", query)
            or re.search(r"\d\s*[+\-*/^]\s*\d", _translate_nl_math(query))
            or _function_expression(_translate_nl_math(query)) is not None
            or _percentage_chain(query) is not None
            # Symbolic questions carry no two-digit arithmetic and may use none of the
            # keywords ("d/dx of x**3"), so ask the engine directly whether the text
            # holds an expression it can work with.
            or detect_math_operation(query) is not None
            or symbolic_expression(query) is not None
        ):
            intents.append("math.verify")
        if _contains(query, LOGIC_KEYWORDS):
            intents.append("logic.claims" if "contradiction" in query.lower() or "claims" in context else "logic.solve")
        if has_conflicting_numeric_evidence(query) and "claims" not in context:
            extracted["claims"] = claim_candidates(query)
            intents.append("logic.claims")
        if _contains(query, GRAPH_KEYWORDS):
            intents.append("graph.analysis")
        if _contains(query, RESEARCH_KEYWORDS):
            intents.append("agent.web_research")
        if _contains(query, VISION_KEYWORDS):
            intents.append("agent.image_analysis")
        if _contains(query, CODING_KEYWORDS):
            intents.append("agent.code_generation")
        if (
            _contains(query, STATS_KEYWORDS)
            and "stats.describe" not in intents
            and "stats.regression" not in intents
            and "claims" not in extracted
        ):
            if "x" in context and "y" in context:
                intents.append("stats.correlation")
            elif "values" in context:
                intents.append("stats.describe")
            else:
                parsed_values = _extract_number_list(query)
                if parsed_values:
                    extracted["values"] = parsed_values
                    intents.append("stats.describe")
                else:
                    ambiguities.append(
                        "statistics requested but no dataset values were provided; "
                        "supply values or a dataset instead of delegating to a simulated agent"
                    )
        if _contains(query, PLANNING_KEYWORDS):
            intents.append("planning")

    # De-duplicate while preserving order.
    intents = list(dict.fromkeys(intents))

    for intent in intents:
        if intent.startswith("agent."):
            capabilities.append(f"agent:{_AGENT_INTENTS.get(intent, intent.split('.', 1)[1])}")
        elif intent == "general.reason":
            capabilities.append("general.reason")
        elif intent in {"logic.solve", "logic.claims", "logic.propositional"}:
            capabilities.append("logic.solve" if intent == "logic.solve" else "logic.consistency")
        elif intent == "graph.analysis":
            capabilities.append("graph.analysis")
        elif intent.startswith("stats."):
            capabilities.append(intent)
        elif intent.startswith("math."):
            capabilities.append(intent)
        elif intent == "planning":
            capabilities.append("planning")

    if not intents:
        intents = ["general.reason"]
        capabilities = ["general.reason"]
        ambiguities.append("no deterministic capability matched the request")

    math_intents = [i for i in intents if i.startswith("math.")]
    math_fields: dict[str, Any] = {}
    if math_intents:
        math_fields = extract_math(query, context)
        if math_fields:
            extracted["math"] = math_fields
        else:
            intents = [i for i in intents if not i.startswith("math.")]
            ambiguities.append(
                "math request has no usable numeric expression; provide an explicit expression "
                "or structured context (for example distance and time)"
            )
    if "expected" in math_fields and "expected" not in context:
        ambiguities.append("expected math value was inferred from the query text")
    for item in missing_information(query, context):
        ambiguities.append(f"missing required information: {item}")
    ambiguities = list(dict.fromkeys(ambiguities))

    if not intents:
        intents = ["general.reason"]
        capabilities = ["general.reason"]

    return Interpretation(
        task_type=normalized_type,
        intents=intents,
        capabilities=list(dict.fromkeys(capabilities)),
        extracted=extracted,
        ambiguities=ambiguities,
        note="Deterministic rule-based interpretation (no LLM).",
    )
