"""Tests for the Reasoning Agent.

Runs fully offline: the Ollama client is substituted, so the suite exercises the
deterministic engines, interpretation, planning, verification, the numeric guard and
all three effort modes without a model server.

The mathematical and logical assertions check results that are true independently of
this code (the derivative of x**3 is 3*x**2; affirming the consequent is invalid), not
whatever the implementation happens to return.
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest

from multi_agent_brain.agents.reasoning import ReasoningAgent
from multi_agent_brain.agents.reasoning.effort import (
    DEFAULT_EFFORT, PROFILES, VALID_EFFORTS, normalize_effort, profile_for,
)
from multi_agent_brain.agents.reasoning.engines import (
    graph_engine, logic_engine, math_engine, numeric_engine,
)
from multi_agent_brain.agents.reasoning.executor import execute_plan
from multi_agent_brain.agents.reasoning.interpreter import (
    detect_math_operation, equivalence_pair, extract_math, interpret,
    symbolic_expression,
)
from multi_agent_brain.agents.reasoning.planner import build_plan
from multi_agent_brain.agents.reasoning.verifier import (
    NumericGuard, collect_numbers, verify_results,
)
from multi_agent_brain.scheduler.execution_context import ExecutionContext


# --------------------------------------------------------------------------- doubles

class FakeClient:
    """Stands in for OllamaClient: returns queued replies, records the prompts."""

    def __init__(self, replies=None, error=None, model="fake-model"):
        self.replies = list(replies or [])
        self.error = error
        self.model = model
        self.prompts = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        if not self.replies:
            return json.dumps({"answer": "no reply queued", "caveats": []})
        return self.replies.pop(0)


def narration(answer="", reasoning="", caveats=None):
    return json.dumps({"answer": answer, "reasoning": reasoning,
                       "caveats": caveats or []})


def ctx(description="Reason about it", inputs=None, task_id="R1", metadata=None):
    return ExecutionContext(
        task_id=task_id, user_goal="demo", task_description=description,
        resolved_inputs=inputs or {}, available_tools=[], metadata=metadata or {})


def agent(client=None, effort="low", grounding="strict", tmp_path=None):
    return ReasoningAgent(
        text_client=client if client is not None else FakeClient(),
        effort=effort, grounding=grounding,
        output_dir=str((tmp_path or ".") if tmp_path is None
                       else tmp_path / "reasoning_out"))


# ====================================================== engines: symbolic mathematics

def test_arithmetic_is_exact():
    assert math_engine.evaluate("12 * 8 + 4")["numeric"] == 100
    assert math_engine.evaluate("2 + 2")["numeric"] == 4


def test_derivative_is_correct():
    assert math_engine.derivative("x**3 + 2*x", "x")["derivative"] == "3*x**2 + 2"


def test_second_derivative():
    assert math_engine.derivative("x**3", "x", 2)["derivative"] == "6*x"


def test_integral_is_correct():
    result = math_engine.integrate("x**2", "x")
    assert "x**3/3" in str(result)


def test_equation_solving():
    solutions = math_engine.solve_equation("x**2 - 4")["solutions"]
    assert sorted(map(str, solutions)) == ["-2", "2"]


def test_equivalence_is_decided_symbolically():
    assert math_engine.verify_equivalence("(x+1)**2", "x**2+2*x+1")["equal"] is True
    wrong = math_engine.verify_equivalence("(x+1)**2", "x**2+1")
    assert wrong["equal"] is False
    assert wrong["difference"] == "2*x", "the difference explains why they differ"


@pytest.mark.parametrize("expression", [
    "__import__('os').system('echo pwned')",
    "().__class__.__bases__",
    "[i for i in range(9)]",
    "lambda: 1",
    "a.b",
    "open('x')",
])
def test_unsafe_expressions_are_refused(expression):
    with pytest.raises(math_engine.UnsafeExpressionError):
        math_engine.validate_expression(expression)


def test_safe_expressions_are_accepted():
    for expression in ("sqrt(144)", "sin(pi/2)", "x**2 + 3*x - 1", "factorial(5)"):
        math_engine.validate_expression(expression)


# ================================================================== engines: logic

def test_contradiction_is_detected():
    assert logic_engine.check_propositional(["A", "Not(A)"])["consistent"] is False


def test_consistent_premises_get_a_witness():
    result = logic_engine.check_propositional(["Or(A,B)", "Not(A)"])
    assert result["consistent"] is True
    assert result["witness"], "a consistent set should come with a satisfying assignment"


def test_modus_ponens_is_valid():
    assert logic_engine.check_propositional(["Implies(A,B)", "A"], "B")["entails"] is True


def test_modus_tollens_is_valid():
    result = logic_engine.check_propositional(["Implies(A,B)", "Not(B)"], "Not(A)")
    assert result["entails"] is True


def test_affirming_the_consequent_is_invalid_and_explained():
    """The classic fallacy, with the counterexample that refutes it."""
    result = logic_engine.check_propositional(["Implies(A,B)", "B"], "A")
    assert result["entails"] is False
    assert result["counterexample"] == {"A": False, "B": True}


def test_connective_names_stay_callable():
    """Regression: every identifier became a Symbol, so Implies stopped being a function.

    `Implies(A, B)` raised "'Symbol' object is not callable" and only the operator
    spelling `A >> B` worked.
    """
    by_name = logic_engine.check_propositional(["Implies(A,B)", "A"], "B")
    by_operator = logic_engine.check_propositional(["A >> B", "A"], "B")
    assert by_name["entails"] == by_operator["entails"] is True


def test_smt_without_z3_explains_itself():
    if logic_engine.Z3_AVAILABLE:
        pytest.skip("z3 is installed, so the degraded path cannot be exercised")
    with pytest.raises(logic_engine.LogicError) as excinfo:
        logic_engine.solve_smt2("(assert true)")
    assert "z3-solver" in str(excinfo.value)
    assert "check_propositional" in str(excinfo.value), \
        "the error should name the path that still works"


# ============================================================ engines: graphs, stats

def test_graph_summary():
    result = graph_engine.analyze(edges=[["a", "b"], ["b", "c"]], nodes=["a", "b", "c"])
    assert result["node_count"] == 3
    assert result["edge_count"] == 2


def test_shortest_path():
    result = graph_engine.analyze(
        edges=[["a", "b"], ["b", "d"], ["a", "d"]], operation="shortest_path",
        source="a", target="d")
    assert result["path"] == ["a", "d"]


def test_statistics_are_computed():
    assert numeric_engine.describe([1, 2, 3, 4, 100])["mean"] == 22.0


def test_regression_recovers_a_known_line():
    result = numeric_engine.linear_regression([1, 2, 3, 4], [2, 4, 6, 8])
    assert result["slope"] == pytest.approx(2.0)
    assert result["r_squared"] == pytest.approx(1.0)


# ========================================================== interpretation: extraction

@pytest.mark.parametrize("question,expected", [
    ("Compute the derivative of x**3 + 2*x", "x**3 + 2*x"),
    ("find the roots of x**2 - 5*x + 6", "x**2 - 5*x + 6"),
    ("integrate x**2 dx", "x**2"),
    ("differentiate sin(x)*cos(x) with respect to x", "sin(x)*cos(x)"),
    ("what are the zeros of x**2 - 9", "x**2 - 9"),
])
def test_symbolic_expressions_survive_extraction(question, expected):
    """Regression: the digit-anchored regex dropped every variable.

    "x**3 + 2*x" came out as "3 + 2*", which does not parse, and
    "solve x**2 - 4 = 0" came out as expression "2 - 4" with expected "0" -- a
    confident answer to a question nobody asked.
    """
    assert extract_math(question, {}).get("expression") == expected


def test_solve_keeps_its_variable():
    assert extract_math("solve x**2 - 4 = 0", {})["expression"] == "x**2 - 4"


@pytest.mark.parametrize("question", [
    "Who wrote Hamlet?", "Compare renting versus buying", "what is the capital of France",
])
def test_prose_is_not_mistaken_for_mathematics(question):
    """SymPy parses any word as a symbol, so "Compare" validated as an expression."""
    assert extract_math(question, {}) == {}
    assert symbolic_expression(question) is None


@pytest.mark.parametrize("question,operation", [
    ("Compute the derivative of x**2", "derivative"),
    ("integrate x**2", "integral"),
    ("solve x**2 - 1 = 0", "solve"),
    ("simplify (x+1)**2", "simplify"),
    ("What is 2+2?", None),
])
def test_operation_detection(question, operation):
    assert detect_math_operation(question) == operation


def test_equivalence_asked_in_words():
    assert equivalence_pair("Is (x+1)**2 the same as x**2+2*x+1?") == \
        ("(x+1)**2", "x**2+2*x+1")


def test_percentage_chain_still_works():
    assert extract_math("evaluate 15% of 240", {})["expression"] == "15/100*240"


def test_out_of_scope_question_records_an_ambiguity():
    interp = interpret("auto", "Who wrote Hamlet?", {})
    assert interp.ambiguities, "an unmatched question must say so, not guess"


# ============================================================ effort: the three modes

def test_three_modes_exist():
    assert VALID_EFFORTS == ("low", "medium", "high")
    assert set(PROFILES) == {"low", "medium", "high"}


def test_low_makes_no_model_calls():
    """The whole point of low: zero load on the shared Ollama server."""
    low = PROFILES["low"]
    assert low.max_model_calls == 0
    assert low.uses_model is False
    assert low.narrate is False and low.self_critique is False


def test_effort_increases_monotonically():
    low, medium, high = PROFILES["low"], PROFILES["medium"], PROFILES["high"]
    assert low.max_model_calls < medium.max_model_calls < high.max_model_calls
    assert low.max_subtasks < medium.max_subtasks < high.max_subtasks
    assert high.self_critique and not medium.self_critique
    # Medium budgets a second call only as a correction of its own rejected output,
    # never as extra deliberation: it still narrates exactly once when that works.
    assert medium.max_model_calls == 2 and not medium.model_planning


@pytest.mark.parametrize("value,expected", [
    ("low", "low"), ("LOW", "low"), ("minimal", "low"), ("fast", "low"),
    ("medium", "medium"), ("normal", "medium"), ("balanced", "medium"),
    ("high", "high"), ("deep", "high"), ("thorough", "high"), ("max", "high"),
    ("effort=high", "high"), ("reasoning: low", "low"),
    (None, DEFAULT_EFFORT), ("", DEFAULT_EFFORT), ("nonsense", DEFAULT_EFFORT),
])
def test_effort_is_normalised(value, expected):
    assert normalize_effort(value) == expected


def test_profile_lookup_never_raises():
    assert profile_for("gibberish").name == DEFAULT_EFFORT


def test_effort_caps_the_plan():
    """A mode is a budget: a long plan is truncated, and says it was."""
    context = {"premises": ["A", "B"], "edges": [["a", "b"]], "values": [1, 2, 3],
               "expression": "2+2"}
    interp = interpret("auto", "do everything", context)
    capped = build_plan(interp, "do everything", context, profile_for("low"))
    assert len(capped.subtasks) <= PROFILES["low"].max_subtasks
    if len(capped.subtasks) == PROFILES["low"].max_subtasks:
        assert "capped" in capped.rationale


# ===================================================== planning and execution

@pytest.mark.asyncio
async def test_plan_executes_and_verifies():
    interp = interpret("auto", "Compute the derivative of x**3", {})
    plan = build_plan(interp, "Compute the derivative of x**3", {}, profile_for("low"))
    assert [s.capability for s in plan.subtasks] == ["math.derivative"]
    results = await execute_plan(plan.subtasks, 20.0)
    report = verify_results(plan, results)
    assert report.passed is True
    assert report.confidence == 1.0


@pytest.mark.asyncio
async def test_an_unparseable_expression_fails_the_subtask_not_the_agent():
    from multi_agent_brain.agents.reasoning.schemas import Plan, Subtask
    plan = Plan(plan_id="p", goal="g", rationale="r", subtasks=[Subtask(
        id="m1", kind="math", capability="math.evaluate", description="d",
        inputs={"operation": "evaluate", "expression": "3 + 2*"})])
    results = await execute_plan(plan.subtasks, 20.0)
    assert results["m1"].status == "error"
    assert results["m1"].error


@pytest.mark.asyncio
async def test_an_engine_error_surfaces_at_once_not_at_the_timeout():
    """Regression: a lost exception looked like a slow engine.

    The worker thread handed the exception to the loop through a closure over
    `except ... as exc`, which Python unbinds when the block exits. When the thread
    got there first the callback raised NameError, the future was never resolved, and
    the error only appeared when the 20s timeout fired. Being a race, it surfaced
    intermittently.
    """
    import time as _time
    from multi_agent_brain.agents.reasoning.schemas import Subtask

    subtask = Subtask(id="m1", kind="math", capability="math.evaluate",
                      description="d",
                      inputs={"operation": "evaluate", "expression": "3 + 2*"})
    for _ in range(5):
        started = _time.perf_counter()
        results = await execute_plan([subtask], 20.0)
        elapsed = _time.perf_counter() - started
        assert results["m1"].status == "error"
        assert "UnsafeExpressionError" in results["m1"].error
        assert elapsed < 5.0, f"the error took {elapsed:.1f}s; it was lost until timeout"


@pytest.mark.asyncio
async def test_engine_threads_do_not_block_interpreter_exit():
    """Abandoning a runaway call must really abandon it.

    asyncio.to_thread uses non-daemon executor threads that are joined at loop
    shutdown, so a pathological SymPy integral held teardown for 138 seconds -- the
    process waited for work it had already given up on, with three other agents
    running beside it.
    """
    import threading as _threading
    from multi_agent_brain.agents.reasoning.executor import _spawn

    loop = asyncio.get_running_loop()
    started = _threading.Event()
    release = _threading.Event()

    def blocker():
        started.set()
        release.wait(30)
        return "done"

    future = _spawn(blocker, loop)
    assert started.wait(5)
    worker = next(t for t in _threading.enumerate()
                  if t.name == "reasoning-engine" and t.is_alive())
    assert worker.daemon is True, "a non-daemon engine thread would block exit"
    release.set()
    assert await asyncio.wait_for(future, 10) == "done"


@pytest.mark.asyncio
async def test_a_slow_engine_call_is_abandoned():
    """SymPy is synchronous; a runaway integral must not hold the shared event loop."""
    from multi_agent_brain.agents.reasoning.schemas import Subtask
    subtask = Subtask(id="m1", kind="math", capability="math.integral",
                      description="d",
                      inputs={"operation": "integral",
                              "expression": "exp(x**5)*sin(x**3)*log(x)**4",
                              "symbol": "x"})
    results = await execute_plan([subtask], 0.5)
    assert results["m1"].status in ("ok", "error")
    if results["m1"].status == "error":
        assert "exceeded" in results["m1"].error


@pytest.mark.asyncio
async def test_no_engine_means_no_subtasks():
    interp = interpret("auto", "Who wrote Hamlet?", {})
    plan = build_plan(interp, "Who wrote Hamlet?", {}, profile_for("high"))
    assert plan.subtasks == []
    assert "No deterministic engine" in plan.rationale


# ============================================================ verification: grounding

def test_collect_numbers_reads_stringified_results():
    """Engine output is SymPy text: "3*x**2 + 2" holds computed figures."""
    found = collect_numbers({"derivative": "3*x**2 + 2"})
    assert {3.0, 2.0} <= found


def test_guard_accepts_computed_figures():
    check = NumericGuard().check("The derivative is 3*x**2 + 2.",
                                 {"derivative": "3*x**2 + 2"})
    assert check["grounded"] is True


def test_guard_rejects_an_invented_figure():
    check = NumericGuard().check("The derivative is 7*x**5 + 913.",
                                 {"derivative": "3*x**2 + 2"})
    assert check["grounded"] is False
    assert "913" in check["unsupported"]


def test_guard_ignores_trivial_numbers():
    assert NumericGuard().check("There is 1 result and 2 terms.",
                                {"value": "42"})["grounded"] is True


def test_guard_warn_mode_keeps_the_narration():
    check = NumericGuard(mode="warn").check("It is 913.", {"value": "42"})
    assert check["grounded"] is True and check["unsupported"]


def test_guard_off_mode_checks_nothing():
    assert NumericGuard(mode="off").check("anything 999", {})["grounded"] is True


def test_recomputation_disagreement_is_reported():
    """A result quietly changed between computing and reporting must be caught."""
    from multi_agent_brain.agents.reasoning.schemas import (
        Plan, Subtask, SubtaskResult,
    )
    plan = Plan(plan_id="p", goal="g", rationale="r", subtasks=[Subtask(
        id="m1", kind="math", capability="math.derivative", description="d",
        inputs={"operation": "derivative", "expression": "x**3", "symbol": "x"})])
    tampered = SubtaskResult(subtask_id="m1", status="ok", classification="success",
                             output={"input": "x**3", "derivative": "99*x", "order": 1})
    report = verify_results(plan, {"m1": tampered})
    assert report.passed is False
    assert any("disagree" in issue for issue in report.issues)


# ======================================================== the agent: the three modes

@pytest.mark.asyncio
async def test_low_effort_answers_without_any_model_call(tmp_path):
    client = FakeClient(error=RuntimeError("ollama must not be called"))
    result = await agent(client, effort="low", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3 + 2*x"))
    assert result.status == "success"
    assert result.metadata["model_calls"] == 0
    assert client.prompts == [], "low effort must not talk to the model at all"
    assert "3*x**2 + 2" in result.output
    assert result.metadata["confidence"] == "high"


@pytest.mark.asyncio
async def test_medium_spends_only_one_call_when_the_narration_is_good(tmp_path):
    client = FakeClient([narration("The derivative of x**3 + 2*x is 3*x**2 + 2.",
                                   "Differentiating term by term.")])
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3 + 2*x"))
    assert result.status == "success"
    assert result.metadata["model_calls"] == 1
    assert result.metadata["grounded"] is True
    assert "3*x**2 + 2" in result.output


@pytest.mark.asyncio
async def test_high_effort_adds_a_self_critique(tmp_path):
    client = FakeClient([
        narration("The premises do not entail A.", "B does not make A true."),
        json.dumps({"objections": [{"claim": "no entailment",
                                    "problem": "the counterexample is missing",
                                    "recheck": ""}],
                    "verdict": "needs_revision"}),
    ])
    result = await agent(client, effort="high", tmp_path=tmp_path).execute(
        ctx("Do the premises entail A?",
            {"premises": ["Implies(A,B)", "B"], "conclusion": "A"}))
    assert result.status == "success"
    assert result.metadata["model_calls"] == 2
    assert result.metadata["critique"]["verdict"] == "needs_revision"
    assert "Self-review" in result.output


@pytest.mark.asyncio
async def test_a_critique_objection_is_settled_by_the_engine(tmp_path):
    """The critic's own arithmetic is never trusted; it is re-tested."""
    client = FakeClient([
        narration("12 * 8 + 4 is 100.", "Multiplication before addition."),
        json.dumps({"objections": [{"claim": "the total is 100",
                                    "problem": "suspect figure",
                                    "recheck": "12*8+4"}],
                    "verdict": "needs_revision"}),
    ])
    result = await agent(client, effort="high", tmp_path=tmp_path).execute(
        ctx("What is 12 * 8 + 4?"))
    rechecked = result.metadata["critique"]["objections"][0]["rechecked"]
    assert rechecked["numeric"] == 100


@pytest.mark.asyncio
async def test_effort_comes_from_the_plan_inputs(tmp_path):
    client = FakeClient(error=RuntimeError("must not be called"))
    result = await agent(client, effort="high", tmp_path=tmp_path).execute(
        ctx("Compute 7*6", {"effort": "low"}))
    assert result.metadata["effort"] == "low"
    assert result.metadata["model_calls"] == 0


@pytest.mark.asyncio
async def test_effort_can_be_asked_for_in_the_task_wording(tmp_path):
    client = FakeClient(error=RuntimeError("must not be called"))
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Use low effort: compute 7*6"))
    assert result.metadata["effort"] == "low"
    assert "42" in result.output


# ============================================== the agent: honesty under model failure

@pytest.mark.asyncio
async def test_a_hallucinated_narration_is_rejected(tmp_path):
    bad = narration("The derivative is 7*x**5 + 913.")
    client = FakeClient([bad, bad])
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3 + 2*x"))
    assert result.status == "success"
    assert result.metadata["grounded"] is False
    assert "913" not in result.output
    assert "3*x**2 + 2" in result.output, "the computed answer must still be returned"
    assert any("never computed" in w for w in result.metadata["warnings"])


@pytest.mark.asyncio
async def test_a_regrounded_narration_is_accepted(tmp_path):
    client = FakeClient([
        narration("The derivative is 7*x**5 + 913."),
        narration("The derivative of x**3 + 2*x is 3*x**2 + 2."),
    ])
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3 + 2*x"))
    assert result.metadata["grounded"] is True
    assert len(client.prompts) == 2
    assert "913" not in result.output


@pytest.mark.asyncio
async def test_the_model_being_down_is_not_fatal(tmp_path):
    client = FakeClient(error=RuntimeError("connection refused"))
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3 + 2*x"))
    assert result.status == "success"
    assert "3*x**2 + 2" in result.output
    assert any("narration unavailable" in w for w in result.metadata["warnings"])


@pytest.mark.asyncio
async def test_unparseable_narration_falls_back_to_the_computed_answer(tmp_path):
    client = FakeClient(["this is not JSON at all", "still not JSON"])
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3 + 2*x"))
    assert result.status == "success"
    assert "3*x**2 + 2" in result.output


@pytest.mark.asyncio
async def test_fenced_json_is_parsed(tmp_path):
    fenced = "```json\n" + narration("The derivative is 3*x**2 + 2.") + "\n```"
    result = await agent(FakeClient([fenced]), effort="medium",
                         tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3 + 2*x"))
    assert result.metadata["grounded"] is True
    assert "3*x**2 + 2" in result.output


@pytest.mark.asyncio
async def test_an_out_of_scope_question_is_answered_honestly(tmp_path):
    result = await agent(FakeClient(), effort="low", tmp_path=tmp_path).execute(
        ctx("Who wrote Hamlet?"))
    assert result.status == "success"
    assert result.metadata["confidence"] == "low"
    assert "does not have general world knowledge" in result.output
    assert result.metadata["computed"] == {}


@pytest.mark.asyncio
async def test_no_question_is_a_clean_failure(tmp_path):
    result = await agent(FakeClient(), tmp_path=tmp_path).execute(ctx(""))
    assert result.status == "failed"
    assert result.metadata["error_type"] == "INPUT_ERROR"


# =============================================================== the agent: contract

@pytest.mark.asyncio
async def test_output_contract_shape(tmp_path):
    result = await agent(FakeClient(), effort="low", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3"))
    contract = result.metadata["output_contract"]
    for key in ("version", "kind", "producer", "question", "answer", "effort",
                "model_calls", "subtasks", "computed", "verification", "recomputed",
                "grounded", "confidence"):
        assert key in contract, f"missing contract key: {key}"
    assert contract["kind"] == "reasoning"
    assert contract["effort"] == "low"
    json.dumps(contract, default=str)


@pytest.mark.asyncio
async def test_the_trace_is_written(tmp_path):
    result = await agent(FakeClient(), effort="low", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3"))
    assert result.artifacts
    for path in result.artifacts:
        assert os.path.isfile(path)
    trace = json.loads(open(result.artifacts[0], encoding="utf-8").read())
    assert trace["effort"] == "low"
    assert trace["plan"]["subtasks"]


@pytest.mark.asyncio
async def test_model_is_reported_as_none_when_unused(tmp_path):
    result = await agent(FakeClient(), effort="low", tmp_path=tmp_path).execute(
        ctx("Compute 2+2"))
    assert result.metadata["model"] == "none"


# ============================================================== registration, routing

def test_agent_keeps_the_default_agent_type_id():
    """agent_type defaults to "reasoning_agent"; changing the id would break every plan."""
    from multi_agent_brain.models.execution_plan import TaskExecutionDetail
    assert ReasoningAgent.agent_id == \
        TaskExecutionDetail.model_fields["agent_type"].default


def test_the_old_import_path_still_works():
    from multi_agent_brain.agents.reasoning_agent import ReasoningAgent as Shim
    assert Shim is ReasoningAgent


def test_capabilities_do_not_collide_with_the_other_built_agents():
    from multi_agent_brain.agents.analysis import DataAnalysisAgent
    from multi_agent_brain.agents.coding import CodingAgent
    from multi_agent_brain.agents.vision import VisionAgent
    from multi_agent_brain.tools.registry import ToolRegistry

    mine = set(ReasoningAgent.capabilities)
    for other in (VisionAgent(), DataAnalysisAgent(),
                  CodingAgent(tool_registry=ToolRegistry())):
        overlap = mine & set(other.capabilities)
        assert not overlap, f"overlap with {other.agent_id} makes routing ambiguous: {overlap}"


def test_reasoning_tasks_route_to_this_agent():
    from multi_agent_brain.agents.analysis import DataAnalysisAgent
    from multi_agent_brain.agents.registry import AgentRegistry
    from multi_agent_brain.agents.vision import VisionAgent
    from multi_agent_brain.scheduler.agent_selector import AgentSelector

    registry = AgentRegistry()
    for a in (ReasoningAgent(text_client=FakeClient()), VisionAgent(),
              DataAnalysisAgent()):
        registry.register(a)
    selector = AgentSelector(registry)

    class Task:
        task_id = "T1"
        description = ""
        agent_type = "reasoning_agent"
        required_tools: list = []
        required_capabilities = ["logical_reasoning"]

    assert selector.select_agent(Task()).agent_id == "reasoning_agent"


def test_the_agent_needs_no_tools():
    """Nothing is registered for it, so requiring a tool would make it unroutable."""
    assert ReasoningAgent.supported_tools == []


# ======================================================= the shared Ollama request gate

def test_the_request_gate_is_configured():
    from multi_agent_brain.config import settings
    assert hasattr(settings, "OLLAMA_MAX_CONCURRENT_REQUESTS")
    assert settings.OLLAMA_MAX_CONCURRENT_REQUESTS >= 0


@pytest.mark.asyncio
async def test_the_gate_limits_concurrent_requests(monkeypatch):
    """Parallel agents must not all hit one Ollama daemon at once.

    The installed models do not fit in memory together, so simultaneous requests make
    the daemon evict and reload rather than answer.
    """
    from multi_agent_brain.config import settings
    from multi_agent_brain.llm import ollama_client as module

    monkeypatch.setattr(settings, "OLLAMA_MAX_CONCURRENT_REQUESTS", 1, raising=False)
    monkeypatch.setattr(module, "_gate", None, raising=False)
    monkeypatch.setattr(module, "_gate_loop", None, raising=False)
    monkeypatch.setattr(module, "_gate_limit", None, raising=False)

    live = 0
    peak = 0

    async def fake_post(self, payload):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.02)
        live -= 1
        return {"response": "ok"}

    monkeypatch.setattr(module.OllamaClient, "_post", fake_post, raising=True)
    clients = [module.OllamaClient(model="m") for _ in range(5)]
    await asyncio.gather(*(c.generate("hi") for c in clients))
    assert peak == 1, f"gate allowed {peak} concurrent requests, expected 1"


@pytest.mark.asyncio
async def test_the_gate_can_be_disabled(monkeypatch):
    from multi_agent_brain.config import settings
    from multi_agent_brain.llm import ollama_client as module

    monkeypatch.setattr(settings, "OLLAMA_MAX_CONCURRENT_REQUESTS", 0, raising=False)
    monkeypatch.setattr(module, "_gate", None, raising=False)
    monkeypatch.setattr(module, "_gate_loop", None, raising=False)
    monkeypatch.setattr(module, "_gate_limit", None, raising=False)

    live = 0
    peak = 0

    async def fake_post(self, payload):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.02)
        live -= 1
        return {"response": "ok"}

    monkeypatch.setattr(module.OllamaClient, "_post", fake_post, raising=True)
    clients = [module.OllamaClient(model="m") for _ in range(4)]
    await asyncio.gather(*(c.generate("hi") for c in clients))
    assert peak > 1, "with the gate off, requests should overlap"


# ============================================== no hosted-provider code came across

def test_no_hosted_provider_references_remain():
    """The submission routed through OpenRouter and OpenCode; only Ollama is wanted."""
    import pathlib

    package = pathlib.Path(__file__).resolve().parents[1] / "agents" / "reasoning"
    offenders = []
    for path in package.rglob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        for name in ("openrouter", "opencode", "api_key", "openai.com", "anthropic"):
            if name in text:
                offenders.append(f"{path.name}: {name}")
    assert not offenders, f"hosted-provider references survived the port: {offenders}"


# =========================================== verification: contradicted logical claims

def _logic_computed():
    return {"l1": {"premises": ["Implies(A,B)", "B"], "consistent": True,
                   "conclusion": "A", "entails": False,
                   "counterexample": {"A": False, "B": True}}}


def test_claim_guard_accepts_a_faithful_verdict():
    from multi_agent_brain.agents.reasoning.verifier import ClaimGuard
    check = ClaimGuard().check(
        "The premises are consistent but do not entail A.", _logic_computed())
    assert check["grounded"] is True


def test_claim_guard_rejects_a_contradicted_verdict():
    """Regression: a correct answer carried fabricated reasoning.

    llama3.2 wrote "they are inconsistent, and therefore do not entail A" about a
    premise set the solver had just found consistent. The answer was right because it
    came from the engine; the justification was invented. The numeric guard could not
    see it, because the sentence contains no figures at all.
    """
    from multi_agent_brain.agents.reasoning.verifier import ClaimGuard
    check = ClaimGuard().check(
        "Since the premises contain a statement and its negation, they are "
        "inconsistent, and therefore do not entail A.", _logic_computed())
    assert check["grounded"] is False
    assert check["contradictions"][0]["field"] == "consistent"
    assert check["contradictions"][0]["computed"] == "consistent"


def test_claim_guard_rejects_a_reversed_entailment():
    from multi_agent_brain.agents.reasoning.verifier import ClaimGuard
    check = ClaimGuard().check("The premises entail A.", _logic_computed())
    assert check["grounded"] is False
    assert check["contradictions"][0]["field"] == "entails"


def test_claim_guard_is_silent_when_nothing_was_decided():
    """It checks verdicts the engines produced, not prose in general."""
    from multi_agent_brain.agents.reasoning.verifier import ClaimGuard
    check = ClaimGuard().check(
        "The premises are inconsistent and nothing is equivalent.",
        {"m1": {"derivative": "3*x**2"}})
    assert check["grounded"] is True


def test_claim_guard_off_mode():
    from multi_agent_brain.agents.reasoning.verifier import ClaimGuard
    assert ClaimGuard(mode="off").check(
        "they are inconsistent", _logic_computed())["grounded"] is True


@pytest.mark.asyncio
async def test_a_fabricated_justification_is_rejected_by_the_agent(tmp_path):
    bad = narration(
        "No, the premises do not entail A.",
        "The premises contain a statement and its negation, so they are inconsistent.")
    client = FakeClient([bad, bad])
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Do the premises entail A?",
            {"premises": ["Implies(A,B)", "B"], "conclusion": "A"}))
    assert result.status == "success"
    assert result.metadata["grounded"] is False
    assert result.metadata["claim_contradictions"]
    assert "inconsistent" not in result.output
    assert "do not entail" in result.output, "the computed verdict must still be given"


@pytest.mark.asyncio
async def test_a_faithful_logical_narration_is_kept(tmp_path):
    good = narration("No, the premises do not entail A.",
                     "The premises are consistent, and B being true leaves A free.")
    result = await agent(FakeClient([good]), effort="medium",
                         tmp_path=tmp_path).execute(
        ctx("Do the premises entail A?",
            {"premises": ["Implies(A,B)", "B"], "conclusion": "A"}))
    assert result.metadata["grounded"] is True
    assert not result.metadata["claim_contradictions"]


@pytest.mark.asyncio
async def test_an_empty_narration_is_not_reported_as_grounded(tmp_path):
    """An empty reply says nothing, so both guards pass trivially.

    Reporting that as grounded claimed a verified explanation existed when none did.
    """
    client = FakeClient(['{"answer": "", "caveats": []}', '{"answer": "   "}'])
    result = await agent(client, effort="medium", tmp_path=tmp_path).execute(
        ctx("Compute the derivative of x**3"))
    assert result.status == "success"
    assert result.metadata["grounded"] is False
    assert result.metadata["narrative"] is None
    assert "no usable answer" in " ".join(result.metadata["warnings"])
    assert "3*x**2" in result.output, "the computed answer is still returned"
