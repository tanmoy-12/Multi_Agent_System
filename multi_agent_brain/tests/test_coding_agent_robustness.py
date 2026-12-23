"""Regression tests for the coding agent's failure modes.

Each test here pins a bug that previously made a *correct* program report as a failed
task, or that would misroute work once more agents are registered.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest

from multi_agent_brain.config import settings
from multi_agent_brain.llm.base import LLMProvider
from multi_agent_brain.scheduler.execution_context import ExecutionContext
from multi_agent_brain.scheduler.input_resolver import InputResolver
from multi_agent_brain.scheduler.output_manager import OutputManager
from multi_agent_brain.models.execution_plan import TaskExecutionDetail, TaskResult
from multi_agent_brain.agents.coding import CodingAgent
from multi_agent_brain.agents.coding.code_validator import (
    StaticCodeValidator, TestFailureKind, classify_test_failure, extract_public_api,
    module_shadows_stdlib,
)
from multi_agent_brain.agents.coding.code_generator import GeneratedCode
from multi_agent_brain.tools.file_reader import FileReaderTool
from multi_agent_brain.tools.file_writer import FileWriterTool
from multi_agent_brain.tools.python_executor import PythonExecutorTool
from multi_agent_brain.tools.python_test_runner import PythonTestRunnerTool
from multi_agent_brain.tools.sandbox import RestrictedHostBackend
import multi_agent_brain.tools.sandbox as sandbox_mod

FACTORIAL_CODE = (
    "def factorial(n):\n"
    "    if n < 0:\n"
    "        raise ValueError('negative input')\n"
    "    result = 1\n"
    "    for i in range(2, n + 1):\n"
    "        result *= i\n"
    "    return result\n"
    "\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    print(factorial(5))\n"
)

GOOD_TESTS = ("import main\n"
              "assert main.factorial(5) == 120\n"
              "print('ALL TESTS PASSED')\n")

# Broken harness: the test script cannot run at all. Says nothing about the program.
HARNESS_BROKEN_TESTS = ("import definitely_not_a_real_module_xyz\n"
                        "assert True\n"
                        "print('ALL TESTS PASSED')\n")

# Real assertion failure: the test ran and disagreed with the program's behaviour.
ASSERTION_FAIL_TESTS = ("import main\n"
                        "assert main.factorial(5) == 999\n"
                        "print('ALL TESTS PASSED')\n")


class FakeCoderLLM(LLMProvider):
    def __init__(self, scripts: dict):
        self.scripts = scripts
        self.calls = 0

    async def generate(self, prompt: str) -> str:
        self.calls += 1
        for mode, payload in self.scripts.items():
            if f"[MODE: {mode}]" in prompt:
                return payload
        return '{"filename": "main.py", "code": "print(1)", "explanation": ""}'


def j(filename, code):
    return json.dumps({"filename": filename, "code": code, "explanation": "fake"})


@pytest.fixture(autouse=True)
def sandbox_env(monkeypatch):
    monkeypatch.setattr(settings, "SANDBOX_BACKEND", "restricted_host")
    monkeypatch.setattr(sandbox_mod, "_docker_probe", None)
    yield
    monkeypatch.setattr(sandbox_mod, "_docker_probe", None)


def make_context(task_id, description, resolved_inputs=None):
    return ExecutionContext(
        task_id=task_id,
        user_goal="demo",
        task_description=description,
        resolved_inputs=resolved_inputs or {},
        available_tools=[FileReaderTool(), FileWriterTool(),
                         PythonExecutorTool(), PythonTestRunnerTool()],
    )



# These two suites exercise the **strict** mode: the gate that makes the program
# run clean and pass generated tests, or fails the task. The default is now
# `deliver` -- write the code, smoke-run it once, hand it over -- which is a
# different contract and has its own suite in test_coding_delivery.py.
def make_agent(llm, tmp_path, **kwargs):
    kwargs.setdefault("delivery", "strict")
    return CodingAgent(llm_provider=llm, workspace_root=tmp_path / "ws", **kwargs)


# --------------------------------------------------------------------------------
# The original bug: `python -I` strips the script's directory from sys.path, so every
# generated test's `import <module>` raised ModuleNotFoundError and the gate could
# never pass on the host backend.
# --------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sandbox_allows_importing_sibling_module(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "mymod.py").write_text("VALUE = 42\n", encoding="utf-8")
    (ws / "runner.py").write_text("import mymod\nprint(mymod.VALUE)\n", encoding="utf-8")

    result = await RestrictedHostBackend().run(["runner.py"], ws, timeout=30)
    assert result.exit_code == 0, f"sibling import failed: {result.stderr}"
    assert "42" in result.stdout


@pytest.mark.asyncio
async def test_sandbox_ignores_ambient_pythonpath(monkeypatch, tmp_path):
    """Isolation that matters is kept: PYTHONPATH from the parent must not leak in."""
    leak = tmp_path / "leak"
    leak.mkdir()
    (leak / "leaked_module.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(leak))

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "probe.py").write_text("import leaked_module\n", encoding="utf-8")

    result = await RestrictedHostBackend().run(["probe.py"], ws, timeout=30)
    assert result.exit_code != 0
    assert "ModuleNotFoundError" in result.stderr


@pytest.mark.asyncio
async def test_sandbox_env_is_valid_and_leaves_no_junk(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "probe.py").write_text(
        "import os, tempfile\n"
        "p = tempfile.mkstemp()[1]\n"
        "print('TMP_OK', os.path.exists(p))\n",
        encoding="utf-8")

    result = await RestrictedHostBackend().run(["probe.py"], ws, timeout=30)
    assert result.exit_code == 0, result.stderr
    assert "TMP_OK True" in result.stdout
    # An over-scrubbed Windows env made path expansion emit literal '%SystemDrive%'
    # components, which appeared as junk directories inside the workspace.
    junk = [p.name for p in ws.iterdir() if "%" in p.name]
    assert junk == [], f"unexpanded env placeholders became directories: {junk}"


@pytest.mark.asyncio
async def test_sandbox_handles_non_ascii_stdout(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "uni.py").write_text("print('h\\u00e9llo \\u2713')\n", encoding="utf-8")
    result = await RestrictedHostBackend().run(["uni.py"], ws, timeout=30)
    assert result.exit_code == 0, result.stderr
    assert "héllo ✓" in result.stdout


# --------------------------------------------------------------------------------
# Test-gate severity: LLM-written tests are evidence, not ground truth.
# --------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_broken_test_harness_does_not_fail_a_working_program(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", HARNESS_BROKEN_TESTS)})
    agent = make_agent(llm, tmp_path, test_gate="lenient", max_test_repairs=1)
    result = await agent.execute(make_context("T1", "factorial of 5"))

    assert result.status == "success", result.error
    assert "120" in result.output
    assert result.metadata["test_results"]["failure_kind"] == TestFailureKind.HARNESS
    assert any("inconclusive" in w for w in result.metadata["warnings"])


@pytest.mark.asyncio
async def test_strict_gate_still_fails_on_broken_harness(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", HARNESS_BROKEN_TESTS)})
    agent = make_agent(llm, tmp_path, test_gate="strict", max_test_repairs=1)
    result = await agent.execute(make_context("T2", "factorial of 5"))

    assert result.status == "failed"
    assert result.metadata["error_type"] == "INVALID_OUTPUT"


@pytest.mark.asyncio
async def test_real_assertion_failure_fails_even_when_lenient(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", ASSERTION_FAIL_TESTS)})
    agent = make_agent(llm, tmp_path, test_gate="lenient", max_test_repairs=1)
    result = await agent.execute(make_context("T3", "factorial of 5"))

    assert result.status == "failed"
    assert result.metadata["error_type"] == "INVALID_OUTPUT"
    assert result.metadata["test_results"]["failure_kind"] == TestFailureKind.ASSERTION


@pytest.mark.asyncio
async def test_gate_off_never_fails_the_task(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", ASSERTION_FAIL_TESTS)})
    agent = make_agent(llm, tmp_path, test_gate="off", max_test_repairs=0)
    result = await agent.execute(make_context("T4", "factorial of 5"))
    assert result.status == "success"


@pytest.mark.asyncio
async def test_failed_test_generation_is_a_warning_not_a_failure(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": "not json at all"})
    agent = make_agent(llm, tmp_path, test_gate="lenient")
    result = await agent.execute(make_context("T5", "factorial of 5"))
    assert result.status == "success"
    assert result.metadata["test_results"]["generated"] is False


# --------------------------------------------------------------------------------
# Validator behaviour.
# --------------------------------------------------------------------------------

def test_validator_rejects_reimport_stdout_capture():
    """The exact anti-pattern seen in the field: re-import to capture printed output."""
    bad = ("import main\n"
           "import io, sys\n"
           "buf = io.StringIO()\n"
           "sys.stdout = buf\n"
           "import main\n"
           "sys.stdout = sys.__stdout__\n"
           "assert '120' in buf.getvalue()\n")
    res = StaticCodeValidator().validate_tests(bad, "main")
    assert res.ok is False
    assert any("imported 2 times" in i for i in res.issues)
    assert any("sys.stdout" in i for i in res.issues)


def test_validator_warns_on_missing_main_guard():
    res = StaticCodeValidator().validate("print('side effect')\n", filename="main.py")
    assert res.ok is True
    assert any("__main__" in w for w in res.warnings)


def test_validator_flags_stdlib_shadowing():
    assert module_shadows_stdlib("json.py") is True
    assert module_shadows_stdlib("random.py") is True
    assert module_shadows_stdlib("factorial.py") is False
    res = StaticCodeValidator().validate(FACTORIAL_CODE, filename="json.py")
    assert any("shadows a stdlib module" in w for w in res.warnings)


def test_classify_test_failure():
    assert classify_test_failure(
        "Traceback...\nAssertionError", "main") == TestFailureKind.ASSERTION
    assert classify_test_failure(
        "ModuleNotFoundError: No module named 'main'", "main") == TestFailureKind.HARNESS
    assert classify_test_failure("", "main") == TestFailureKind.UNKNOWN


def test_extract_public_api():
    api = extract_public_api(FACTORIAL_CODE)
    assert any("factorial" in sig for sig in api)
    assert extract_public_api("def _hidden(): pass\n") == []


def test_generated_code_accepts_line_list_and_fences():
    as_list = GeneratedCode.model_validate(
        {"filename": "x.py", "code": ["def f():", "    return 1"]})
    assert "def f():" in as_list.code
    fenced = GeneratedCode.model_validate(
        {"filename": "sub/dir/x.txt", "code": "```python\nprint(1)\n```"})
    assert fenced.code.strip() == "print(1)"
    assert fenced.filename == "x.py"  # directories stripped, extension forced


@pytest.mark.asyncio
async def test_stdlib_shadowing_filename_is_renamed(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("random.py", FACTORIAL_CODE),
                        "TESTS": j("test_solution_random.py",
                                   "import solution_random\n"
                                   "assert solution_random.factorial(5) == 120\n"
                                   "print('ALL TESTS PASSED')\n")})
    agent = make_agent(llm, tmp_path, test_gate="lenient")
    result = await agent.execute(make_context("T6", "factorial of 5"))
    assert result.status == "success", result.error
    assert result.metadata["program_file"] == "solution_random.py"


# --------------------------------------------------------------------------------
# Input/output contract between scheduler and agents.
# --------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_success_publishes_output_contract(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", GOOD_TESTS)})
    agent = make_agent(llm, tmp_path)
    result = await agent.execute(make_context("T7", "factorial of 5"))

    assert result.status == "success"
    contract = result.metadata["output_contract"]
    assert contract["kind"] == "python_program"
    assert contract["program_file"] == "main.py"
    assert contract["entry_module"] == "main"
    assert "def factorial" in contract["source_code"]
    assert any("factorial" in sig for sig in contract["public_api"])
    assert "120" in contract["stdout"]


def test_input_resolver_exposes_upstream_contract(tmp_path):
    out_mgr = OutputManager("plan_test", base_dir=str(tmp_path))
    out_mgr.store_result(TaskResult(
        task_id="T1", status="success", output="120\n", artifacts=["main.py"],
        agent_id="coding_agent",
        metadata={"workspace": str(tmp_path / "ws"),
                  "output_contract": {"program_file": "main.py",
                                      "source_code": FACTORIAL_CODE}},
    ))
    task = TaskExecutionDetail(task_id="T2", description="extend it", dependencies=["T1"])
    resolved = InputResolver(out_mgr).resolve(task)

    assert resolved["T1"] == "120\n"          # existing contract preserved
    assert resolved["upstream"]["T1"]["output_contract"]["program_file"] == "main.py"


@pytest.mark.asyncio
async def test_agent_consumes_upstream_contract_as_source(tmp_path):
    """A coding task downstream of another coding task must inherit its code."""
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", GOOD_TESTS)})
    agent = make_agent(llm, tmp_path)
    ctx = make_context("T8", "Extend the factorial program", {
        "T1": "120\n",
        "upstream": {"T1": {"task_id": "T1", "status": "success",
                            "agent_id": "coding_agent", "output": "120\n",
                            "artifacts": ["main.py"], "workspace": None,
                            "output_contract": {"program_file": "main.py",
                                                "source_code": FACTORIAL_CODE,
                                                "stdout": "120\n"}}},
    })
    result = await agent.execute(ctx)

    assert result.status == "success", result.error
    logs = result.metadata["execution_logs"]
    assert any("Adopted source code from upstream 'T1'" in line for line in logs)
    # The flat inputs["T1"] copy must not be counted a second time.
    assert sum("Adopted source code" in line for line in logs) == 1


@pytest.mark.asyncio
async def test_prose_upstream_output_becomes_context_not_code(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", GOOD_TESTS)})
    agent = make_agent(llm, tmp_path)
    ctx = make_context("T9", "Use the research findings", {"T1": "The answer is 120"})
    result = await agent.execute(ctx)

    assert result.status == "success", result.error
    assert any("Captured upstream context" in line
               for line in result.metadata["execution_logs"])


def test_llm_provider_exposes_model_name():
    """coding_agent records self.llm.model; a provider without it must not crash it."""
    class Bare(LLMProvider):
        async def generate(self, prompt: str) -> str:
            return ""

    assert Bare().model == "unknown"
    assert CodingAgent(llm_provider=Bare()).model_name == "unknown"


# ===================================================== generated tests: float equality

def test_exact_float_equality_in_a_generated_test_is_rejected():
    """Regression: a correct program was failed by its own generated test.

    For compound interest the module returned 1647.00949769028 and the generated test
    asserted == 1647.009497690821 -- the model's literal was wrong in its last four
    digits. The gate reported the program invalid; it was the comparison that was bad.
    """
    from multi_agent_brain.agents.coding.code_validator import StaticCodeValidator
    code = ("import compound_interest\n"
            "assert compound_interest.compound_interest(1000, 0.05, 10, 12)"
            " == 1647.009497690821\n"
            'print("ALL TESTS PASSED")\n')
    result = StaticCodeValidator().validate_tests(code, "compound_interest")
    assert not result.ok
    assert any("float" in issue for issue in result.issues)
    assert any("isclose" in issue for issue in result.issues)


def test_isclose_comparison_is_accepted():
    from multi_agent_brain.agents.coding.code_validator import StaticCodeValidator
    code = ("import math\n"
            "import compound_interest\n"
            "assert math.isclose(compound_interest.compound_interest(1000, 0.05, 10, 12),"
            " 1647.0094977, rel_tol=1e-6)\n"
            'print("ALL TESTS PASSED")\n')
    assert StaticCodeValidator().validate_tests(code, "compound_interest").ok


def test_integer_equality_is_still_allowed():
    """Only non-integral float literals are the problem; == on ints is correct."""
    from multi_agent_brain.agents.coding.code_validator import StaticCodeValidator
    code = ("import factorial\n"
            "assert factorial.factorial(5) == 120\n"
            'print("ALL TESTS PASSED")\n')
    assert StaticCodeValidator().validate_tests(code, "factorial").ok


def test_whole_number_float_equality_is_allowed():
    """2.0 is exactly representable, so == against it is safe."""
    from multi_agent_brain.agents.coding.code_validator import StaticCodeValidator
    code = ("import half\n"
            "assert half.half(4) == 2.0\n"
            'print("ALL TESTS PASSED")\n')
    assert StaticCodeValidator().validate_tests(code, "half").ok


def test_short_float_literals_are_allowed():
    """A deliberate expected value such as 2.5 is exact; rejecting it fails good tests.

    This is the boundary the first version of the rule got wrong: it flagged every
    non-integral float and broke the existing calculator test, whose
    `divide(10, 4) == 2.5` is both exactly representable and correct.
    """
    from multi_agent_brain.agents.coding.code_validator import StaticCodeValidator
    for literal in ("2.5", "0.1", "3.14159", "0.25"):
        code = ("import calculator\n"
                f"assert calculator.divide(10, 4) == {literal}\n"
                'print("ALL TESTS PASSED")\n')
        result = StaticCodeValidator().validate_tests(code, "calculator")
        assert result.ok, f"{literal} should be accepted: {result.issues}"


def test_the_digit_threshold_is_where_hand_written_literals_stop_being_safe():
    from multi_agent_brain.agents.coding.code_validator import (
        MAX_SAFE_FLOAT_DIGITS, _significant_digits,
    )
    assert _significant_digits(2.5) == 2
    assert _significant_digits(3.14159) == MAX_SAFE_FLOAT_DIGITS
    assert _significant_digits(1647.009497690821) == 16
    assert _significant_digits(0.30000000000000004) == 17


def test_float_inequality_is_also_caught():
    from multi_agent_brain.agents.coding.code_validator import StaticCodeValidator
    code = ("import m\n"
            "assert m.f(1) != 0.30000000000000004\n"
            'print("ALL TESTS PASSED")\n')
    assert not StaticCodeValidator().validate_tests(code, "m").ok


def test_float_rule_reaches_both_test_prompts():
    from multi_agent_brain.agents.coding.prompts import (
        REPAIR_TESTS_PROMPT, TEST_PROMPT,
    )
    for prompt in (TEST_PROMPT, REPAIR_TESTS_PROMPT):
        assert "isclose" in prompt
