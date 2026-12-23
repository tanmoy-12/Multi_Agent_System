import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest

from multi_agent_brain.config import settings
from multi_agent_brain.llm.base import LLMProvider
from multi_agent_brain.models.execution_plan import TaskResult
from multi_agent_brain.scheduler.execution_context import ExecutionContext
from multi_agent_brain.agents.coding import CodingAgent
from multi_agent_brain.tools.file_reader import FileReaderTool
from multi_agent_brain.tools.file_writer import FileWriterTool
from multi_agent_brain.tools.python_executor import PythonExecutorTool
from multi_agent_brain.tools.python_test_runner import PythonTestRunnerTool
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

FACTORIAL_TESTS = (
    "import main\n"
    "assert main.factorial(5) == 120\n"
    "assert main.factorial(0) == 1\n"
    "print('ALL TESTS PASSED')\n"
)

BUGGY_CODE = (
    "def factorial(n):\n"
    "    return n * factorial(n - 1)\n"
    "\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    print(factorial(5))\n"
)

BUGGY_TESTS = (
    "import factorial_bug\n"
    "assert factorial_bug.factorial(5) == 120\n"
    "print('ALL TESTS PASSED')\n"
)

CALC_CODE = (
    "def add(a, b):\n    return a + b\n"
    "def subtract(a, b):\n    return a - b\n"
    "def multiply(a, b):\n    return a * b\n"
    "def divide(a, b):\n"
    "    if b == 0:\n        raise ValueError('division by zero')\n"
    "    return a / b\n"
    "\n"
    "\n"
    "if __name__ == '__main__':\n"
    "    print(add(2, 3), subtract(5, 2), multiply(4, 6), divide(10, 4))\n"
)

CALC_TESTS = (
    "import calculator\n"
    "assert calculator.add(2, 3) == 5\n"
    "assert calculator.subtract(5, 2) == 3\n"
    "assert calculator.multiply(4, 6) == 24\n"
    "assert calculator.divide(10, 4) == 2.5\n"
    "try:\n"
    "    calculator.divide(1, 0)\n"
    "    assert False\n"
    "except ValueError:\n"
    "    pass\n"
    "print('ALL TESTS PASSED')\n"
)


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


def make_tools():
    return [FileReaderTool(), FileWriterTool(), PythonExecutorTool(), PythonTestRunnerTool()]


def make_context(task_id, description, resolved_inputs=None):
    return ExecutionContext(
        task_id=task_id,
        user_goal="demo",
        task_description=description,
        resolved_inputs=resolved_inputs or {},
        available_tools=make_tools(),
    )



# These two suites exercise the **strict** mode: the gate that makes the program
# run clean and pass generated tests, or fails the task. The default is now
# `deliver` -- write the code, smoke-run it once, hand it over -- which is a
# different contract and has its own suite in test_coding_delivery.py.
def make_agent(llm, tmp_path):
    return CodingAgent(llm_provider=llm, workspace_root=tmp_path / "ws",
                       max_repairs=2, delivery="strict")


@pytest.mark.asyncio
async def test_generate_and_execute_factorial(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("main.py", FACTORIAL_CODE),
                        "TESTS": j("test_main.py", FACTORIAL_TESTS)})
    agent = make_agent(llm, tmp_path)
    result = await agent.execute(make_context("T1", "Calculate the factorial of 5 and print it"))
    assert isinstance(result, TaskResult)
    assert result.status == "success"
    assert "120" in result.output
    # Artifacts are real paths, so the dashboard can resolve and serve them.
    assert [a for a in result.artifacts if a.endswith("main.py")]
    assert result.metadata["test_results"]["passed"] is True
    assert result.metadata["error_type"] is None
    assert result.agent_id == "coding_agent"


@pytest.mark.asyncio
async def test_debug_existing_buggy_file(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("factorial_bug.py", FACTORIAL_CODE),
                        "TESTS": j("test_factorial_bug.py", BUGGY_TESTS)})
    agent = make_agent(llm, tmp_path)
    ctx = make_context("T2", "Fix the bug in factorial_bug.py and run it",
                       {"source_code": BUGGY_CODE, "source_filename": "factorial_bug.py"})
    result = await agent.execute(ctx)
    assert result.status == "success"
    assert "120" in result.output
    assert any("Baseline run" in line for line in result.metadata["execution_logs"])
    assert result.metadata["test_results"]["passed"] is True


@pytest.mark.asyncio
async def test_calculator_with_generated_tests(tmp_path):
    llm = FakeCoderLLM({"GENERATE": j("calculator.py", CALC_CODE),
                        "TESTS": j("test_calculator.py", CALC_TESTS)})
    agent = make_agent(llm, tmp_path)
    ctx = make_context("T3", "Create a calculator with add, subtract, multiply, divide; generate test cases and execute them")
    result = await agent.execute(ctx)
    assert result.status == "success"
    assert "2.5" in result.output
    assert result.metadata["test_results"]["passed"] is True


@pytest.mark.asyncio
async def test_generation_failure_structured_error(tmp_path):
    llm = FakeCoderLLM({"GENERATE": "this is not json", "TESTS": "also not json"})
    agent = make_agent(llm, tmp_path)
    result = await agent.execute(make_context("T4", "print hello"))
    assert result.status == "failed"
    assert result.metadata["error_type"] == "AGENT_ERROR"
    assert result.error


@pytest.mark.asyncio
async def test_runtime_failure_after_repairs(tmp_path):
    bad = "raise RuntimeError('boom')\n"
    llm = FakeCoderLLM({"GENERATE": j("main.py", bad),
                        "REPAIR": j("main.py", bad),
                        "TESTS": j("test_main.py", "print('ALL TESTS PASSED')\n")})
    agent = make_agent(llm, tmp_path)
    result = await agent.execute(make_context("T5", "do something"))
    assert result.status == "failed"
    assert result.metadata["error_type"] == "AGENT_ERROR"
    assert result.metadata["repair_attempts"] == 2


@pytest.mark.asyncio
async def test_path_containment(tmp_path):
    tool = FileReaderTool()
    out = await tool.execute({"workspace": str(tmp_path), "path": "../../secret.txt"})
    assert "error" in out
    assert out["error_type"] == "INPUT_ERROR"


@pytest.mark.asyncio
async def test_docker_only_unavailable_returns_system_error(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SANDBOX_BACKEND", "docker")
    monkeypatch.setattr(sandbox_mod, "_docker_probe", False)
    tool = PythonExecutorTool()
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "main.py").write_text("print(1)\n")
    out = await tool.execute({"workspace": str(ws), "script": "main.py"})
    assert out["error_type"] == "SYSTEM_ERROR"