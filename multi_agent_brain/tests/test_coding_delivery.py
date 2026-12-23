"""Deliver mode: write the code, hand it over, say what the smoke run found.

The behaviour this replaces, from a live run:

    import markdown
    ModuleNotFoundError: No module named 'markdown'
      -> repair 1 (87s): still imports markdown
      -> repair 2 (85s): switches to pdfkit, also not installed
      -> FAILED after 253s, and the scheduler retried the whole thing

Four hundred and seventy seconds, and the user got neither the code nor an
explanation. No edit to that file could have installed a package. The code was
very possibly correct.

Deliver mode is what a coding assistant does: produce the code, run it once to
see what happens, hand it over with a note, and let the person come back if it
is wrong.
"""
from __future__ import annotations

import json

import pytest

from multi_agent_brain.agents.coding import CodingAgent
from multi_agent_brain.agents.coding.diagnosis import (
    CLEAN, CODE, ENVIRONMENT, TIMEOUT, diagnose, verification_note,
)
from multi_agent_brain.config import settings
from multi_agent_brain.llm.base import LLMProvider
from multi_agent_brain.scheduler.execution_context import ExecutionContext
from multi_agent_brain.tools import sandbox as sandbox_mod
from multi_agent_brain.tools.file_reader import FileReaderTool
from multi_agent_brain.tools.file_writer import FileWriterTool
from multi_agent_brain.tools.python_executor import PythonExecutorTool
from multi_agent_brain.tools.python_test_runner import PythonTestRunnerTool


# --------------------------------------------------------------------- doubles

class FakeCoderLLM(LLMProvider):
    def __init__(self, scripts: dict):
        self.scripts = scripts
        self.calls = 0
        self.modes = []

    async def generate(self, prompt: str) -> str:
        self.calls += 1
        for mode, payload in self.scripts.items():
            if f"[MODE: {mode}]" in prompt:
                self.modes.append(mode)
                return payload
        self.modes.append("?")
        return '{"filename": "main.py", "code": "print(1)", "explanation": ""}'


def j(filename, code):
    return json.dumps({"filename": filename, "code": code, "explanation": "f"})


@pytest.fixture(autouse=True)
def sandbox_env(monkeypatch):
    monkeypatch.setattr(settings, "SANDBOX_BACKEND", "restricted_host")
    monkeypatch.setattr(sandbox_mod, "_docker_probe", None)
    yield
    monkeypatch.setattr(sandbox_mod, "_docker_probe", None)


def ctx(task_id, description):
    return ExecutionContext(
        task_id=task_id, user_goal="demo", task_description=description,
        resolved_inputs={},
        available_tools=[FileReaderTool(), FileWriterTool(),
                         PythonExecutorTool(), PythonTestRunnerTool()])


def agent(llm, tmp_path, **kwargs):
    kwargs.setdefault("delivery", "deliver")
    return CodingAgent(llm_provider=llm, workspace_root=tmp_path / "ws", **kwargs)


NEEDS_PACKAGE = "import pdfkit\nprint(pdfkit.__version__)\n"
PLAIN_FUNCTION = "def times5(n):\n    return n * 5\n"
WORKING = "print(42)\n"
BROKEN = "def f(:\n    pass\n"
FIXED = "def f():\n    pass\n\nprint('ok')\n"


# ------------------------------------------------------------- the classifier

class TestDiagnosis:
    @pytest.mark.parametrize("stderr, kind", [
        ("ModuleNotFoundError: No module named 'markdown'", ENVIRONMENT),
        ("ModuleNotFoundError: No module named 'pdfkit'", ENVIRONMENT),
        ("ImportError: cannot import name 'x' from 'yaml'", ENVIRONMENT),
        ("FileNotFoundError: [Errno 2] No such file or directory: 'in.csv'",
         ENVIRONMENT),
        ("urllib.error.URLError: <urlopen error getaddrinfo failed>",
         ENVIRONMENT),
        ("SyntaxError: invalid syntax", CODE),
        ("NameError: name 'foo' is not defined", CODE),
        ("AssertionError: expected 10 got 5", CODE),
        ("TypeError: 'module' object is not callable", CODE),
    ])
    def test_it_separates_a_bug_from_a_missing_library(self, stderr, kind):
        assert diagnose({"exit_code": 1, "stderr": stderr}).kind == kind

    def test_only_a_code_fault_is_worth_a_repair(self):
        missing = diagnose({"exit_code": 1,
                            "stderr": "ModuleNotFoundError: No module named 'x'"})
        bug = diagnose({"exit_code": 1, "stderr": "NameError: name 'y'"})
        assert not missing.repairable
        assert bug.repairable

    def test_a_missing_package_comes_with_the_install_line(self):
        found = diagnose({"exit_code": 1,
                          "stderr": "ModuleNotFoundError: No module named 'pdfkit'"})
        assert found.missing == "pdfkit"
        assert "pip install pdfkit" in found.remedy

    def test_a_misspelled_stdlib_module_is_a_bug_not_an_environment(self):
        found = diagnose({"exit_code": 1,
                          "stderr": "ModuleNotFoundError: No module named 'json'"})
        assert found.kind == CODE

    def test_a_clean_exit_is_clean(self):
        assert diagnose({"exit_code": 0, "stdout": "50"}).kind == CLEAN

    def test_a_timeout_is_neither_a_bug_nor_an_environment(self):
        assert diagnose({"timed_out": True}).kind == TIMEOUT

    def test_the_note_invites_the_user_back_rather_than_apologising(self):
        note = verification_note(
            diagnose({"exit_code": 1, "stderr": "AssertionError: no"}), 1)
        assert "tell me what it should do differently" in note


# ------------------------------------------------------- the agent's behaviour

class TestDeliverMode:
    @pytest.mark.asyncio
    async def test_a_missing_package_is_never_repaired(self, tmp_path):
        """The 470-second failure, in one test."""
        llm = FakeCoderLLM({"GENERATE": j("conv.py", NEEDS_PACKAGE)})
        built = agent(llm, tmp_path)
        result = await built.execute(ctx("T1", "convert markdown to pdf"))

        assert result.status == "success"
        assert "REPAIR" not in llm.modes, "a repair cannot install a package"
        verification = result.metadata["output_contract"]["verification"]
        assert verification["kind"] == ENVIRONMENT
        assert verification["repairs"] == 0
        assert verification["missing"] == "pdfkit"

    @pytest.mark.asyncio
    async def test_the_code_is_delivered_even_though_it_would_not_run(self,
                                                                      tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("conv.py", NEEDS_PACKAGE)})
        result = await agent(llm, tmp_path).execute(ctx("T1", "convert it"))

        assert "import pdfkit" in result.output
        assert "pip install pdfkit" in result.output
        assert result.metadata["output_contract"]["source_code"] == NEEDS_PACKAGE
        assert [a for a in result.artifacts if a.endswith("conv.py")]

    @pytest.mark.asyncio
    async def test_a_real_bug_still_gets_one_repair(self, tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("m.py", BROKEN),
                            "REPAIR": j("m.py", FIXED)})
        result = await agent(llm, tmp_path).execute(ctx("T1", "write f"))

        assert result.status == "success"
        assert result.metadata["output_contract"]["verification"]["repairs"] == 1
        assert result.metadata["output_contract"]["verification"]["kind"] == CLEAN

    @pytest.mark.asyncio
    async def test_it_never_asks_for_a_second_repair(self, tmp_path):
        """The second repair in the live run produced a different wrong answer."""
        llm = FakeCoderLLM({"GENERATE": j("m.py", BROKEN),
                            "REPAIR": j("m.py", BROKEN)})
        result = await agent(llm, tmp_path).execute(ctx("T1", "write f"))

        assert result.status == "success"
        assert llm.modes.count("REPAIR") == 1
        assert result.metadata["output_contract"]["verification"]["repairs"] == 1

    @pytest.mark.asyncio
    async def test_no_tests_are_generated(self, tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("m.py", WORKING),
                            "TESTS": j("test_m.py", "assert False\n")})
        result = await agent(llm, tmp_path).execute(ctx("T1", "print 42"))

        assert "TESTS" not in llm.modes
        assert result.status == "success"
        assert result.metadata["output_contract"]["tests"]["generated"] is False

    @pytest.mark.asyncio
    async def test_the_code_is_the_answer_not_the_stdout(self, tmp_path):
        """A module that prints nothing used to come back as an empty answer."""
        llm = FakeCoderLLM({"GENERATE": j("t5.py", PLAIN_FUNCTION)})
        result = await agent(llm, tmp_path).execute(ctx("T1", "times five"))

        assert result.status == "success"
        assert "def times5" in result.output
        assert "```python" in result.output

    @pytest.mark.asyncio
    async def test_stdout_is_still_shown_when_there_is_some(self, tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("m.py", WORKING)})
        result = await agent(llm, tmp_path).execute(ctx("T1", "print 42"))

        assert "42" in result.output
        assert result.metadata["stdout"].strip() == "42"

    @pytest.mark.asyncio
    async def test_a_clean_run_says_so_in_one_line(self, tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("m.py", WORKING)})
        result = await agent(llm, tmp_path).execute(ctx("T1", "print 42"))
        assert result.output.startswith("Ran it: clean exit.")

    @pytest.mark.asyncio
    async def test_the_contract_still_carries_everything_downstream_needs(
            self, tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("t5.py", PLAIN_FUNCTION)})
        result = await agent(llm, tmp_path).execute(ctx("T1", "times five"))

        contract = result.metadata["output_contract"]
        assert contract["kind"] == "python_program"
        assert contract["program_file"] == "t5.py"
        assert contract["entry_module"] == "t5"
        assert "times5" in str(contract["public_api"])
        assert contract["delivery"] == "deliver"


class TestStrictModeIsUnchanged:
    @pytest.mark.asyncio
    async def test_strict_still_fails_on_a_program_that_will_not_run(self,
                                                                     tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("m.py", BROKEN),
                            "REPAIR": j("m.py", BROKEN)})
        built = agent(llm, tmp_path, delivery="strict", max_repairs=1)
        result = await built.execute(ctx("T1", "write f"))
        assert result.status == "failed"

    @pytest.mark.asyncio
    async def test_strict_still_generates_tests(self, tmp_path):
        llm = FakeCoderLLM({"GENERATE": j("m.py", WORKING),
                            "TESTS": j("test_m.py", "import m\n")})
        built = agent(llm, tmp_path, delivery="strict")
        await built.execute(ctx("T1", "print 42"))
        assert "TESTS" in llm.modes

    def test_the_default_is_deliver(self):
        assert CodingAgent().delivery == "deliver"
