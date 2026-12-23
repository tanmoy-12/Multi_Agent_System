import ast
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...config import settings
from ...llm.base import LLMProvider
from ...llm.ollama import OllamaLLMProvider
from ...models.execution_plan import TaskResult
from ...tools.registry import ToolRegistry
from ...tools.sandbox import WorkspaceManager
from ..base import BaseAgent, file_context_text, request_brief, uploaded_programs
from ...scheduler.execution_context import ExecutionContext
from ...utils import languages
from .code_generator import CodeGenerator
from .diagnosis import (ENVIRONMENT, POLICY, Diagnosis, diagnose, diagnose_other,
                        verification_note)
from .code_validator import (
    StaticCodeValidator,
    TestFailureKind,
    classify_test_failure,
    extract_public_api,
    module_shadows_stdlib,
    validate_source,
)

#: A task that changes an existing program rather than writing a new one. When
#: the person uploaded that program, it is the file to change.
_MODIFY_RE = re.compile(r"\b(?:fix|debug|repair|correct|improve|refactor|optimi[sz]e|"
                        r"modify|update|extend|add|change|clean up|speed up)\b", re.I)

logger = logging.getLogger(__name__)

# Version of the structured result this agent publishes under
# TaskResult.metadata["output_contract"]. Downstream agents should read the contract
# rather than parsing the human-readable `output` string.
OUTPUT_CONTRACT_VERSION = "1.0"

# Keys the agent understands directly in ExecutionContext.resolved_inputs.
CANONICAL_INPUT_KEYS = ("source_files", "source_code", "source_filename")

# Heuristic: a string is Python source rather than prose/output if it declares something.
_CODE_DECLARATION_RE = re.compile(r"(?:^|\n)\s*(?:def |class |import |from \w+ import )")

_TEST_HINTS = {
    TestFailureKind.HARNESS: ("The test script itself is broken (import/syntax/name error). "
                              "The module under test already ran successfully."),
    TestFailureKind.ASSERTION: ("An assertion failed. Re-check it against the public API and "
                                "the TASK; if the assertion tests something the TASK never "
                                "required, delete it. If the two numbers differ only in "
                                "their last digits, the comparison is the bug: use "
                                "math.isclose instead of == on floats."),
    TestFailureKind.PROGRAM: "Importing the module raised an exception.",
    TestFailureKind.UNKNOWN: "Cause unclear; rewrite the test minimally and defensively.",
}


class CodingAgent(BaseAgent):
    agent_id = "coding_agent"
    agent_name = "Coding Agent"
    capabilities = ["python", "java", "javascript", "c", "cpp", "code_generation",
                    "code_conversion", "debugging", "code_execution",
                    "software_development", "test_generation"]
    supported_tools = ["file_reader", "file_writer", "python_executor", "python_test_runner"]
    #: Only tools it actually calls. An optional tool the agent never calls is
    #: a claim the manifest cannot back: the selector routes work here on the
    #: strength of it, and the tool is handed over and ignored. ``code_runner``
    #: compiles and runs the non-Python programs it writes; ``git`` reads the
    #: history of a repository a task is about. A search or an export reaching
    #: outside the workspace would cross the boundary the sandbox exists to draw.
    optional_tools: List[str] = ["git", "code_runner"]
    max_concurrency = 1

    @staticmethod
    def _default_provider() -> LLMProvider:
        """The configured coder, with a lighter one behind it if one is set.

        See ``FallbackLLMProvider``: the primary gets a timeout that covers a
        cold load, and a stall past it moves the work to the fallback rather
        than retrying on a machine that is out of memory.
        """
        primary = OllamaLLMProvider(
            model=settings.CODING_LLM_MODEL,
            temperature=settings.CODING_LLM_TEMPERATURE,
            timeout=settings.CODING_LLM_TIMEOUT,
        )
        fallback_model = (settings.CODING_FALLBACK_MODEL or "").strip()
        if not fallback_model or fallback_model == settings.CODING_LLM_MODEL:
            return primary
        from ...llm.ollama import FallbackLLMProvider
        fallback = OllamaLLMProvider(
            model=fallback_model,
            temperature=settings.CODING_LLM_TEMPERATURE,
            timeout=max(settings.CODING_LLM_TIMEOUT, 480.0),
        )
        return FallbackLLMProvider(primary, fallback)

    def __init__(self, llm_provider: Optional[LLMProvider] = None,
                 tool_registry: Optional[ToolRegistry] = None,
                 workspace_root=None, max_repairs: Optional[int] = None,
                 max_test_repairs: Optional[int] = None,
                 test_gate: Optional[str] = None,
                 exec_timeout: Optional[float] = None,
                 delivery: Optional[str] = None):
        self.llm = llm_provider or self._default_provider()
        self.tool_registry = tool_registry
        self.generator = CodeGenerator(self.llm)
        self.validator = StaticCodeValidator()
        self.workspace_manager = WorkspaceManager(workspace_root or settings.CODING_WORKSPACE_DIR)
        self.max_repairs = settings.CODING_MAX_REPAIRS if max_repairs is None else max_repairs
        self.max_test_repairs = (settings.CODING_MAX_TEST_REPAIRS
                                 if max_test_repairs is None else max_test_repairs)
        gate = (test_gate or settings.CODING_TEST_GATE or "lenient").strip().lower()
        self.test_gate = gate if gate in ("strict", "lenient", "off") else "lenient"
        self.exec_timeout = exec_timeout or settings.SANDBOX_TIMEOUT

        mode = (delivery or settings.CODING_DELIVERY or "deliver").strip().lower()
        self.delivery = mode if mode in ("deliver", "strict") else "deliver"
        if self.delivery == "deliver":
            # One repair, for a fault in the code. The second repair in a live
            # run never once turned a failure into a success -- it spent 85
            # seconds producing a different way to import a package that is not
            # installed.
            self.max_repairs = (settings.CODING_DELIVER_REPAIRS
                                if max_repairs is None else max_repairs)
            self.generate_tests = settings.CODING_DELIVER_TESTS
        else:
            self.generate_tests = True

    # ---------------- helpers ----------------
    @property
    def model_name(self) -> str:
        return getattr(self.llm, "model", "unknown")

    def _log(self, logs: List[str], task_id: str, msg: str):
        logs.append(msg)
        logger.info(f"[CODING_AGENT:{task_id}] {msg}")

    def _safe_filename(self, name: Optional[str], fallback: Optional[str],
                       prefix: Optional[str] = None) -> str:
        base = Path(str(name or "")).name
        if not base.endswith(".py"):
            base = fallback or "main.py"
        if prefix and not base.startswith(prefix):
            base = prefix + base
        # The workspace is importable, so a stdlib name here would shadow the real module
        # for both the program and its tests.
        if module_shadows_stdlib(base):
            base = f"solution_{base}"
        return base

    # ---------------- input normalisation ----------------
    @staticmethod
    def _looks_like_python(text: str) -> bool:
        if not text or "\n" not in text.strip():
            return bool(_CODE_DECLARATION_RE.search(text or ""))
        if not _CODE_DECLARATION_RE.search(text):
            return False
        try:
            ast.parse(text)
        except SyntaxError:
            return False
        return True

    def _extract_from_upstream(self, value: Any) -> Tuple[Optional[str], Optional[str],
                                                          List[str], Optional[str]]:
        """Pull (code, filename, files, note) out of one upstream task's output.

        Upstream payloads arrive in several shapes depending on which agent produced them,
        so each shape is handled rather than assumed:
          * the structured output_contract this agent publishes,
          * a loose dict with code/file/artifact keys,
          * a plain string that is either source code or prose/stdout.
        """
        if isinstance(value, str):
            if self._looks_like_python(value):
                return value, None, [], None
            return None, None, [], value.strip() or None

        if not isinstance(value, dict):
            return None, None, [], None

        contract = value.get("output_contract")
        if isinstance(contract, dict):
            value = {**value, **contract}

        code = None
        for key in ("source_code", "generated_code", "code"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                code = candidate
                break

        filename = None
        for key in ("program_file", "source_filename", "filename"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                filename = candidate
                break

        files: List[str] = []
        workspace = value.get("workspace")
        for entry in value.get("artifacts") or []:
            if not isinstance(entry, str) or not entry.endswith(".py"):
                continue
            path = Path(entry)
            if not path.is_absolute() and workspace:
                path = Path(str(workspace)) / entry
            files.append(str(path))

        note = value.get("stdout") if isinstance(value.get("stdout"), str) else None
        return code, filename, files, (note.strip() or None) if note else None

    def _normalize_inputs(self, context: ExecutionContext,
                          logs: List[str]) -> Dict[str, Any]:
        """Map whatever the scheduler resolved into this agent's own input contract.

        InputResolver keys dependency outputs by task id, while this agent works in terms
        of source files and source code. Translating here keeps the two contracts from
        silently passing each other by in a multi-task plan.
        """
        raw = context.resolved_inputs or {}
        files: List[str] = [str(f) for f in (raw.get("source_files") or [])]
        code: Optional[str] = None
        filename: Optional[str] = None
        notes: List[str] = []

        if isinstance(raw.get("source_code"), str) and raw["source_code"].strip():
            code = raw["source_code"]
            filename = raw.get("source_filename")

        # Richer per-dependency detail, when the scheduler provides it.
        upstream = raw.get("upstream")
        candidates: List[Tuple[str, Any]] = []
        seen: set = set()
        if isinstance(upstream, dict):
            for key, value in upstream.items():
                candidates.append((key, value))
                seen.add(key)
        for key, value in raw.items():
            # A dependency present in `upstream` is already covered by its richer record;
            # reading the flat `inputs[dep_id]` copy as well would double-count it.
            if key in CANONICAL_INPUT_KEYS or key == "upstream" or key in seen:
                continue
            candidates.append((key, value))

        for key, value in candidates:
            u_code, u_name, u_files, u_note = self._extract_from_upstream(value)
            if u_code and not code:
                code, filename = u_code, (filename or u_name)
                self._log(logs, context.task_id,
                          f"Adopted source code from upstream '{key}' ({len(u_code)} chars)")
            for f in u_files:
                if f not in files:
                    files.append(f)
            if u_note:
                notes.append(f"[{key}] {u_note}")

        if notes:
            self._log(logs, context.task_id,
                      f"Captured upstream context from {len(notes)} dependency output(s)")

        return {"source_files": files, "source_code": code,
                "source_filename": filename, "notes": notes}

    def _seed_workspace(self, workspace: Path, inputs: Dict[str, Any],
                        task_id: str, logs: List[str]) -> List[str]:
        seeded: List[str] = []
        for raw in inputs.get("source_files") or []:
            src = Path(str(raw))
            if src.is_file():
                shutil.copy2(src, workspace / src.name)
                seeded.append(src.name)
                self._log(logs, task_id, f"Seeded workspace with {src.name}")
            else:
                self._log(logs, task_id, f"source_files entry not found: {raw}")
        code_in = inputs.get("source_code")
        if isinstance(code_in, str) and code_in.strip():
            name = self._safe_filename(inputs.get("source_filename"), "target.py")
            if name not in seeded:
                (workspace / name).write_text(code_in, encoding="utf-8")
                seeded.append(name)
                self._log(logs, task_id, f"Seeded workspace with inline source {name}")
        return seeded

    def _detect_target(self, context: ExecutionContext, seeded: List[str]) -> Optional[str]:
        match = re.search(r"[\w\-.\\/ ]+?\.py", context.task_description or "")
        if match:
            candidate = Path(match.group(0).strip()).name
            if candidate in seeded:
                return candidate
        return seeded[0] if seeded else None

    def _format_run_error(self, run: dict) -> Optional[str]:
        if run.get("timed_out"):
            return "execution timed out"
        if run.get("exit_code") == 0:
            return None
        return (f"exit_code={run.get('exit_code')}\nSTDOUT:\n{run.get('stdout', '')}"
                f"\nSTDERR:\n{run.get('stderr', '')}")

    @staticmethod
    def _artifact_path(workspace: Optional[Path], filename: str) -> str:
        """Where a generated file actually is, for everyone outside this agent.

        The agent worked in workspace-relative names and reported them as the
        task's artifacts, which every other agent reports as real paths. The
        dashboard resolves an artifact against the output tree before it will
        serve it, so "main.py" -- a path relative to nothing in particular --
        meant the program a person asked for was the one artifact they could
        not download.
        """
        if not workspace:
            return filename
        return str(Path(workspace) / filename)

    def _build_contract(self, workspace: Path, filename: str, code: str,
                        run: Optional[dict], artifacts: List[str],
                        test_results: Optional[dict], warnings: List[str],
                        language: str = "python") -> Dict[str, Any]:
        run = run or {}
        return {
            "version": OUTPUT_CONTRACT_VERSION,
            # The contract's name, kept for every language so the readers
            # downstream (the writing agent's findings and authoring) keep
            # working; ``language`` says what the program is actually in.
            "kind": "python_program",
            "language": language,
            "producer": self.agent_id,
            "workspace": str(workspace),
            "program_file": filename,
            "entry_module": Path(filename).stem,
            "artifacts": list(artifacts),
            "source_code": code,
            "public_api": (extract_public_api(code) if language == "python"
                           else languages.defined_names(code, language)),
            "stdout": run.get("stdout", ""),
            "stderr": run.get("stderr", ""),
            "exit_code": run.get("exit_code"),
            "tests": test_results,
            "warnings": list(warnings),
        }

    def _fail(self, context: ExecutionContext, start: float, logs: List[str], message: str,
              error_type: str, code: Optional[str], artifacts: List[str],
              workspace: Optional[Path] = None, run: Optional[dict] = None,
              test_results: Optional[dict] = None,
              warnings: Optional[List[str]] = None,
              repair_attempts: int = 0) -> TaskResult:
        logger.error(f"[CODING_AGENT:{context.task_id}] FAILED ({error_type}): {message}")
        return TaskResult(
            task_id=context.task_id,
            status="failed",
            output=None,
            artifacts=artifacts,
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name,
                "error_type": error_type,
                "execution_logs": logs,
                "generated_code": code,
                "workspace": str(workspace) if workspace else None,
                "execution": run,
                "test_results": test_results,
                "repair_attempts": repair_attempts,
                "warnings": list(warnings or []),
                "output_contract": None,
            },
            execution_time=time.time() - start,
            agent_id=self.agent_id,
            error=message,
        )

    def _compose_answer(self, filename: str, code: str, stdout: str,
                        verdict: Diagnosis, repairs: int,
                        fence: str = "python") -> str:
        """The reply: what happened, then the code itself.

        ``output`` used to be the program's stdout. For a module that defines a
        function and prints nothing -- which is most of what gets asked for --
        that is the empty string, and the user is told the task succeeded and
        shown nothing. The code is the deliverable, so the code is the answer.
        """
        parts = [verification_note(verdict, repairs)]
        if stdout.strip():
            body = stdout.strip()
            clipped = body if len(body) <= 2000 else body[:2000] + "\n[...]"
            parts.append(f"Output:\n```\n{clipped}\n```")
        parts.append(f"`{filename}`:\n\n```{fence}\n{code.strip()}\n```")
        return "\n\n".join(parts)

    # ---------------- what the person handed over ----------------
    def _file_material(self, context: ExecutionContext, language: str,
                       logs: List[str]) -> Tuple[str, List[dict]]:
        """The uploaded files, as the coder should see them.

        The program in an upload (pulled out of a PDF or a Word document by the
        file reader, indentation and all) is given in full: it is what a
        "convert it into Java" or "fix my script" task is about. The prose
        around it is given briefly, for reference. Returns the text to add to
        the task and the programs found.
        """
        programs = uploaded_programs(context)
        parts: List[str] = []
        for program in programs[:2]:
            src = languages.get(program["language"]) if program["language"] else None
            source = program["source"]
            if len(source) > 14_000:
                source = source[:14_000] + "\n... (truncated)"
            parts.append(
                f"CODE FROM THE UPLOADED FILE {program['file']} "
                f"({src.display if src else 'source code'}) -- the user's own "
                f"program. Use it exactly as the TASK says (convert it, fix it, "
                f"or build on it); keep its classes, methods, behaviour and "
                f"printed output unless the TASK says otherwise:\n"
                f"```{src.fence if src else ''}\n{source.rstrip()}\n```")
            self._log(logs, context.task_id,
                      f"Using the {src.display if src else 'code'} program from "
                      f"{program['file']} ({len(program['source'])} chars)")
        prose = file_context_text(context, budget=1_500 if programs else 4_000,
                                  include_code=not programs)
        if prose:
            parts.append("WHAT THE UPLOADED FILES SAY (reference):\n" + prose)
        return ("\n\n".join(parts), programs)

    # ---------------- test gate ----------------
    async def _run_test_gate(self, tools: Dict[str, Any], workspace: Path,
                             context: ExecutionContext, description: str, code: str,
                             filename: str, artifacts: List[str],
                             logs: List[str]) -> Tuple[Optional[dict], str]:
        """Generate, repair and run validation tests.

        Returns (test_results, verdict) where verdict is 'passed', 'warned' or 'failed'.
        Generated tests are evidence, not ground truth: a test script that cannot even run
        says nothing about the program, so it is separated from a genuine assertion
        failure before it is allowed to decide the task's verdict.
        """
        module_stem = Path(filename).stem
        tests = await self.generator.generate_tests(description, code, filename)
        if tests is None:
            self._log(logs, context.task_id, "Test generation failed; no validation evidence")
            return ({"generated": False, "passed": None,
                     "reason": "test generation failed"}, "warned")

        test_filename = self._safe_filename(tests.filename, f"test_{module_stem}.py",
                                            prefix="test_")
        test_code = tests.code
        test_results: Optional[dict] = None
        failure_kind = TestFailureKind.UNKNOWN

        for attempt in range(self.max_test_repairs + 1):
            static = self.validator.validate_tests(test_code, module_stem)
            if not static.ok:
                failure_kind = TestFailureKind.HARNESS
                error_log = "; ".join(static.issues)
                self._log(logs, context.task_id,
                          f"Test static validation failed (pass {attempt + 1}): {error_log}")
                test_results = {"generated": True, "file": test_filename, "passed": False,
                                "failure_kind": failure_kind, "static_issues": static.issues}
            else:
                for warning in static.warnings:
                    self._log(logs, context.task_id, f"Test warning: {warning}")
                written = await tools["file_writer"].execute(
                    {"workspace": str(workspace), "path": test_filename, "content": test_code})
                if "error" in written:
                    self._log(logs, context.task_id,
                              f"file_writer error for tests: {written['error']}")
                    return ({"generated": True, "passed": None,
                             "reason": f"could not write test file: {written['error']}"},
                            "warned")
                if test_filename not in artifacts:
                    artifacts.append(self._artifact_path(workspace, test_filename))

                tr = await tools["python_test_runner"].execute(
                    {"workspace": str(workspace), "test_script": test_filename,
                     "timeout": self.exec_timeout})
                if "error" in tr:
                    self._log(logs, context.task_id, f"test runner error: {tr['error']}")
                    return ({"generated": True, "passed": None, "reason": tr["error"]}, "warned")

                if tr.get("timed_out"):
                    failure_kind = TestFailureKind.HARNESS
                    error_log = "test script timed out"
                else:
                    failure_kind = classify_test_failure(tr.get("stderr", ""), module_stem)
                    error_log = (f"STDERR:\n{tr.get('stderr', '')}\n"
                                 f"STDOUT:\n{tr.get('stdout', '')}")

                test_results = {"generated": True, "file": test_filename,
                                "passed": bool(tr.get("passed")),
                                "exit_code": tr.get("exit_code"),
                                "timed_out": tr.get("timed_out"),
                                "stdout": tr.get("stdout"), "stderr": tr.get("stderr"),
                                "failure_kind": None if tr.get("passed") else failure_kind,
                                "repair_attempts": attempt}

                if tr.get("passed"):
                    self._log(logs, context.task_id,
                              f"Tests PASSED ({test_filename}) after {attempt} test repair(s)")
                    return test_results, "passed"

                self._log(logs, context.task_id,
                          f"Tests FAILED ({test_filename}) pass {attempt + 1}, "
                          f"kind={failure_kind}: {str(tr.get('stderr', ''))[:600]}")

            if attempt >= self.max_test_repairs:
                break

            fixed = await self.generator.repair_tests(
                description, code, filename, test_code, error_log,
                failure_hint=_TEST_HINTS.get(failure_kind, ""))
            if fixed is None:
                self._log(logs, context.task_id, "Test-repair generation failed")
                break
            test_code = fixed.code
            self._log(logs, context.task_id,
                      f"Test repair {attempt + 1}/{self.max_test_repairs} produced "
                      f"{len(test_code)} chars")

        if test_results is None:
            return ({"generated": True, "passed": None, "reason": "no test run completed"},
                    "warned")

        # The program itself already executed cleanly at this point, so only evidence that
        # points at the program is allowed to fail the task outside strict mode.
        if self.test_gate == "off":
            verdict = "warned"
        elif self.test_gate == "strict":
            verdict = "failed"
        elif failure_kind in (TestFailureKind.ASSERTION, TestFailureKind.PROGRAM):
            verdict = "failed"
        else:
            verdict = "warned"

        test_results["gate"] = self.test_gate
        test_results["verdict"] = verdict
        return test_results, verdict

    # ---------------- main workflow ----------------
    async def _repository_context(self, context: ExecutionContext,
                                  logs: List[str]) -> str:
        """What git says about the codebase this task is about, as prose.

        Returns an empty string when the task is not about a repository, when
        git is not granted, or when the directory is not one -- all ordinary,
        none of them worth a warning. A failure to read history must never
        stop the agent from writing the code, which is what it was asked for.
        """
        try:
            from ..integrations import repository_state
            records, notes = await repository_state(
                context, context.task_description or "",
                getattr(context, "user_goal", "") or "")
        except Exception as exc:  # noqa: BLE001
            self._log(logs, context.task_id,
                      f"git context unavailable: {type(exc).__name__}: {exc}")
            return ""

        for note in notes:
            self._log(logs, context.task_id, f"git: {note}")
        if not records:
            return ""

        lines: List[str] = []
        for record in records:
            data = record.get("data") or {}
            if record.get("action") == "git_status":
                lines.append(f"On branch {data.get('branch', '?')}; "
                             + ("the working tree is clean."
                                if data.get("clean") else
                                f"{len(data.get('modified') or [])} modified, "
                                f"{len(data.get('staged') or [])} staged, "
                                f"{len(data.get('untracked') or [])} untracked."))
                for entry in (data.get("modified") or [])[:10]:
                    lines.append(f"  modified: {entry.get('path')}")
            elif record.get("action") == "git_log":
                lines.append("Recent commits:")
                for commit in (data.get("commits") or [])[:10]:
                    lines.append(f"  {commit.get('sha')} {commit.get('author')}: "
                                 f"{commit.get('subject')}")
            elif record.get("action") == "git_diff" and data.get("text"):
                lines.append("Uncommitted changes, by file:")
                lines.append("  " + "\n  ".join(
                    str(data["text"]).strip().splitlines()[:15]))

        self._log(logs, context.task_id,
                  f"Read git context: {len(records)} record(s)")
        return "\n".join(lines)

    # ---------------- languages other than Python ----------------
    @staticmethod
    def _filename_for(language, proposed: Optional[str], code: str) -> str:
        """A safe file name with the right extension.

        Java decides its own: a public class must live in a file of that name,
        so the name is read from the code rather than trusted from the model.
        """
        if language.key == "java":
            public = re.search(r"\bpublic\s+(?:final\s+|abstract\s+)*"
                               r"(?:class|record|enum|interface)\s+(\w+)", code)
            from ...tools.code_runner import java_main_class
            name = (public.group(1) if public else java_main_class(code)) or "Main"
            return f"{name}.java"
        stem = Path(str(proposed or "")).stem
        stem = re.sub(r"[^\w-]", "_", stem) or "main"
        return f"{stem}{language.extension}"

    def _code_runner(self, tools: Dict[str, Any]):
        runner = tools.get("code_runner")
        if runner is None and self.tool_registry is not None:
            runner = self.tool_registry.get("code_runner")
        if runner is None:
            from ...tools.code_runner import CodeRunnerTool
            runner = CodeRunnerTool()
        return runner

    async def _execute_other(self, context: ExecutionContext, start: float,
                             logs: List[str], artifacts: List[str],
                             warnings: List[str], tools: Dict[str, Any],
                             workspace: Path, description: str,
                             language_key: str) -> TaskResult:
        """Write, compile and run a program in a language other than Python.

        The same contract as the Python path in deliver mode: the code is the
        deliverable; it is compiled and run once, repaired once if the fault is
        in the code, and handed over with an honest note either way. There are
        no generated tests -- the Python test harness does not apply.
        """
        language = languages.get(language_key)
        gen = await self.generator.generate_in(language, description)
        if gen is None:
            return self._fail(context, start, logs, "Code generation failed after retries",
                              "AGENT_ERROR", None, artifacts, workspace)
        code = gen.code
        filename = self._filename_for(language, gen.filename, code)
        self._log(logs, context.task_id,
                  f"Generated {filename} ({len(code)} chars, {language.display})")

        runner = self._code_runner(tools)
        run: Optional[dict] = None
        verdict: Optional[Diagnosis] = None
        repairs = 0
        success = False
        blocked: List[str] = []
        for attempt in range(self.max_repairs + 1):
            filename = self._filename_for(language, filename, code)
            # Written first, whatever happens next: it is the deliverable.
            written = await tools["file_writer"].execute(
                {"workspace": str(workspace), "path": filename, "content": code})
            if "error" in written:
                return self._fail(context, start, logs,
                                  f"file_writer error: {written['error']}",
                                  "TOOL_ERROR", code, artifacts, workspace,
                                  warnings=warnings, repair_attempts=repairs)
            written_path = self._artifact_path(workspace, filename)
            if written_path not in artifacts:
                artifacts.append(written_path)

            check = validate_source(code, language.key)
            if check.is_broken:
                last_error = "; ".join(check.issues)
                phase = "compile"
                verdict = Diagnosis("code", last_error)
                self._log(logs, context.task_id,
                          f"Static check failed (pass {attempt + 1}): {last_error}")
            elif check.unsafe:
                blocked = list(check.unsafe)
                self._log(logs, context.task_id,
                          "Not executed here: " + "; ".join(blocked)
                          + ". The code is written and handed over.")
                break
            else:
                run = await runner.execute({"workspace": str(workspace),
                                            "file": filename,
                                            "language": language.key,
                                            "timeout": self.exec_timeout})
                verdict = diagnose_other(run, language.display)
                self._log(logs, context.task_id,
                          f"{'Compiled and ran' if run.get('phase') == 'run' else 'Compile'} "
                          f"{filename}: exit={run.get('exit_code')} "
                          f"verdict={verdict.kind} ({verdict.summary[:160]})")
                if verdict.ok:
                    success = True
                    break
                if not verdict.repairable:
                    break
                last_error = (f"{run.get('stderr') or ''}\n{run.get('stdout') or ''}"
                              ).strip() or verdict.summary
                phase = run.get("phase") or "run"
            if attempt < self.max_repairs:
                repairs += 1
                self._log(logs, context.task_id,
                          f"Requesting repair {repairs}/{self.max_repairs}")
                repaired = await self.generator.repair_in(language, code, last_error,
                                                          phase)
                if repaired is None:
                    self._log(logs, context.task_id,
                              "Repair generation failed; delivering the code as it is")
                    break
                code = repaired.code

        if blocked:
            verdict = Diagnosis(POLICY, "this sandbox does not run code that uses "
                                + ", ".join(b.split(": ", 1)[-1] for b in blocked),
                                remedy="Nothing is wrong with the program; the "
                                       "sandbox deliberately has no network, no "
                                       "keyboard and no other programs.")
        verdict = verdict or Diagnosis("code", "the program was never run")
        if not success:
            note = verification_note(verdict, repairs)
            if note not in warnings:
                warnings.append(note)
            if verdict.kind == ENVIRONMENT:
                self._log(logs, context.task_id, f"Not run: {verdict.summary}")

        # What the program printed -- not what the compiler printed.
        stdout = (run or {}).get("stdout", "") if (run or {}).get("phase") == "run" else ""
        contract = self._build_contract(workspace, filename, code, run, artifacts,
                                        None, warnings, language=language.key)
        contract["verification"] = {
            **verdict.as_dict(), "ran_clean": success, "repairs": repairs,
            "note": verification_note(verdict, repairs), "tests_generated": False,
        }
        contract["delivery"] = self.delivery
        answer = self._compose_answer(filename, code, stdout, verdict, repairs,
                                      fence=language.fence)
        self._log(logs, context.task_id, f"Task succeeded in {time.time() - start:.2f}s")
        return TaskResult(
            task_id=context.task_id,
            status="success",
            output=answer,
            artifacts=artifacts,
            metadata={
                "agent_id": self.agent_id, "model": self.model_name,
                "workspace": str(workspace), "language": language.key,
                "sandbox_backend": (run or {}).get("backend"),
                "program_file": filename, "generated_code": code,
                "stdout": stdout, "verification": contract["verification"],
                "execution_logs": logs,
                "test_results": {"generated": False,
                                 "reason": f"no test harness for {language.display}"},
                "repair_attempts": repairs, "execution": run,
                "warnings": warnings, "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start,
            agent_id=self.agent_id,
        )

    async def execute(self, context: ExecutionContext) -> TaskResult:
        start = time.time()
        logs: List[str] = []
        artifacts: List[str] = []
        warnings: List[str] = []

        tools: Dict[str, Any] = {t.tool_id: t for t in context.available_tools}
        missing = [tid for tid in self.supported_tools if tid not in tools]
        if missing and self.tool_registry is not None:
            self._log(logs, context.task_id,
                      f"Tools not granted by plan; resolving from ToolRegistry allow-list: {missing}")
            for tid in missing:
                tool = self.tool_registry.get(tid)
                if tool is not None:
                    tools[tid] = tool
            missing = [tid for tid in self.supported_tools if tid not in tools]
        if missing:
            return self._fail(context, start, logs,
                              f"Required tools not available: {missing}",
                              "SYSTEM_ERROR", None, artifacts)

        workspace = self.workspace_manager.create_session(context.task_id)
        self._log(logs, context.task_id, f"Workspace created: {workspace}")

        inputs = self._normalize_inputs(context, logs)

        # Which language the task wants -- read from the task, then the request
        # as the brain understood it, then the person's own words -- and what
        # they handed over. A Python program they uploaded and asked to have
        # fixed is the file to fix, exactly as if it had come from a task.
        brief = request_brief(context)
        language = languages.target_language(
            context.task_description or "", str(brief.get("request") or ""),
            getattr(context, "user_goal", "") or "")
        file_notes, programs = self._file_material(context, language, logs)
        if (language == "python" and not inputs.get("source_code")
                and not inputs.get("source_files")
                and _MODIFY_RE.search(context.task_description or "")):
            mine = [p for p in programs if p["language"] == "python"]
            if mine:
                inputs["source_code"] = mine[0]["source"]
                name = Path(mine[0]["file"]).name
                inputs["source_filename"] = name if name.endswith(".py") else None
                self._log(logs, context.task_id,
                          f"The task changes the uploaded program from "
                          f"{mine[0]['file']}; using it as the file to change")
                file_notes = file_context_text(context, budget=1_500,
                                               include_code=False)
                file_notes = ("WHAT THE UPLOADED FILES SAY (reference):\n"
                              + file_notes) if file_notes else ""
        if language != "python":
            self._log(logs, context.task_id,
                      f"Target language: {languages.get(language).display}")

        seeded = self._seed_workspace(workspace, inputs, context.task_id, logs)
        target = self._detect_target(context, seeded)

        description = context.task_description
        if file_notes:
            description = f"{description}\n\n{file_notes}"
        if inputs["notes"]:
            description = (f"{description}\n\nUPSTREAM CONTEXT (results of prerequisite "
                           f"tasks):\n" + "\n".join(inputs["notes"]))

        # "Fix what this commit broke", "match the style of the recent changes":
        # tasks about a codebase that has a history. Reading that history is
        # three cheap local git reads and it is what a person would do first.
        # Only when the task actually refers to the repository -- an ordinary
        # "write me a script" asks nothing of git and makes no call.
        repo_notes = await self._repository_context(context, logs)
        if repo_notes:
            description = (f"{description}\n\nREPOSITORY CONTEXT (read from git, "
                           f"for reference only -- do not try to commit "
                           f"anything):\n{repo_notes}")

        if language != "python":
            return await self._execute_other(context, start, logs, artifacts,
                                             warnings, tools, workspace,
                                             description, language)

        existing_code = None
        baseline_error = None
        if target:
            read = await tools["file_reader"].execute({"workspace": str(workspace), "path": target})
            if "error" in read:
                self._log(logs, context.task_id, f"file_reader error: {read['error']}")
            else:
                existing_code = read["content"]
                self._log(logs, context.task_id,
                          f"Read existing file {target} ({len(existing_code)} chars)")
                run0 = await tools["python_executor"].execute(
                    {"workspace": str(workspace), "script": target, "timeout": self.exec_timeout})
                if "error" in run0:
                    self._log(logs, context.task_id, f"python_executor error: {run0['error']}")
                else:
                    baseline_error = self._format_run_error(run0)
                    self._log(logs, context.task_id,
                              f"Baseline run of {target}: exit={run0.get('exit_code')} "
                              f"timed_out={run0.get('timed_out')}")

        gen = await self.generator.generate(description, existing_code=existing_code,
                                            error_log=baseline_error)
        if gen is None:
            return self._fail(context, start, logs, "Code generation failed after retries",
                              "AGENT_ERROR", None, artifacts, workspace)
        filename = self._safe_filename(gen.filename, target or "main.py")
        code = gen.code
        self._log(logs, context.task_id, f"Generated {filename} ({len(code)} chars)")

        run: Optional[dict] = None
        repairs = 0
        last_error = ""
        success = False
        blocked_by_policy: List[str] = []
        for attempt in range(self.max_repairs + 1):
            validation = self.validator.validate(code, filename=filename)
            for warning in validation.warnings:
                if warning not in warnings:
                    warnings.append(warning)
                    self._log(logs, context.task_id, f"Warning: {warning}")
            if validation.is_broken:
                # Genuinely defective -- empty, or it does not parse. That is
                # worth a repair, because a different generation fixes it.
                last_error = "; ".join(validation.issues)
                self._log(logs, context.task_id,
                          f"Static validation failed (pass {attempt + 1}): {last_error}")
            else:
                # The code is written before anything is decided about running
                # it. It is the deliverable; a program the sandbox declines to
                # execute still has to exist on disk for the person to open.
                written = await tools["file_writer"].execute(
                    {"workspace": str(workspace), "path": filename, "content": code})
                if "error" in written:
                    return self._fail(context, start, logs,
                                      f"file_writer error: {written['error']}",
                                      "TOOL_ERROR", code, artifacts, workspace, warnings=warnings,
                                      repair_attempts=repairs)
                written_path = self._artifact_path(workspace, filename)
                if written_path not in artifacts:
                    artifacts.append(written_path)

                if validation.unsafe:
                    # A sandbox-policy refusal, not a fault. Repairing it asks
                    # the model to stop using the library the task named, and
                    # it answers with the same import -- two more model calls
                    # and the same outcome. This used to be where a run sat
                    # until its timeout; now it stops and says why.
                    blocked_by_policy = list(validation.unsafe)
                    self._log(logs, context.task_id,
                              "Not executed here: "
                              + "; ".join(blocked_by_policy)
                              + ". The code is written and handed over.")
                    break

                run = await tools["python_executor"].execute(
                    {"workspace": str(workspace), "script": filename, "timeout": self.exec_timeout})
                if "error" in run:
                    return self._fail(context, start, logs,
                                      f"python_executor error: {run['error']}",
                                      run.get("error_type", "TOOL_ERROR"), code, artifacts,
                                      workspace, warnings=warnings,
                                      repair_attempts=repairs)
                self._log(logs, context.task_id,
                          f"Executed {filename} via {run.get('backend')}: exit={run.get('exit_code')} "
                          f"timed_out={run.get('timed_out')} duration={run.get('duration', 0):.2f}s")
                verdict = diagnose(run)
                if verdict.ok:
                    success = True
                    break
                last_error = (run.get("stderr") or run.get("stdout")
                              or "non-zero exit").strip()
                self._log(logs, context.task_id,
                          f"Program did not run clean ({verdict.kind}): "
                          f"{verdict.summary}")
                if not verdict.repairable:
                    # No edit to this file installs a package, creates a missing
                    # input, or gives the sandbox a network. Repairing it is a
                    # slower way of failing, and in deliver mode the code is the
                    # deliverable regardless.
                    self._log(logs, context.task_id,
                              "Not repairable by editing the code; "
                              "reporting it instead of retrying")
                    break
            if attempt < self.max_repairs:
                repairs += 1
                self._log(logs, context.task_id, f"Requesting repair {repairs}/{self.max_repairs}")
                repaired = await self.generator.repair(code, last_error, attempt=repairs,
                                                       max_attempts=self.max_repairs)
                if repaired is None:
                    return self._fail(context, start, logs, "LLM repair generation failed",
                                      "AGENT_ERROR", code, artifacts, workspace, run=run,
                                      warnings=warnings, repair_attempts=repairs)
                code = repaired.code
                self._log(logs, context.task_id, f"Repair {repairs} produced {len(code)} chars")

        if blocked_by_policy:
            verdict = Diagnosis(
                POLICY,
                "this sandbox does not run " + ", ".join(
                    item.split(": ", 1)[-1] for item in blocked_by_policy),
                remedy="Nothing is wrong with the program; the sandbox is "
                       "deliberately without a network, a shell and a console.")
        elif run:
            verdict = diagnose(run)
        else:
            verdict = Diagnosis("code", "the program was never run")

        # A policy refusal is never a task failure, in either delivery mode:
        # the program asked for was produced, and the only thing missing is a
        # smoke run this sandbox was never going to perform.
        if not success and blocked_by_policy:
            pass
        elif not success and self.delivery == "strict":
            return self._fail(context, start, logs,
                              f"Program still failing after {self.max_repairs} repair attempts: "
                              f"{last_error[:500]}",
                              "AGENT_ERROR", code, artifacts, workspace, run=run, warnings=warnings,
                              repair_attempts=repairs)

        if not success:
            # Deliver mode: the code is what was asked for, and it is handed
            # over with an honest note about what the smoke run did. Throwing
            # away working source because the sandbox lacks a library leaves the
            # user with nothing at all -- which is what used to happen.
            note = verification_note(verdict, repairs)
            if note not in warnings:
                warnings.append(note)
            self._log(logs, context.task_id,
                      f"Delivering the code with a verification note: {note}")

        if not self.generate_tests:
            test_results, test_verdict = (
                {"generated": False,
                 "reason": "tests are not generated in deliver mode"}, "skipped")
        else:
            test_results, test_verdict = await self._run_test_gate(
                tools, workspace, context, description, code, filename, artifacts, logs)

        if test_verdict == "failed":
            return self._fail(context, start, logs,
                              "Generated tests failed validation gate "
                              f"(kind={test_results.get('failure_kind')}, gate={self.test_gate})",
                              "INVALID_OUTPUT", code, artifacts, workspace,
                              run=run, test_results=test_results, warnings=warnings,
                              repair_attempts=repairs)
        if test_verdict == "warned":
            note = (f"validation tests inconclusive: "
                    f"{test_results.get('reason') or test_results.get('failure_kind')}")
            if note not in warnings:
                warnings.append(note)
            self._log(logs, context.task_id,
                      f"Test gate non-blocking ({self.test_gate}): {note}")

        stdout = (run or {}).get("stdout", "")
        contract = self._build_contract(workspace, filename, code, run, artifacts,
                                        test_results, warnings)
        contract["verification"] = {
            **verdict.as_dict(),
            "ran_clean": success,
            "repairs": repairs,
            "note": verification_note(verdict, repairs),
            "tests_generated": bool(self.generate_tests),
        }
        contract["delivery"] = self.delivery

        # What the user reads. The program's stdout alone is empty whenever the
        # program did not run, and a blank answer to "write me a function" is
        # no answer -- so the code goes in the output, under a one-line note
        # saying what the smoke run found.
        answer = self._compose_answer(filename, code, stdout, verdict, repairs)
        metadata = {
            "agent_id": self.agent_id,
            "model": self.model_name,
            "workspace": str(workspace),
            "sandbox_backend": (run or {}).get("backend"),
            "program_file": filename,
            "generated_code": code,
            "stdout": stdout,
            "verification": contract["verification"],
            "execution_logs": logs,
            "test_results": test_results,
            "repair_attempts": repairs,
            "execution": run,
            "warnings": warnings,
            "output_contract": contract,
            "error_type": None,
        }
        self._log(logs, context.task_id, f"Task succeeded in {time.time() - start:.2f}s")
        return TaskResult(
            task_id=context.task_id,
            status="success",
            output=answer,
            artifacts=artifacts,
            metadata=metadata,
            execution_time=time.time() - start,
            agent_id=self.agent_id,
        )
