"""Compiles and runs programs written in languages other than Python.

The coding agent used to be Python-only, so "convert this program into Java"
produced a Python file. It now writes other languages, and this tool is how it
checks what it wrote: Java is compiled with ``javac`` and run on the JVM,
JavaScript runs on Node, C and C++ are built with gcc/g++. A language with no
toolchain on this machine is reported as such -- the code is still delivered,
with a note that it was not run.

Same isolation as the restricted Python backend (``tools/sandbox.py``): the
task's own workspace as the working directory, no shell, an argument list,
a scrubbed environment and a hard timeout. The generated source is checked
against a small per-language deny list before it gets here (network, process
spawning, file deletion); see ``agents/coding/code_validator.py``.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import settings
from .base import BaseTool
from .sandbox import RestrictedHostBackend, _run_command, resolve_within_workspace

#: What each runner needs on this machine.
_TOOLCHAINS = {
    "java": ("javac", "java"),
    "node": ("node",),
    "c": ("gcc",),
    "cpp": ("g++",),
}


def toolchain(runner: str) -> Optional[List[str]]:
    """Absolute paths of the programs ``runner`` needs, or None if any is missing."""
    names = _TOOLCHAINS.get(runner)
    if not names:
        return None
    found = [shutil.which(name) for name in names]
    return found if all(found) else None


def available_runners() -> List[str]:
    return [runner for runner in _TOOLCHAINS if toolchain(runner)]


def java_main_class(source: str) -> Optional[str]:
    """The class whose body declares ``public static void main``."""
    main = re.search(r"\bpublic\s+static\s+void\s+main\s*\(", source or "")
    if not main:
        return None
    classes = [(m.start(), m.group(1)) for m in
               re.finditer(r"\b(?:class|record|enum|interface)\s+(\w+)", source)]
    before = [name for start, name in classes if start < main.start()]
    if not before:
        return None
    # Walk back from main to the class that is still open at that point.
    depth = 0
    for start, name in reversed([(s, n) for s, n in classes if s < main.start()]):
        segment = source[start:main.start()]
        depth = segment.count("{") - segment.count("}")
        if depth >= 1:
            return name
    return before[-1]


def _env(workspace: Path, tool_dirs: List[str]) -> Dict[str, str]:
    env = RestrictedHostBackend.build_env(workspace)
    # The toolchain's own directory first: gcc finds cc1 and its DLLs there,
    # and the Java launcher shim finds the JDK.
    env["PATH"] = os.pathsep.join(list(dict.fromkeys(tool_dirs)) + [env.get("PATH", "")])
    return env


class CodeRunnerTool(BaseTool):
    tool_id = "code_runner"
    name = "Code Runner"
    description = ("Compiles and runs a Java, JavaScript, C or C++ program inside "
                   "the sandbox workspace and returns stdout, stderr and exit code.")
    side_effects = ("runs_code",)

    parameters = {
        "type": "object",
        "properties": {
            "workspace": {"type": "string", "description": "Sandbox workspace directory."},
            "file": {"type": "string", "description": "Source file relative to the workspace."},
            "language": {"type": "string",
                         "description": "java, javascript, c or cpp."},
            "timeout": {"type": "number", "description": "Seconds per phase."},
        },
        "required": ["workspace", "file", "language"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        from ..utils.languages import get as get_language

        workspace = arguments.get("workspace")
        file_name = arguments.get("file")
        if not workspace or not file_name:
            return {"error": "arguments 'workspace' and 'file' are required",
                    "error_type": "INPUT_ERROR"}
        try:
            target = resolve_within_workspace(workspace, file_name)
        except ValueError as exc:
            return {"error": str(exc), "error_type": "INPUT_ERROR"}
        if not target.is_file():
            return {"error": f"source file not found: {file_name}",
                    "error_type": "INPUT_ERROR"}

        language = get_language(str(arguments.get("language") or ""))
        runner = language.runner
        if runner in ("", "python"):
            return {"error": f"{language.display} is not run by this tool",
                    "error_type": "INPUT_ERROR", "unsupported": True}
        tools = toolchain(runner)
        if not tools:
            missing = ", ".join(_TOOLCHAINS.get(runner, (runner,)))
            return {"error": f"no {language.display} toolchain on this machine "
                             f"({missing} not found)",
                    "error_type": "ENVIRONMENT", "unsupported": True,
                    "missing": missing}

        ws = Path(workspace)
        timeout = float(arguments.get("timeout") or settings.SANDBOX_TIMEOUT)
        env = _env(ws, [str(Path(t).parent) for t in tools])
        source = target.read_text(encoding="utf-8", errors="replace")

        if runner == "java":
            javac, java = tools
            compiled = await _run_command(
                [javac, "-encoding", "UTF-8", "-d", ".", target.name],
                ws, timeout, "code_runner:javac", env=env)
            if compiled.exit_code != 0 or compiled.timed_out:
                return {**asdict(compiled), "phase": "compile"}
            main_class = java_main_class(source) or target.stem
            package = re.search(r"^\s*package\s+([\w.]+)\s*;", source, re.M)
            if package:
                main_class = f"{package.group(1)}.{main_class}"
            ran = await _run_command(
                [java, "-Xmx256m", "-Dfile.encoding=UTF-8", "-cp", ".", main_class],
                ws, timeout, "code_runner:java", env=env)
            return {**asdict(ran), "phase": "run", "main_class": main_class}

        if runner == "node":
            ran = await _run_command([tools[0], target.name], ws, timeout,
                                     "code_runner:node", env=env)
            return {**asdict(ran), "phase": "run"}

        # C and C++: build an executable in the workspace, then run it.
        exe = ws / ("program.exe" if os.name == "nt" else "program")
        build = [tools[0], target.name, "-o", exe.name]
        if runner == "c":
            build.append("-lm")
        compiled = await _run_command(build, ws, timeout,
                                      f"code_runner:{Path(tools[0]).name}", env=env)
        if compiled.exit_code != 0 or compiled.timed_out:
            return {**asdict(compiled), "phase": "compile"}
        ran = await _run_command([str(exe)], ws, timeout, "code_runner:native",
                                 env=env)
        return {**asdict(ran), "phase": "run"}
