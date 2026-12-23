from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from ..config import settings
from .base import BaseTool
from .sandbox import get_sandbox_backend, resolve_within_workspace, SandboxUnavailableError


class PythonTestRunnerTool(BaseTool):
    tool_id = "python_test_runner"
    name = "Python Test Runner"
    description = "Runs an assert-based test script inside the sandbox and reports pass or failure."
    side_effects = ("runs_code",)

    parameters = {
        "type": "object",
        "properties": {
            "workspace": {"type": "string", "description": "Sandbox workspace directory."},
            "test_script": {"type": "string", "description": "Test script path relative to the workspace."},
            "timeout": {"type": "number", "description": "Seconds before the run is killed."},
        },
        "required": ["workspace", "test_script"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        workspace = arguments.get("workspace")
        script = arguments.get("test_script")
        if not workspace or not script:
            return {"error": "arguments 'workspace' and 'test_script' are required", "error_type": "INPUT_ERROR"}
        try:
            target = resolve_within_workspace(workspace, script)
        except ValueError as e:
            return {"error": str(e), "error_type": "INPUT_ERROR"}
        if not target.is_file():
            return {"error": f"test script not found: {script}", "error_type": "INPUT_ERROR"}
        timeout = float(arguments.get("timeout", settings.SANDBOX_TIMEOUT))
        try:
            backend = await get_sandbox_backend()
        except SandboxUnavailableError as e:
            return {"error": str(e), "error_type": "SYSTEM_ERROR"}
        result = await backend.run([target.name], Path(workspace), timeout)
        data = asdict(result)
        data["passed"] = (result.exit_code == 0 and not result.timed_out)
        return data