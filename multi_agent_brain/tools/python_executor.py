from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from ..config import settings
from .base import BaseTool
from .sandbox import get_sandbox_backend, resolve_within_workspace, SandboxUnavailableError


class PythonExecutorTool(BaseTool):
    tool_id = "python_executor"
    name = "Python Executor"
    description = "Executes a Python script inside the sandbox and returns stdout, stderr and exit code."
    side_effects = ("runs_code",)

    parameters = {
        "type": "object",
        "properties": {
            "workspace": {"type": "string", "description": "Sandbox workspace directory."},
            "script": {"type": "string", "description": "Script path relative to the workspace."},
            "args": {"type": "array", "description": "Command-line arguments."},
            "timeout": {"type": "number", "description": "Seconds before the run is killed."},
        },
        "required": ["workspace", "script"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        workspace = arguments.get("workspace")
        script = arguments.get("script")
        if not workspace or not script:
            return {"error": "arguments 'workspace' and 'script' are required", "error_type": "INPUT_ERROR"}
        try:
            target = resolve_within_workspace(workspace, script)
        except ValueError as e:
            return {"error": str(e), "error_type": "INPUT_ERROR"}
        if not target.is_file():
            return {"error": f"script not found: {script}", "error_type": "INPUT_ERROR"}
        timeout = float(arguments.get("timeout", settings.SANDBOX_TIMEOUT))
        try:
            backend = await get_sandbox_backend()
        except SandboxUnavailableError as e:
            return {"error": str(e), "error_type": "SYSTEM_ERROR"}
        extra = [str(a) for a in arguments.get("args", [])]
        result = await backend.run([target.name, *extra], Path(workspace), timeout)
        return asdict(result)