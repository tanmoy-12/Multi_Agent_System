from typing import Any, Dict
from .base import BaseTool
from .sandbox import resolve_within_workspace


class FileReaderTool(BaseTool):
    tool_id = "file_reader"
    name = "File Reader"
    description = "Reads a text file inside the sandbox workspace."

    parameters = {
        "type": "object",
        "properties": {
            "workspace": {"type": "string", "description": "Sandbox workspace directory."},
            "path": {"type": "string", "description": "File path relative to the workspace."},
        },
        "required": ["workspace", "path"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        workspace = arguments.get("workspace")
        path = arguments.get("path")
        if not workspace or not path:
            return {"error": "arguments 'workspace' and 'path' are required", "error_type": "INPUT_ERROR"}
        try:
            target = resolve_within_workspace(workspace, path)
        except ValueError as e:
            return {"error": str(e), "error_type": "INPUT_ERROR"}
        if not target.is_file():
            return {"error": f"file not found: {path}", "error_type": "INPUT_ERROR"}
        content = target.read_text(encoding="utf-8", errors="replace")
        return {"path": path, "content": content, "size": len(content)}