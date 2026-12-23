from typing import Any, Dict
from .base import BaseTool
from .sandbox import resolve_within_workspace


class FileWriterTool(BaseTool):
    tool_id = "file_writer"
    name = "File Writer"
    description = "Creates or overwrites a text file inside the sandbox workspace."
    side_effects = ("writes_file",)

    parameters = {
        "type": "object",
        "properties": {
            "workspace": {"type": "string", "description": "Sandbox workspace directory."},
            "path": {"type": "string", "description": "File path relative to the workspace."},
            "content": {"type": "string", "description": "Text to write."},
        },
        "required": ["workspace", "path", "content"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        workspace = arguments.get("workspace")
        path = arguments.get("path")
        content = arguments.get("content")
        if not workspace or not path or content is None:
            return {"error": "arguments 'workspace', 'path' and 'content' are required", "error_type": "INPUT_ERROR"}
        try:
            target = resolve_within_workspace(workspace, path)
        except ValueError as e:
            return {"error": str(e), "error_type": "INPUT_ERROR"}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": path, "bytes": len(content)}