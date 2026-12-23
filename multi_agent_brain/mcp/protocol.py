"""The Model Context Protocol, as much of it as a client needs.

MCP is JSON-RPC 2.0 over newline-delimited JSON on a pipe. That is the whole
transport: a request is one line, a response is one line, and the framing
problem that makes most wire protocols tedious does not arise. Implementing it
here rather than taking the ``mcp`` package as a dependency is a deliberate
choice -- the client is about two hundred lines, this project already speaks
JSON to Ollama over httpx, and a protocol we implement is a protocol we can
read when something goes wrong at three in the morning.

The handshake, in order:

1. ``initialize``      -- the client states its protocol version; the server
                          replies with its own version and capabilities.
2. ``notifications/initialized``
                       -- the client confirms. No reply; it is a notification.
3. ``tools/list``      -- what the server can do, each with a JSON Schema.
4. ``tools/call``      -- do one of them.

A server that answers ``initialize`` with a protocol version we do not know is
not rejected. The field exists so both sides can degrade, and refusing to talk
to a newer server would make this client the thing that breaks.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

#: The revision this client implements. Sent in ``initialize``; a server may
#: answer with a different one, which is allowed and not an error.
PROTOCOL_VERSION = "2024-11-05"

#: Versions whose shapes this client is known to handle.
KNOWN_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")

# Method names, written once so a typo is a NameError rather than a silent
# "method not found" from the far end.
INITIALIZE = "initialize"
INITIALIZED = "notifications/initialized"
TOOLS_LIST = "tools/list"
TOOLS_CALL = "tools/call"
PING = "ping"

#: JSON-RPC's own error codes, plus the one MCP adds.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

ERROR_NAMES = {
    PARSE_ERROR: "the message was not valid JSON",
    INVALID_REQUEST: "the message was not a valid request",
    METHOD_NOT_FOUND: "the server does not have that method",
    INVALID_PARAMS: "the arguments were not what the method expects",
    INTERNAL_ERROR: "the server failed while handling the call",
}


class McpError(Exception):
    """A failure that came from the protocol or the far end of the pipe."""

    def __init__(self, message: str, code: Optional[int] = None,
                 data: Any = None):
        super().__init__(message)
        self.code = code
        self.data = data

    @property
    def explanation(self) -> str:
        known = ERROR_NAMES.get(self.code or 0)
        return f"{self} ({known})" if known else str(self)


# ---------------------------------------------------------------------------
# building messages
# ---------------------------------------------------------------------------


def request(method: str, params: Optional[Dict[str, Any]] = None,
            *, id: Any = 1) -> Dict[str, Any]:
    message: Dict[str, Any] = {"jsonrpc": "2.0", "id": id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def notification(method: str,
                 params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A message with no ``id``, which means no reply is expected or allowed."""
    message: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    return message


def result(id: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id, "result": payload}


def error(id: Any, code: int, message: str,
          data: Any = None) -> Dict[str, Any]:
    body: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        body["data"] = data
    return {"jsonrpc": "2.0", "id": id, "error": body}


def encode(message: Dict[str, Any]) -> bytes:
    """One message as one line. No newline may survive inside it."""
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":"))
            + "\n").encode("utf-8")


def decode(line: bytes) -> Dict[str, Any]:
    try:
        text = line.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise McpError(f"the server sent bytes that are not UTF-8: {exc}",
                       PARSE_ERROR)
    if not text:
        raise McpError("the server sent an empty line", PARSE_ERROR)
    try:
        message = json.loads(text)
    except json.JSONDecodeError as exc:
        # Worth quoting: the usual cause is a server printing a log line to
        # stdout, which is the one place an MCP server must never print.
        raise McpError(
            f"the server sent something that is not JSON ({exc}): "
            f"{text[:200]}", PARSE_ERROR)
    if not isinstance(message, dict):
        raise McpError(f"a message must be an object, got "
                       f"{type(message).__name__}", INVALID_REQUEST)
    return message


# ---------------------------------------------------------------------------
# reading them
# ---------------------------------------------------------------------------


def initialize_params(client_name: str, client_version: str) -> Dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        # This client reads tools. It does not offer sampling (letting the
        # server ask *us* to run a model) or roots, and says so rather than
        # claiming capabilities it would then fail to honour.
        "capabilities": {},
        "clientInfo": {"name": client_name, "version": client_version},
    }


def tool_declarations(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The ``tools/list`` result as a plain list, whatever shape it arrived in."""
    tools = payload.get("tools")
    if not isinstance(tools, list):
        return []
    declared = []
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        declared.append({
            "name": str(tool["name"]),
            "description": str(tool.get("description") or ""),
            # ``inputSchema`` is MCP's spelling of this project's ``parameters``.
            "inputSchema": tool.get("inputSchema")
            or {"type": "object", "properties": {}},
        })
    return declared


def call_content(payload: Dict[str, Any]) -> Any:
    """What a ``tools/call`` result actually said.

    MCP wraps every result in a list of content blocks, which is right for a
    protocol carrying text, images and embedded resources, and unhelpful for a
    caller that wants the answer. A single text block holding JSON is unwrapped
    to that JSON, because every server here answers that way and the agents
    want a dict. Anything richer is returned as the blocks themselves rather
    than flattened into prose that loses the images.
    """
    content = payload.get("content")
    if not isinstance(content, list) or not content:
        # A server is allowed to answer with structured content directly.
        structured = payload.get("structuredContent")
        return structured if structured is not None else payload

    texts = [block.get("text", "") for block in content
             if isinstance(block, dict) and block.get("type") == "text"]
    if len(texts) == len(content) == 1:
        single = texts[0]
        try:
            return json.loads(single)
        except (json.JSONDecodeError, TypeError):
            return single
    if texts and len(texts) == len(content):
        return "\n".join(texts)
    return content


def is_error_result(payload: Dict[str, Any]) -> bool:
    """MCP reports a tool's own failure in the result, not as a JSON-RPC error.

    The distinction matters: a JSON-RPC error means the call could not be made,
    while ``isError`` means it was made and the tool said no. The second is
    something an agent can act on.
    """
    return bool(payload.get("isError"))
