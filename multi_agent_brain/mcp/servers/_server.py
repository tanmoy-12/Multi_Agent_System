"""The other side of the pipe: a small MCP server to build ours on.

Writing a server is mostly bookkeeping -- the handshake, the tool list, routing
a call to a function, and turning whatever that function returned into content
blocks. All five of this project's servers do exactly that, so it is written
once here and each server is then only the thing it is actually for.

Two rules this enforces so no individual server has to remember them:

**Nothing but JSON-RPC goes to stdout.** A print statement in a server is a
protocol violation that looks like a parse error at the client. ``sys.stdout``
is therefore taken away at startup and replaced with stderr, so a stray
``print`` in a tool becomes a harmless log line instead of a broken session.

**A tool that raises does not kill the server.** It becomes an error result
with ``isError`` set, which is what MCP has that field for. A server that falls
over on one bad argument takes every later call down with it.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import sys
from typing import Any, Awaitable, Callable, Dict, List, Optional

from .. import protocol

logger = logging.getLogger(__name__)

ToolFunc = Callable[[Dict[str, Any]], Any]


class Tool:
    __slots__ = ("name", "description", "schema", "func", "read_only")

    def __init__(self, name: str, description: str, schema: Dict[str, Any],
                 func: ToolFunc, read_only: bool = True):
        self.name = name
        self.description = description
        self.schema = schema
        self.func = func
        self.read_only = read_only

    def declare(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "inputSchema": self.schema,
                # Not part of MCP's required shape, but a client that can see
                # which calls change something is a client that can refuse
                # them. Ours does.
                "annotations": {"readOnlyHint": self.read_only},
        }


class McpServer:
    """A server: a name, some tools, and a loop over stdin."""

    def __init__(self, name: str, version: str = "1.0",
                 instructions: str = ""):
        self.name = name
        self.version = version
        self.instructions = instructions
        self._tools: Dict[str, Tool] = {}

    # ---- declaring ------------------------------------------------------

    def tool(self, name: str, description: str, schema: Dict[str, Any],
             *, read_only: bool = True):
        """Register a function as a tool. Used as a decorator."""
        def register(func: ToolFunc) -> ToolFunc:
            self._tools[name] = Tool(name, description, schema, func,
                                     read_only)
            return func
        return register

    @property
    def tool_names(self) -> List[str]:
        return list(self._tools)

    def declarations(self) -> List[Dict[str, Any]]:
        return [tool.declare() for tool in self._tools.values()]

    # ---- answering ------------------------------------------------------

    async def handle(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """One request in, one response out. ``None`` for a notification."""
        method = message.get("method")
        message_id = message.get("id")
        params = message.get("params") or {}

        if message_id is None:
            return None  # a notification; nothing is owed

        if method == protocol.INITIALIZE:
            return protocol.result(message_id, {
                "protocolVersion": protocol.PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.name, "version": self.version},
                **({"instructions": self.instructions}
                   if self.instructions else {}),
            })

        if method == protocol.PING:
            return protocol.result(message_id, {})

        if method == protocol.TOOLS_LIST:
            return protocol.result(message_id, {"tools": self.declarations()})

        if method == protocol.TOOLS_CALL:
            return await self._call(message_id, params)

        return protocol.error(message_id, protocol.METHOD_NOT_FOUND,
                              f"{self.name} has no method '{method}'")

    async def _call(self, message_id: Any,
                    params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        tool = self._tools.get(str(name))
        if tool is None:
            return protocol.error(
                message_id, protocol.INVALID_PARAMS,
                f"{self.name} has no tool '{name}'. It has: "
                + ", ".join(sorted(self._tools)))

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return protocol.error(message_id, protocol.INVALID_PARAMS,
                                  "'arguments' must be an object")

        missing = [key for key in tool.schema.get("required", [])
                   if arguments.get(key) in (None, "")]
        if missing:
            return _tool_failed(message_id,
                                f"{name} requires {', '.join(sorted(missing))}")

        try:
            outcome = tool.func(arguments)
            if inspect.isawaitable(outcome):
                outcome = await outcome
        except Exception as exc:  # noqa: BLE001 - a bad call must not be fatal
            logger.exception("%s.%s failed", self.name, name)
            return _tool_failed(message_id,
                                f"{name} failed: {type(exc).__name__}: {exc}")

        # A tool that returns this project's error shape is reporting a
        # refusal, and that is an error result rather than a successful one
        # carrying bad news.
        if isinstance(outcome, dict) and outcome.get("error"):
            return _tool_failed(message_id, outcome["error"],
                                extra=outcome)
        return protocol.result(message_id, {"content": [_as_text(outcome)],
                                            "isError": False})

    # ---- running --------------------------------------------------------

    async def serve(self, reader=None, writer=None) -> None:
        """Read requests until stdin closes."""
        if reader is None:
            reader = _StdinReader()
        out = writer if writer is not None else _RawStdout()

        while True:
            try:
                line = await reader.readline()
            except (asyncio.IncompleteReadError, ConnectionResetError):
                return
            if not line:
                return
            try:
                message = protocol.decode(line)
            except protocol.McpError as exc:
                out.write(protocol.encode(
                    protocol.error(None, protocol.PARSE_ERROR, str(exc))))
                continue

            response = await self.handle(message)
            if response is not None:
                out.write(protocol.encode(response))


class _StdinReader:
    """``readline`` on stdin, awaitable, on every platform.

    The obvious implementation -- ``loop.connect_read_pipe`` on
    ``sys.stdin.buffer`` -- does not work on Windows. The Proactor event loop
    registers handles with an IO completion port, and a console or pipe stdin
    is not a handle it will accept: the call fails with
    ``OSError: [WinError 6] The handle is invalid`` and the server then sits
    there answering nothing while the client waits out its startup timeout.

    So the read happens on a worker thread instead. Nothing is lost by it --
    the loop handles one request at a time regardless -- and the same code now
    runs on Windows, macOS and Linux rather than only the last two.
    """

    def __init__(self, stream=None):
        self._stream = stream or (sys.__stdin__.buffer
                                  if sys.__stdin__ is not None
                                  else sys.stdin.buffer)

    async def readline(self) -> bytes:
        return await asyncio.to_thread(self._stream.readline)


class _RawStdout:
    """Writes bytes to the real stdout, whatever has been done to ``sys.stdout``."""

    def __init__(self):
        self._stream = sys.__stdout__.buffer

    def write(self, data: bytes) -> None:
        self._stream.write(data)
        self._stream.flush()


def _as_text(value: Any) -> Dict[str, Any]:
    if isinstance(value, str):
        return {"type": "text", "text": value}
    try:
        return {"type": "text",
                "text": json.dumps(value, ensure_ascii=False, indent=2,
                                   default=str)}
    except (TypeError, ValueError):  # pragma: no cover
        return {"type": "text", "text": str(value)}


def _tool_failed(message_id: Any, message: str,
                 extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = dict(extra or {})
    payload["error"] = message
    payload.setdefault("error_type", "EXECUTION_ERROR")
    return protocol.result(message_id, {"content": [_as_text(payload)],
                                        "isError": True})


def run(server: McpServer) -> None:
    """Serve on stdin/stdout until the client goes away.

    Called from each server's ``__main__``. Logging goes to stderr; stdout is
    redirected there too, so a stray print cannot corrupt the protocol.
    """
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
    sys.stdout = sys.stderr
    try:
        asyncio.run(server.serve())
    except KeyboardInterrupt:  # pragma: no cover
        pass
