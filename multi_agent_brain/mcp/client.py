"""Talking to an MCP server over its standard input and output.

One server, one subprocess, one pipe each way. The client owns the process: it
starts it on first use, holds it for as long as the run needs it, and kills it
on the way out. A server that will not start, will not answer, or dies halfway
through is reported as a tool error rather than raised at an agent, because an
agent's job is to tell the person what happened, not to crash.

Three things here are worth more than they look:

**stderr is drained, always.** A server that logs to stderr -- which is the one
place it is allowed to log -- fills the pipe buffer and then blocks forever on
its next write. A client that never reads stderr therefore hangs servers that
are working perfectly. The last few lines are kept, because when a server dies
during ``initialize`` they are the only explanation anyone will get.

**Every call has a deadline.** A subprocess that stops answering is
indistinguishable from one that is thinking, and without a timeout the whole
run waits on it.

**One call at a time per server.** JSON-RPC allows ids to be interleaved and
this client does not use that: a lock around each exchange costs nothing at
these volumes and removes a class of bug that only shows up under the parallel
execution this system does all the time.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections import deque
from typing import Any, Dict, List, Optional, Sequence

from . import protocol
from .protocol import McpError

logger = logging.getLogger(__name__)

#: How long to wait for the handshake before giving up on a server. npx-based
#: servers download their package on first run, which is slow and worth
#: waiting for once.
DEFAULT_STARTUP_TIMEOUT = 60.0

#: How long any one ``tools/call`` may take.
DEFAULT_CALL_TIMEOUT = 45.0

#: How many stderr lines to keep for the error message.
_STDERR_KEPT = 20


class McpServerProcess:
    """A running MCP server, and the conversation with it."""

    def __init__(self, name: str, command: str, args: Sequence[str] = (),
                 env: Optional[Dict[str, str]] = None,
                 cwd: Optional[str] = None,
                 *, startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
                 call_timeout: float = DEFAULT_CALL_TIMEOUT):
        self.name = name
        self.command = command
        self.args = list(args)
        self.env_overrides = dict(env or {})
        self.cwd = cwd
        self.startup_timeout = startup_timeout
        self.call_timeout = call_timeout

        self._process: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._stderr: deque = deque(maxlen=_STDERR_KEPT)
        self._stderr_task: Optional[asyncio.Task] = None
        self._server_info: Dict[str, Any] = {}
        self._tools: List[Dict[str, Any]] = []
        self._started = False

    # ---- lifecycle -------------------------------------------------------

    @property
    def running(self) -> bool:
        return (self._process is not None
                and self._process.returncode is None
                and self._started)

    @property
    def server_info(self) -> Dict[str, Any]:
        return dict(self._server_info)

    @property
    def tools(self) -> List[Dict[str, Any]]:
        return [dict(t) for t in self._tools]

    def _environment(self) -> Dict[str, str]:
        """The child's environment: this process's, plus what was declared.

        Inherited wholesale on purpose -- a server needs PATH, and on Windows
        it needs SYSTEMROOT and a dozen others or it will not start at all.
        The declared overrides are where a token arrives, and they are the
        only thing this class ever puts in there.
        """
        env = dict(os.environ)
        env.update({k: v for k, v in self.env_overrides.items() if v})
        env.setdefault("PYTHONIOENCODING", "utf-8")
        # A server must not buffer: a line written and not flushed is a hang.
        env.setdefault("PYTHONUNBUFFERED", "1")
        return env

    async def start(self) -> None:
        """Start the process and complete the handshake. Idempotent."""
        if self.running:
            return
        async with self._lock:
            if self.running:
                return
            try:
                self._process = await asyncio.create_subprocess_exec(
                    self.command, *self.args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=self._environment(),
                    cwd=self.cwd,
                )
            except FileNotFoundError:
                raise McpError(
                    f"'{self.command}' is not on PATH, so the {self.name} "
                    f"server cannot be started")
            except OSError as exc:
                raise McpError(f"the {self.name} server would not start: {exc}")

            self._stderr_task = asyncio.create_task(self._drain_stderr())

            try:
                hello = await asyncio.wait_for(
                    self._exchange(protocol.INITIALIZE,
                                   protocol.initialize_params(
                                       "multi-agent-brain", "1.0")),
                    timeout=self.startup_timeout)
            except asyncio.TimeoutError:
                await self._stop_locked()
                raise McpError(
                    f"the {self.name} server did not answer initialize within "
                    f"{self.startup_timeout:.0f}s{self._stderr_hint()}")
            except McpError:
                await self._stop_locked()
                raise

            self._server_info = hello.get("serverInfo") or {}
            version = hello.get("protocolVersion") or ""
            if version and version not in protocol.KNOWN_PROTOCOL_VERSIONS:
                # Not fatal. Both sides send a version precisely so neither has
                # to refuse the other over it.
                logger.info("%s speaks MCP %s, which this client has not been "
                            "tested against; carrying on", self.name, version)

            await self._send(protocol.notification(protocol.INITIALIZED))
            self._started = True

            try:
                listed = await asyncio.wait_for(
                    self._exchange(protocol.TOOLS_LIST, {}),
                    timeout=self.startup_timeout)
                self._tools = protocol.tool_declarations(listed)
            except (asyncio.TimeoutError, McpError) as exc:
                # A server with no usable tool list is a server with nothing to
                # offer, but it is still alive; let the caller decide.
                logger.warning("%s would not list its tools: %s", self.name, exc)
                self._tools = []

            logger.info("MCP server '%s' ready: %s, %d tool(s)", self.name,
                        self._server_info.get("name", "unnamed"),
                        len(self._tools))

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        self._started = False
        process, self._process = self._process, None
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            self._stderr_task = None
        if process is None or process.returncode is not None:
            return
        try:
            if process.stdin is not None and not process.stdin.is_closing():
                process.stdin.close()
        except Exception:  # noqa: BLE001 - closing a dead pipe is not news
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            process.kill()
            # Reaped so the child does not linger as a zombie.
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except asyncio.TimeoutError:  # pragma: no cover
                logger.error("MCP server '%s' would not die", self.name)

    async def __aenter__(self) -> "McpServerProcess":
        await self.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.stop()

    # ---- the wire --------------------------------------------------------

    async def _drain_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        try:
            while True:
                line = await process.stderr.readline()
                if not line:
                    return
                text = line.decode("utf-8", "replace").rstrip()
                if text:
                    self._stderr.append(text)
                    logger.debug("[%s stderr] %s", self.name, text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("stopped reading %s stderr: %s", self.name, exc)

    def _stderr_hint(self) -> str:
        if not self._stderr:
            return ""
        return ". It last said: " + " | ".join(list(self._stderr)[-3:])

    async def _send(self, message: Dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise McpError(f"the {self.name} server is not running")
        try:
            process.stdin.write(protocol.encode(message))
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            raise McpError(f"the {self.name} server closed its input"
                           f"{self._stderr_hint()}")

    async def _read_reply(self, expected_id: Any) -> Dict[str, Any]:
        """Read until the reply with this id arrives.

        Anything else on the pipe -- a notification, a request the server makes
        of us, a reply to a call that already timed out -- is skipped. Skipping
        is what keeps one timeout from desynchronising every call after it.
        """
        process = self._process
        if process is None or process.stdout is None:
            raise McpError(f"the {self.name} server is not running")

        while True:
            line = await process.stdout.readline()
            if not line:
                code = process.returncode
                raise McpError(
                    f"the {self.name} server stopped speaking"
                    + (f" and exited with code {code}" if code is not None else "")
                    + self._stderr_hint())
            message = protocol.decode(line)

            if message.get("id") != expected_id:
                if "method" in message and "id" not in message:
                    logger.debug("[%s] notification: %s", self.name,
                                 message.get("method"))
                else:
                    logger.debug("[%s] skipping a message for id %r while "
                                 "waiting for %r", self.name,
                                 message.get("id"), expected_id)
                continue

            if "error" in message:
                body = message["error"] or {}
                raise McpError(str(body.get("message") or "the server refused "
                                                          "the call"),
                               body.get("code"), body.get("data"))
            payload = message.get("result")
            if not isinstance(payload, dict):
                raise McpError(f"the {self.name} server's reply had no result")
            return payload

    async def _exchange(self, method: str,
                        params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        self._next_id += 1
        message_id = self._next_id
        await self._send(protocol.request(method, params, id=message_id))
        return await self._read_reply(message_id)

    # ---- what callers use ------------------------------------------------

    async def list_tools(self, *, refresh: bool = False) -> List[Dict[str, Any]]:
        await self.start()
        if refresh:
            async with self._lock:
                listed = await asyncio.wait_for(
                    self._exchange(protocol.TOOLS_LIST, {}),
                    timeout=self.call_timeout)
                self._tools = protocol.tool_declarations(listed)
        return self.tools

    async def call(self, tool: str, arguments: Optional[Dict[str, Any]] = None,
                   *, timeout: Optional[float] = None) -> Any:
        """Call one of the server's tools and return what it said.

        Raises ``McpError`` when the call could not be made. A tool that ran
        and refused comes back as a dict carrying ``error``, in this project's
        own tool-error shape, so an agent needs no second convention.
        """
        await self.start()
        limit = timeout if timeout is not None else self.call_timeout
        async with self._lock:
            try:
                payload = await asyncio.wait_for(
                    self._exchange(protocol.TOOLS_CALL,
                                   {"name": tool,
                                    "arguments": dict(arguments or {})}),
                    timeout=limit)
            except asyncio.TimeoutError:
                # The reply may still arrive later; the id is remembered as
                # already-spent, and ``_read_reply`` skips it.
                raise McpError(f"{self.name}.{tool} did not answer within "
                               f"{limit:.0f}s")

        if protocol.is_error_result(payload):
            content = protocol.call_content(payload)
            if isinstance(content, dict) and content.get("error"):
                # The server's own refusal, kept whole. Flattening it to
                # UPSTREAM_ERROR threw away the error_type the server chose,
                # so "set GITHUB_TOKEN in .env" -- a NOT_CONFIGURED the
                # operator can act on -- arrived looking like GitHub was down.
                return dict(content)
            message = content if isinstance(content, str) else None
            return {"error": str(message or f"{self.name}.{tool} refused the "
                                            f"call"),
                    "error_type": "UPSTREAM_ERROR"}
        return protocol.call_content(payload)


def python_server(module: str, name: str,
                  env: Optional[Dict[str, str]] = None,
                  **kwargs) -> McpServerProcess:
    """One of this project's own servers, run with this interpreter.

    ``sys.executable`` rather than ``python``: the venv's interpreter has the
    dependencies, and the one on PATH frequently does not.

    The project root is put on the child's ``PYTHONPATH``. ``python -m`` gives
    the child a fresh ``sys.path`` built from *its* working directory, so a
    parent that found ``multi_agent_brain`` through its own ``sys.path`` --
    because it was launched from the project, or inserted the path itself --
    starts a child that cannot import it at all. The symptom is a server that
    dies during the handshake with ``ModuleNotFoundError`` on stderr, which
    only appears if something is reading stderr. ``cwd`` is deliberately left
    alone: the git server reads it as "this repository", and that should stay
    the directory the person is working in.
    """
    from ..config import PROJECT_ROOT

    root = str(PROJECT_ROOT)
    existing = os.environ.get("PYTHONPATH", "")
    merged = dict(env or {})
    merged.setdefault(
        "PYTHONPATH",
        root if not existing else root + os.pathsep + existing)
    return McpServerProcess(name, sys.executable, ["-m", module], env=merged,
                            **kwargs)
