"""An MCP server, as one of this project's tools.

The agents call tools. MCP servers expose tools. The join between them is the
only interesting decision here, and there are two ways to make it:

**One project tool per MCP tool.** Faithful to MCP, and wrong for this system:
the ids would appear and disappear with the servers, the planner's vocabulary
would change between runs, and the agent selector -- which gates hard on tool
ids -- would route a task nowhere because a subprocess did not start. That
failure has already happened once in this project for the same reason and is
documented in ``tools/__init__.py``.

**One project tool per MCP server, with an ``action``.** The id is stable
(``github`` is always ``github``), the actions are declared in the catalogue so
the planner can see them without starting anything, and a server that is down
is a tool error rather than a routing failure. This is what is built.

The process is started on the first call and kept for the rest of the run,
because starting an npx server costs seconds and a plan may call it twenty
times. ``shutdown_all`` at the end of a run stops every one of them.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..tools.base import BaseTool, tool_error
from .catalog import ServerSpec, all_servers
from .client import McpServerProcess, python_server
from .protocol import McpError

logger = logging.getLogger(__name__)


class McpConnectionPool:
    """The running servers, one per spec, started on demand.

    Module-level state, deliberately: a gateway tool is rebuilt whenever a tool
    registry is built, and a pool per registry would start one subprocess per
    registry. The pool outlives the registries and is emptied by
    ``shutdown_all``.
    """

    def __init__(self) -> None:
        self._servers: Dict[str, McpServerProcess] = {}
        self._locks: Dict[str, asyncio.Lock] = {}

    def _lock(self, tool_id: str) -> asyncio.Lock:
        lock = self._locks.get(tool_id)
        if lock is None:
            lock = self._locks[tool_id] = asyncio.Lock()
        return lock

    async def get(self, spec: ServerSpec) -> McpServerProcess:
        async with self._lock(spec.tool_id):
            server = self._servers.get(spec.tool_id)
            if server is not None and server.running:
                return server
            if spec.module:
                server = python_server(
                    spec.module, spec.tool_id, env=spec.env,
                    startup_timeout=spec.startup_timeout,
                    call_timeout=spec.call_timeout)
            else:
                server = McpServerProcess(
                    spec.tool_id, spec.command or "", spec.args,
                    env=spec.env, startup_timeout=spec.startup_timeout,
                    call_timeout=spec.call_timeout)
            self._servers[spec.tool_id] = server
            await server.start()
            return server

    @property
    def started(self) -> List[str]:
        return [name for name, s in self._servers.items() if s.running]

    async def shutdown_all(self) -> None:
        servers, self._servers = self._servers, {}
        for server in servers.values():
            try:
                await server.stop()
            except Exception as exc:  # noqa: BLE001 - shutting down must finish
                logger.debug("stopping %s: %s", server.name, exc)


#: The one pool.
POOL = McpConnectionPool()


async def shutdown_all() -> None:
    """Stop every MCP server this process started. Safe to call twice."""
    await POOL.shutdown_all()


class McpGatewayTool(BaseTool):
    """One MCP server, callable as a tool.

    ``parameters`` is built from the catalogue rather than from the server, so
    a planner reading the schema sees the same actions whether or not anything
    is running.
    """

    def __init__(self, spec: ServerSpec):
        self.spec = spec
        self.tool_id = spec.tool_id
        self.name = spec.name
        self._discovered: Optional[List[Dict[str, Any]]] = None

        setup = ""
        if spec.requires_env and not spec.configured():
            setup = (f" Not configured: set "
                     f"{', '.join(spec.missing_env())} in .env. "
                     f"{spec.without_env}").rstrip()
        self.description = (
            f"{spec.summary} Call it with 'action' (one of: "
            f"{', '.join(spec.actions) if spec.actions else 'discovered at '
                                                            'call time'}) and "
            f"'arguments' for that action. Use action='list_actions' to see "
            f"each action's own arguments."
            f"{' Read-only.' if spec.read_only else ''}{setup}")

        self.side_effects = (("network",) if not spec.module
                             or spec.tool_id != "git" else ())
        if not spec.read_only:
            self.side_effects = tuple(self.side_effects) + ("writes_remote",)

        self.parameters = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "Which of the server's tools to call. "
                                   "'list_actions' describes them all.",
                    **({"enum": list(spec.actions) + ["list_actions"]}
                       if spec.actions else {}),
                },
                "arguments": {
                    "type": "object",
                    "description": "The arguments for that action. Call "
                                   "action='list_actions' for their schemas.",
                },
            },
            "required": ["action"],
        }

    # ---- what the server says it can do ---------------------------------

    async def _actions(self) -> Any:
        """The server's real tool list, fetched once and kept."""
        if self._discovered is not None:
            return self._discovered
        server = await POOL.get(self.spec)
        self._discovered = await server.list_tools()
        self._verify(self._discovered)
        return self._discovered

    def _verify(self, discovered: List[Dict[str, Any]]) -> None:
        """Compare what was declared with what the server actually offers.

        A mismatch is logged, never raised. The declaration is what the
        planner routes on; if it has drifted from the server, the person who
        maintains the catalogue needs to know, and the run does not need to
        stop.
        """
        if not self.spec.actions:
            return
        live = {tool["name"] for tool in discovered}
        declared = set(self.spec.actions)
        if live and declared - live:
            logger.warning(
                "%s declares action(s) its server does not offer: %s",
                self.tool_id, ", ".join(sorted(declared - live)))
        if live - declared:
            logger.info(
                "%s offers action(s) not in the catalogue: %s",
                self.tool_id, ", ".join(sorted(live - declared)))

    # ---- calling it ------------------------------------------------------

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        action = str(arguments.get("action") or "").strip()
        if not action:
            return tool_error(
                f"'action' is required. {self.tool_id} offers: "
                + (", ".join(self.spec.actions) or "ask with "
                                                   "action='list_actions'"))

        if self.spec.requires_env and not self.spec.configured():
            return tool_error(
                f"{self.name} is not configured: set "
                f"{', '.join(self.spec.missing_env())} in .env. "
                f"{self.spec.without_env}".strip(),
                "NOT_CONFIGURED", missing_env=self.spec.missing_env())

        if action == "list_actions":
            return await self._list_actions()

        if self.spec.actions and action not in self.spec.actions:
            return tool_error(
                f"{self.tool_id} has no action '{action}'. It has: "
                + ", ".join(self.spec.actions))

        payload = arguments.get("arguments")
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            return tool_error(f"'arguments' must be an object, got "
                              f"{type(payload).__name__}")

        try:
            server = await POOL.get(self.spec)
            outcome = await server.call(action, payload)
        except McpError as exc:
            # The server would not start, died, or did not answer. This is the
            # one failure an agent cannot fix by changing its arguments, so it
            # says which server and what happened.
            return tool_error(f"{self.name}: {exc.explanation}",
                              "UPSTREAM_ERROR", server=self.tool_id,
                              action=action)
        except Exception as exc:  # noqa: BLE001
            logger.exception("%s.%s failed", self.tool_id, action)
            return tool_error(
                f"{self.name}.{action} failed: {type(exc).__name__}: {exc}",
                "EXECUTION_ERROR", server=self.tool_id, action=action)

        if isinstance(outcome, dict) and outcome.get("error"):
            # The server ran and refused. Its own message is better than
            # anything this layer could write, so it is passed through with
            # only the provenance added.
            return {**outcome, "server": self.tool_id, "action": action}
        if isinstance(outcome, dict):
            return {**outcome, "server": self.tool_id, "action": action}
        return {"server": self.tool_id, "action": action, "result": outcome}

    async def _list_actions(self) -> Any:
        try:
            discovered = await self._actions()
        except McpError as exc:
            # Falling back to the declaration is the point of declaring it:
            # the caller still learns what the server is for.
            return {
                "server": self.tool_id,
                "available": False,
                "reason": exc.explanation,
                "actions": [{"name": name} for name in self.spec.actions],
                "note": "The server could not be started, so these are the "
                        "declared actions without their argument schemas.",
            }
        return {
            "server": self.tool_id,
            "available": True,
            "read_only": self.spec.read_only,
            "actions": [{"name": tool["name"],
                         "description": tool["description"],
                         "arguments": tool["inputSchema"]}
                        for tool in discovered],
        }


def build_mcp_tools(include_external: bool = True) -> List[McpGatewayTool]:
    """A gateway for every declared server.

    Unconfigured servers are included on purpose. A tool that exists and says
    "set JIRA_BASE_URL in .env" is more use than a tool that is missing: the
    first tells the person what to do, the second makes the planner route the
    task somewhere else and produce a confident answer from the wrong source.
    """
    specs = all_servers() if include_external else ()
    if not include_external:
        from .catalog import BUILT_IN
        specs = BUILT_IN
    return [McpGatewayTool(spec) for spec in specs]
