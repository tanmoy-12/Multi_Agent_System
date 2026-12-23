"""Model Context Protocol: this system as a client of MCP servers.

Five servers ship with the project -- git, github, jira, slack and a generic
HTTP API door -- and any third-party stdio server can be added by declaring it
in ``mcp_servers.json``. Each server reaches the agents as one tool whose id
never changes, so the planner's vocabulary is the same whether or not a
subprocess happens to be running.

``catalog`` declares what exists, ``client`` talks to it, ``gateway`` makes it
a tool, and ``servers/`` holds the ones we wrote.
"""

from .catalog import (BUILT_IN, BUILT_IN_IDS, ServerSpec, all_servers,
                      describe_servers, find)
from .client import McpServerProcess, python_server
from .gateway import (POOL, McpGatewayTool, build_mcp_tools, shutdown_all)
from .protocol import McpError

__all__ = [
    "BUILT_IN", "BUILT_IN_IDS", "ServerSpec", "all_servers",
    "describe_servers", "find",
    "McpServerProcess", "python_server",
    "McpGatewayTool", "build_mcp_tools", "shutdown_all", "POOL",
    "McpError",
]
