"""Which MCP servers exist, declared in one place.

This file is the reason the tool vocabulary does not drift. The lesson is
written into ``tools/__init__.py`` already: a hand-written list of tool ids
went stale, the planner offered the model a tool nobody had built, the agent
selector gated on it, and a run died with "No capable agent found" for a task
any agent could have done.

MCP makes that failure easy to repeat, because an MCP server's tools are
discovered at *runtime* -- a server that is down advertises nothing. If the
vocabulary came from discovery, the planner's options would change depending on
whether a subprocess happened to start, and a plan written on Tuesday would be
unroutable on Wednesday.

So the id of each server, and the actions it offers, are **declared here**,
and discovery is used to *check* the declaration rather than to build it. A
server being down then becomes what it should be: a tool error at call time
saying the server would not start, on a task that still routed correctly.

Adding a third-party server is adding an entry with ``command`` and ``args``.
Adding one of ours is adding an entry with ``module``. Nothing else changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ServerSpec:
    """One MCP server this system knows how to reach."""

    #: The tool id agents and the planner use. Stable forever.
    tool_id: str
    name: str
    summary: str

    #: The actions the gateway advertises. Declared, not discovered.
    actions: Tuple[str, ...]

    #: Ours: a module run with this interpreter. Mutually exclusive with
    #: ``command``.
    module: Optional[str] = None

    #: Third-party: a program and its arguments.
    command: Optional[str] = None
    args: Tuple[str, ...] = ()

    #: Environment variables the server needs, and what it does without them.
    #: Documentation and a readiness check in one -- ``configured()`` uses it.
    requires_env: Tuple[str, ...] = ()
    optional_env: Tuple[str, ...] = ()
    without_env: str = ""

    #: True when no tool on this server can change anything at the far end.
    read_only: bool = True

    #: Extra environment passed to the child, beyond what it inherits.
    env: Dict[str, str] = field(default_factory=dict)

    startup_timeout: float = 60.0
    call_timeout: float = 45.0

    def configured(self) -> bool:
        """Whether this server has what it needs to be useful."""
        return all(_present(name) for name in self.requires_env)

    def missing_env(self) -> List[str]:
        return [name for name in self.requires_env if not _present(name)]

    def describe(self) -> Dict[str, object]:
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "summary": self.summary,
            "actions": list(self.actions),
            "kind": "built-in" if self.module else "external",
            "read_only": self.read_only,
            "configured": self.configured(),
            # Names only. The value of a secret never appears here.
            "requires_env": list(self.requires_env),
            "optional_env": list(self.optional_env),
            "missing_env": self.missing_env(),
        }


def _present(name: str) -> bool:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return False
    return not raw.lower().startswith(
        ("your_", "your-", "<", "replace", "changeme", "todo", "insert_",
         "xoxb-your"))


_OURS = "multi_agent_brain.mcp.servers"


#: Every server this system ships. Order is the order they are listed to a
#: person, so the ones that need no setup come first.
BUILT_IN: Tuple[ServerSpec, ...] = (
    ServerSpec(
        tool_id="git",
        name="Git",
        summary="Read a git repository on this machine: history, diffs, "
                "status, blame, contributors, and a file at any revision.",
        actions=("git_log", "git_status", "git_diff", "git_show",
                 "git_file_at", "git_blame", "git_branches",
                 "git_contributors"),
        module=f"{_OURS}.git_server",
        optional_env=("GIT_DEFAULT_REPO",),
        without_env="Works with no setup; defaults to the working directory.",
    ),
    ServerSpec(
        tool_id="github",
        name="GitHub",
        summary="Read-only GitHub: repository metadata, README, files, "
                "issues, pull requests, commits, and search.",
        actions=("get_repo", "get_readme", "get_file", "list_issues",
                 "get_issue", "list_pull_requests", "list_commits",
                 "search_repositories", "search_code", "rate_limit"),
        module=f"{_OURS}.github_server",
        optional_env=("GITHUB_TOKEN",),
        without_env="Works without a token on public repositories, at "
                    "GitHub's unauthenticated limit of 60 requests an hour. "
                    "GITHUB_TOKEN raises that to 5,000 and allows code "
                    "search and private repositories.",
    ),
    ServerSpec(
        tool_id="jira",
        name="Jira",
        summary="Read-only Jira: projects, issues, comments and JQL search.",
        actions=("list_projects", "list_issues", "search_issues", "get_issue",
                 "whoami"),
        module=f"{_OURS}.jira_server",
        requires_env=("JIRA_BASE_URL", "JIRA_API_TOKEN"),
        optional_env=("JIRA_EMAIL", "JIRA_AUTH"),
        without_env="Needs a site URL and an API token before it can answer "
                    "anything.",
    ),
    ServerSpec(
        tool_id="slack",
        name="Slack",
        summary="Read-only Slack: channels, message history, threads and "
                "search.",
        actions=("list_channels", "read_channel", "read_thread",
                 "search_messages", "whoami"),
        module=f"{_OURS}.slack_server",
        requires_env=("SLACK_BOT_TOKEN",),
        optional_env=("SLACK_USER_TOKEN",),
        without_env="Needs a bot token. Search additionally needs a user "
                    "token, which Slack does not issue to bots.",
    ),
    ServerSpec(
        tool_id="http_api",
        name="HTTP API",
        summary="Call an HTTP API the operator has declared. GET on any "
                "declared base; POST only on one also marked writable.",
        actions=("http_get", "http_post", "list_apis"),
        module=f"{_OURS}.http_server",
        requires_env=("MCP_HTTP_ALLOWED_BASES",),
        optional_env=("MCP_HTTP_WRITABLE_BASES",),
        without_env="Reaches nothing until at least one base URL is "
                    "declared.",
        # http_post exists, so this server is not read-only as a whole even
        # though it refuses writes unless a second setting allows them.
        read_only=False,
    ),
)


def external_servers() -> Tuple[ServerSpec, ...]:
    """Third-party MCP servers declared in ``mcp_servers.json``.

    The file is optional and lives beside ``.env``. Its shape is the one every
    other MCP client uses, so a server already configured for another tool can
    be pasted straight in::

        {
          "mcpServers": {
            "weather": {
              "command": "npx",
              "args": ["-y", "@some/mcp-server-weather"],
              "actions": ["get_forecast"],
              "env": {"WEATHER_API_KEY": "${WEATHER_KEY}"}
            }
          }
        }

    ``actions`` is this project's addition and the one field that matters:
    without it the planner cannot know what the server offers until it has
    started, which is the drift this module exists to prevent. A server
    declared without actions is loaded with an empty action list and the
    gateway fills it from discovery at call time -- usable, but invisible to
    the planner until then, and that trade is stated rather than hidden.
    """
    import json
    from pathlib import Path

    from ..config import PROJECT_ROOT

    path = Path(os.getenv("MCP_SERVERS_FILE")
                or (PROJECT_ROOT / "mcp_servers.json"))
    if not path.is_file():
        return ()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()

    declared = raw.get("mcpServers") if isinstance(raw, dict) else None
    if not isinstance(declared, dict):
        return ()

    reserved = {spec.tool_id for spec in BUILT_IN}
    specs: List[ServerSpec] = []
    for key, body in declared.items():
        if not isinstance(body, dict) or not body.get("command"):
            continue
        tool_id = str(key).strip().lower().replace("-", "_").replace(" ", "_")
        if not tool_id.isidentifier() or tool_id in reserved:
            # A declaration cannot shadow a built-in server: that would let a
            # config file silently replace the read-only GitHub server with
            # something else under the same name.
            continue
        reserved.add(tool_id)
        specs.append(ServerSpec(
            tool_id=tool_id,
            name=str(body.get("name") or key),
            summary=str(body.get("summary")
                        or f"External MCP server '{key}'."),
            actions=tuple(str(a) for a in (body.get("actions") or [])),
            command=str(body["command"]),
            args=tuple(str(a) for a in (body.get("args") or [])),
            env={str(k): _expand(str(v))
                 for k, v in (body.get("env") or {}).items()},
            read_only=bool(body.get("read_only", False)),
            startup_timeout=float(body.get("startup_timeout") or 60.0),
            call_timeout=float(body.get("call_timeout") or 45.0),
        ))
    return tuple(specs)


def _expand(value: str) -> str:
    """``${NAME}`` in a declared env value reads from the real environment.

    So a config file can be committed while the secret stays in ``.env``.
    """
    if value.startswith("${") and value.endswith("}"):
        return os.getenv(value[2:-1], "")
    return value


def all_servers() -> Tuple[ServerSpec, ...]:
    return BUILT_IN + external_servers()


def find(tool_id: str) -> Optional[ServerSpec]:
    return next((s for s in all_servers() if s.tool_id == tool_id), None)


#: The ids of the servers that ship with the system. Static, so the planner's
#: vocabulary and the agent selector's gate are the same on every run.
BUILT_IN_IDS: Tuple[str, ...] = tuple(spec.tool_id for spec in BUILT_IN)


def describe_servers() -> List[Dict[str, object]]:
    """Every server and whether it is ready, for the dashboard and the docs."""
    return [spec.describe() for spec in all_servers()]
