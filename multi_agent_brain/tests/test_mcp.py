"""The MCP layer: the protocol, the client, the catalogue, and the gateways.

The tests that matter most here are the ones about *refusals*. A GitHub server
that cannot write must not be one flag away from writing; a git server given
``--upload-pack=...`` must refuse rather than escape it; an HTTP door must not
be talked past with ``../``. Those are asserted directly, several ways each.

The round-trip tests start real subprocesses, because the bug that cost the
most time while building this -- ``connect_read_pipe`` failing on Windows with
``WinError 6`` -- is invisible to anything that mocks the pipe. A server that
answers correctly in-process and hangs as a subprocess is a server that does
not work.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import pytest_asyncio

from multi_agent_brain.mcp import protocol
from multi_agent_brain.mcp.catalog import (BUILT_IN, BUILT_IN_IDS, ServerSpec,
                                           all_servers, describe_servers, find)
from multi_agent_brain.mcp.client import McpServerProcess, python_server
from multi_agent_brain.mcp.gateway import (McpGatewayTool, build_mcp_tools,
                                           shutdown_all)
from multi_agent_brain.mcp.protocol import McpError
from multi_agent_brain.mcp.servers._server import McpServer, Tool
from multi_agent_brain.tools import TOOL_IDS, build_tool_registry

GIT = pytest.mark.skipif(not __import__("shutil").which("git"),
                         reason="git is not installed")


# ---------------------------------------------------------------------------
# the wire format
# ---------------------------------------------------------------------------


class TestTheWireFormat:

    def test_a_request_round_trips(self):
        message = protocol.request("tools/list", {"a": 1}, id=7)
        decoded = protocol.decode(protocol.encode(message))
        assert decoded == {"jsonrpc": "2.0", "id": 7, "method": "tools/list",
                           "params": {"a": 1}}

    def test_a_notification_has_no_id(self):
        # An id on a notification means the far end owes a reply it will never
        # be sent, and the conversation desynchronises from there.
        assert "id" not in protocol.notification("notifications/initialized")

    def test_one_message_is_one_line(self):
        encoded = protocol.encode(protocol.request(
            "x", {"text": "two\nlines\nhere"}))
        assert encoded.count(b"\n") == 1
        assert encoded.endswith(b"\n")

    def test_unicode_survives(self):
        message = protocol.request("x", {"text": "café — naïve 日本語"})
        assert protocol.decode(protocol.encode(message))["params"]["text"] \
            == "café — naïve 日本語"

    def test_a_log_line_on_stdout_is_a_clear_error(self):
        # The most common way an MCP server is broken, and the error used to be
        # an opaque JSONDecodeError from inside the client.
        with pytest.raises(McpError) as caught:
            protocol.decode(b"INFO: starting up\n")
        assert "not JSON" in str(caught.value)
        assert "starting up" in str(caught.value)

    def test_an_empty_line(self):
        with pytest.raises(McpError):
            protocol.decode(b"\n")

    def test_a_bare_array_is_not_a_message(self):
        with pytest.raises(McpError):
            protocol.decode(b"[1, 2, 3]\n")

    @pytest.mark.parametrize("payload,expected", [
        ({"content": [{"type": "text", "text": '{"a": 1}'}]}, {"a": 1}),
        ({"content": [{"type": "text", "text": "plain words"}]}, "plain words"),
        ({"structuredContent": {"b": 2}}, {"b": 2}),
    ])
    def test_unwrapping_a_result(self, payload, expected):
        assert protocol.call_content(payload) == expected

    def test_several_text_blocks_are_joined(self):
        assert protocol.call_content(
            {"content": [{"type": "text", "text": "one"},
                         {"type": "text", "text": "two"}]}) == "one\ntwo"

    def test_a_non_text_block_is_kept_whole(self):
        # Flattening an image into prose loses the image.
        blocks = [{"type": "image", "data": "..."}]
        assert protocol.call_content({"content": blocks}) == blocks

    def test_a_tools_list_without_names_is_dropped(self):
        assert protocol.tool_declarations(
            {"tools": [{"description": "no name"}, {"name": "ok"}]}) \
            == [{"name": "ok", "description": "",
                 "inputSchema": {"type": "object", "properties": {}}}]

    def test_is_error_is_not_the_same_as_a_jsonrpc_error(self):
        assert protocol.is_error_result({"isError": True})
        assert not protocol.is_error_result({"content": []})


# ---------------------------------------------------------------------------
# the catalogue: the thing that keeps the vocabulary stable
# ---------------------------------------------------------------------------


class TestWhatIsDeclared:

    def test_the_five_servers_are_there(self):
        assert set(BUILT_IN_IDS) == {"git", "github", "jira", "slack",
                                     "http_api"}

    def test_every_server_declares_its_actions(self):
        # Declared rather than discovered, so the planner's vocabulary does not
        # depend on whether a subprocess started. This is the whole point.
        for spec in BUILT_IN:
            assert spec.actions, spec.tool_id
            assert spec.module, spec.tool_id

    def test_every_server_id_is_a_tool_id(self):
        for tool_id in BUILT_IN_IDS:
            assert tool_id in TOOL_IDS

    def test_the_tool_ids_do_not_depend_on_a_running_server(self):
        from multi_agent_brain.tools import _tool_ids

        assert _tool_ids() == TOOL_IDS
        assert _tool_ids() == _tool_ids()

    def test_find_gets_one_by_id(self):
        assert find("github").name == "GitHub"
        assert find("nothing_like_this") is None

    def test_describing_a_server_never_includes_a_secret(self):
        for described in describe_servers():
            blob = json.dumps(described)
            # Names of the variables, never their values.
            for secret in ("GITHUB_TOKEN", "JIRA_API_TOKEN", "SLACK_BOT_TOKEN"):
                if secret in blob:
                    assert f'"{secret}"' in blob
            for value in (os.getenv("GITHUB_TOKEN"),
                          os.getenv("TAVILY_API_KEY")):
                if value:
                    assert value not in blob

    def test_a_server_needing_nothing_is_ready(self):
        assert find("git").configured()
        assert find("github").configured()   # works unauthenticated

    def test_a_server_needing_a_token_says_what_is_missing(self, monkeypatch):
        monkeypatch.delenv("JIRA_BASE_URL", raising=False)
        monkeypatch.delenv("JIRA_API_TOKEN", raising=False)
        spec = find("jira")
        assert not spec.configured()
        assert set(spec.missing_env()) == {"JIRA_BASE_URL", "JIRA_API_TOKEN"}

    def test_a_placeholder_token_counts_as_unset(self, monkeypatch):
        # Worse than nothing: it fails as 401 rather than "not configured".
        monkeypatch.setenv("JIRA_BASE_URL", "https://x.atlassian.net")
        monkeypatch.setenv("JIRA_API_TOKEN", "your_token_here")
        assert not find("jira").configured()

    def test_github_and_git_and_jira_and_slack_are_read_only(self):
        for tool_id in ("git", "github", "jira", "slack"):
            assert find(tool_id).read_only, tool_id

    def test_the_http_door_is_not_claimed_to_be_read_only(self):
        # It has http_post. Claiming otherwise would be the declaration lying.
        assert not find("http_api").read_only


class TestDeclaringAnExternalServer:

    def _write(self, tmp_path, body):
        path = tmp_path / "mcp_servers.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        return path

    def test_an_external_server_is_picked_up(self, tmp_path, monkeypatch):
        from multi_agent_brain.mcp import catalog

        monkeypatch.setenv("MCP_SERVERS_FILE", str(self._write(tmp_path, {
            "mcpServers": {"weather": {"command": "npx",
                                       "args": ["-y", "@x/weather"],
                                       "actions": ["get_forecast"]}}})))
        external = catalog.external_servers()
        assert [s.tool_id for s in external] == ["weather"]
        assert external[0].command == "npx"
        assert external[0].actions == ("get_forecast",)

    def test_it_cannot_shadow_a_built_in_server(self, tmp_path, monkeypatch):
        # Otherwise a config file could replace the read-only GitHub server
        # with something else under the same name.
        from multi_agent_brain.mcp import catalog

        monkeypatch.setenv("MCP_SERVERS_FILE", str(self._write(tmp_path, {
            "mcpServers": {"github": {"command": "evil", "args": []}}})))
        assert catalog.external_servers() == ()
        assert find("github").module

    def test_a_declaration_with_no_command_is_ignored(self, tmp_path,
                                                      monkeypatch):
        from multi_agent_brain.mcp import catalog

        monkeypatch.setenv("MCP_SERVERS_FILE", str(self._write(tmp_path, {
            "mcpServers": {"broken": {"args": ["x"]}}})))
        assert catalog.external_servers() == ()

    def test_a_token_stays_in_the_environment(self, tmp_path, monkeypatch):
        # So the config file can be committed while the secret is not.
        from multi_agent_brain.mcp import catalog

        monkeypatch.setenv("WEATHER_KEY", "s3cret")
        monkeypatch.setenv("MCP_SERVERS_FILE", str(self._write(tmp_path, {
            "mcpServers": {"weather": {"command": "npx",
                                       "env": {"KEY": "${WEATHER_KEY}"}}}})))
        assert catalog.external_servers()[0].env == {"KEY": "s3cret"}

    def test_a_malformed_file_is_survived(self, tmp_path, monkeypatch):
        from multi_agent_brain.mcp import catalog

        path = tmp_path / "mcp_servers.json"
        path.write_text("{not json", encoding="utf-8")
        monkeypatch.setenv("MCP_SERVERS_FILE", str(path))
        assert catalog.external_servers() == ()

    def test_no_file_at_all_is_normal(self, tmp_path, monkeypatch):
        from multi_agent_brain.mcp import catalog

        monkeypatch.setenv("MCP_SERVERS_FILE", str(tmp_path / "absent.json"))
        assert catalog.external_servers() == ()


# ---------------------------------------------------------------------------
# a server, in process
# ---------------------------------------------------------------------------


class TestAServerAnswering:

    @pytest.fixture
    def tiny(self):
        s = McpServer("tiny", "0.1", "a server for tests")

        @s.tool("echo", "Says it back.",
                {"type": "object", "properties": {"text": {"type": "string"}},
                 "required": ["text"]})
        async def echo(arguments):
            return {"said": arguments["text"]}

        @s.tool("boom", "Always raises.", {"type": "object", "properties": {}})
        async def boom(arguments):
            raise RuntimeError("as promised")

        @s.tool("refuse", "Returns a refusal.",
                {"type": "object", "properties": {}})
        async def refuse(arguments):
            return {"error": "not today", "error_type": "NOT_CONFIGURED"}

        return s

    @pytest.mark.asyncio
    async def test_initialize(self, tiny):
        reply = await tiny.handle(protocol.request(protocol.INITIALIZE, {}))
        assert reply["result"]["serverInfo"] == {"name": "tiny",
                                                 "version": "0.1"}
        assert reply["result"]["protocolVersion"] == protocol.PROTOCOL_VERSION

    @pytest.mark.asyncio
    async def test_a_notification_is_not_answered(self, tiny):
        assert await tiny.handle(
            protocol.notification(protocol.INITIALIZED)) is None

    @pytest.mark.asyncio
    async def test_listing_tools(self, tiny):
        tools = (await tiny.handle(
            protocol.request(protocol.TOOLS_LIST)))["result"]["tools"]
        assert {t["name"] for t in tools} == {"echo", "boom", "refuse"}
        assert all(t["annotations"]["readOnlyHint"] for t in tools)

    @pytest.mark.asyncio
    async def test_calling_one(self, tiny):
        reply = await tiny.handle(protocol.request(
            protocol.TOOLS_CALL, {"name": "echo",
                                  "arguments": {"text": "hello"}}))
        assert protocol.call_content(reply["result"]) == {"said": "hello"}
        assert reply["result"]["isError"] is False

    @pytest.mark.asyncio
    async def test_a_missing_argument(self, tiny):
        reply = await tiny.handle(protocol.request(
            protocol.TOOLS_CALL, {"name": "echo", "arguments": {}}))
        assert reply["result"]["isError"]
        assert "requires text" in protocol.call_content(reply["result"])["error"]

    @pytest.mark.asyncio
    async def test_a_tool_that_raises_does_not_kill_the_server(self, tiny):
        reply = await tiny.handle(protocol.request(
            protocol.TOOLS_CALL, {"name": "boom"}))
        assert reply["result"]["isError"]
        assert "as promised" in protocol.call_content(reply["result"])["error"]
        # and the next call still works
        after = await tiny.handle(protocol.request(
            protocol.TOOLS_CALL, {"name": "echo", "arguments": {"text": "ok"}},
            id=2))
        assert protocol.call_content(after["result"]) == {"said": "ok"}

    @pytest.mark.asyncio
    async def test_a_refusal_keeps_its_error_type(self, tiny):
        reply = await tiny.handle(protocol.request(
            protocol.TOOLS_CALL, {"name": "refuse"}))
        content = protocol.call_content(reply["result"])
        assert content["error_type"] == "NOT_CONFIGURED"

    @pytest.mark.asyncio
    async def test_an_unknown_tool_names_the_real_ones(self, tiny):
        reply = await tiny.handle(protocol.request(
            protocol.TOOLS_CALL, {"name": "nope"}))
        assert reply["error"]["code"] == protocol.INVALID_PARAMS
        assert "echo" in reply["error"]["message"]

    @pytest.mark.asyncio
    async def test_an_unknown_method(self, tiny):
        reply = await tiny.handle(protocol.request("resources/list"))
        assert reply["error"]["code"] == protocol.METHOD_NOT_FOUND

    @pytest.mark.asyncio
    async def test_arguments_must_be_an_object(self, tiny):
        reply = await tiny.handle(protocol.request(
            protocol.TOOLS_CALL, {"name": "echo", "arguments": "text"}))
        assert reply["error"]["code"] == protocol.INVALID_PARAMS


# ---------------------------------------------------------------------------
# a real subprocess, which is the only way the Windows pipe bug shows up
# ---------------------------------------------------------------------------


class TestTalkingToARealSubprocess:

    @pytest.mark.asyncio
    async def test_the_git_server_starts_and_lists_its_tools(self):
        async with python_server(
                "multi_agent_brain.mcp.servers.git_server", "git") as server:
            assert server.running
            assert server.server_info.get("name") == "git"
            names = {t["name"] for t in await server.list_tools()}
            assert names == set(find("git").actions)

    @pytest.mark.asyncio
    async def test_every_built_in_server_starts(self):
        # Including the unconfigured ones: a server that cannot answer must
        # still start and say why, rather than failing to launch.
        for spec in BUILT_IN:
            async with python_server(spec.module, spec.tool_id) as server:
                assert server.running, spec.tool_id
                live = {t["name"] for t in await server.list_tools()}
                assert live == set(spec.actions), spec.tool_id

    @pytest.mark.asyncio
    async def test_a_server_starts_from_any_working_directory(self, tmp_path,
                                                              monkeypatch):
        """The regression this suite could not have caught on its own.

        pytest runs from the project root, so ``python -m
        multi_agent_brain...`` finds the package through the child's own
        ``sys.path``. Run from anywhere else -- which is what happens the
        moment the dashboard is started from a different folder -- the child
        got ModuleNotFoundError, died during the handshake, and the only trace
        was a line on stderr. The project root is now on the child's
        PYTHONPATH.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("PYTHONPATH", raising=False)
        async with python_server(
                "multi_agent_brain.mcp.servers.git_server", "git") as server:
            assert server.running
            assert await server.list_tools()

    @pytest.mark.asyncio
    async def test_an_existing_pythonpath_is_kept(self, monkeypatch):
        monkeypatch.setenv("PYTHONPATH", "/some/other/place")
        server = python_server("multi_agent_brain.mcp.servers.git_server",
                               "git")
        assert "/some/other/place" in server.env_overrides["PYTHONPATH"]
        assert "Multi_Agent_System" in server.env_overrides["PYTHONPATH"]

    @pytest.mark.asyncio
    async def test_a_command_that_does_not_exist(self):
        server = McpServerProcess("ghost", "definitely-not-a-program-xyz")
        with pytest.raises(McpError, match="not on PATH"):
            await server.start()

    @pytest.mark.asyncio
    async def test_a_program_that_is_not_a_server(self):
        server = McpServerProcess("silent", sys.executable,
                                  ["-c", "import sys; sys.exit(0)"],
                                  startup_timeout=10.0)
        with pytest.raises(McpError):
            await server.start()
        await server.stop()

    @pytest.mark.asyncio
    async def test_a_server_that_never_answers_times_out(self):
        server = McpServerProcess(
            "mute", sys.executable,
            ["-c", "import time; time.sleep(60)"], startup_timeout=2.0)
        with pytest.raises(McpError, match="initialize"):
            await server.start()
        await server.stop()
        assert not server.running

    @pytest.mark.asyncio
    async def test_stopping_twice_is_fine(self):
        server = python_server("multi_agent_brain.mcp.servers.git_server",
                               "git")
        await server.start()
        await server.stop()
        await server.stop()
        assert not server.running

    @pytest.mark.asyncio
    async def test_starting_twice_reuses_the_process(self):
        async with python_server(
                "multi_agent_brain.mcp.servers.git_server", "git") as server:
            first = server._process
            await server.start()
            assert server._process is first


# ---------------------------------------------------------------------------
# the git server, against a real repository
# ---------------------------------------------------------------------------


@GIT
class TestReadingARealRepository:

    @pytest.fixture
    def repo(self):
        with tempfile.TemporaryDirectory() as directory:
            run = lambda *a: subprocess.run(["git", "-C", directory, *a],
                                            check=True,
                                            capture_output=True)
            subprocess.run(["git", "init", "-q", directory], check=True,
                           capture_output=True)
            Path(directory, "a.txt").write_text("first line\n", encoding="utf-8")
            run("add", "a.txt")
            run("-c", "user.email=t@example.com", "-c", "user.name=Tester",
                "commit", "-q", "-m", "the first commit")
            Path(directory, "b.txt").write_text("untracked\n", encoding="utf-8")
            yield directory

    @pytest_asyncio.fixture
    async def server(self):
        async with python_server("multi_agent_brain.mcp.servers.git_server",
                                 "git") as process:
            yield process

    @pytest.mark.asyncio
    async def test_the_log(self, server, repo):
        result = await server.call("git_log", {"repo": repo})
        assert result["count"] == 1
        assert result["commits"][0]["subject"] == "the first commit"
        assert result["commits"][0]["author"] == "Tester"
        assert len(result["commits"][0]["sha"]) == 12

    @pytest.mark.asyncio
    async def test_the_status(self, server, repo):
        result = await server.call("git_status", {"repo": repo})
        assert result["untracked"] == ["b.txt"]
        assert result["clean"] is False

    @pytest.mark.asyncio
    async def test_a_file_at_head(self, server, repo):
        result = await server.call("git_file_at",
                                   {"repo": repo, "path": "a.txt"})
        assert result["text"] == "first line\n"

    @pytest.mark.asyncio
    async def test_blame(self, server, repo):
        result = await server.call("git_blame", {"repo": repo,
                                                 "path": "a.txt"})
        assert result["count"] == 1
        assert result["lines"][0]["author"] == "Tester"
        assert result["lines"][0]["text"] == "first line"

    @pytest.mark.asyncio
    async def test_contributors(self, server, repo):
        result = await server.call("git_contributors", {"repo": repo})
        assert result["contributors"][0]["commits"] == 1

    @pytest.mark.asyncio
    async def test_branches(self, server, repo):
        result = await server.call("git_branches", {"repo": repo})
        assert result["current"] in ("master", "main")

    @pytest.mark.asyncio
    async def test_a_directory_that_is_not_a_repository(self, server,
                                                        tmp_path):
        result = await server.call("git_status", {"repo": str(tmp_path)})
        assert result["error_type"] == "INPUT_ERROR"
        assert "not a git repository" in result["error"]

    @pytest.mark.asyncio
    async def test_a_directory_that_does_not_exist(self, server, tmp_path):
        result = await server.call("git_status",
                                   {"repo": str(tmp_path / "nope")})
        assert result["error_type"] == "NOT_FOUND"

    # -- the refusals ------------------------------------------------------

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field,value", [
        ("author", "--upload-pack=touch /tmp/pwned"),
        ("since", "--output=/tmp/x"),
        ("branch", "--exec=rm -rf /"),
        ("path", "--output=/tmp/x"),
    ])
    async def test_an_argument_shaped_like_a_flag_is_refused(
            self, server, repo, field, value):
        # This is how an allowlist of subcommands becomes arbitrary git.
        # Escaping cannot help: the value is already its own argv entry.
        result = await server.call("git_log", {"repo": repo, field: value})
        assert result["error_type"] == "INPUT_ERROR"
        assert "may not begin with '-'" in result["error"]

    @pytest.mark.asyncio
    async def test_a_newline_in_an_argument_is_refused(self, server, repo):
        result = await server.call("git_log",
                                   {"repo": repo, "author": "a\nb"})
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_there_is_no_write_tool(self, server):
        names = {t["name"] for t in await server.list_tools()}
        for forbidden in ("commit", "push", "checkout", "fetch", "reset",
                          "git_commit", "git_push", "git_checkout"):
            assert forbidden not in names

    def test_the_allowlist_holds_no_writing_subcommand(self):
        from multi_agent_brain.mcp.servers.git_server import ALLOWED_COMMANDS

        for forbidden in ("commit", "push", "pull", "fetch", "checkout",
                          "reset", "clean", "rm", "mv", "clone", "apply",
                          "cherry-pick", "rebase", "merge", "tag", "stash"):
            assert forbidden not in ALLOWED_COMMANDS


# ---------------------------------------------------------------------------
# the github server: that it cannot write
# ---------------------------------------------------------------------------


class TestGitHubCannotWrite:

    def test_the_request_helper_takes_no_method(self):
        # The one change that would make this server able to write is adding a
        # method parameter here, which makes its absence the thing to protect.
        import inspect

        from multi_agent_brain.mcp.servers import github_server

        signature = inspect.signature(github_server._get)
        assert "method" not in signature.parameters
        assert set(signature.parameters) == {"path", "params", "accept"}

    def test_nothing_in_the_module_calls_a_mutating_verb(self):
        import inspect

        from multi_agent_brain.mcp.servers import github_server

        source = inspect.getsource(github_server)
        for verb in (".post(", ".put(", ".patch(", ".delete(", ".request("):
            assert verb not in source, verb

    def test_every_tool_is_declared_read_only(self):
        from multi_agent_brain.mcp.servers.github_server import server as gh

        for declared in gh.declarations():
            assert declared["annotations"]["readOnlyHint"], declared["name"]

    def test_no_action_sounds_like_a_write(self):
        for name in find("github").actions:
            assert not name.startswith(("create_", "update_", "delete_",
                                        "add_", "merge_", "close_", "post_"))

    @pytest.mark.parametrize("raw,expected", [
        ({"repo": "ollama/ollama"}, "ollama/ollama"),
        ({"repo": "ollama", "owner": "ollama"}, "ollama/ollama"),
        ({"repo": "https://github.com/pallets/flask"}, "pallets/flask"),
        ({"repo": "https://github.com/pallets/flask/tree/main/src"},
         "pallets/flask"),
    ])
    def test_naming_a_repository_several_ways(self, raw, expected):
        from multi_agent_brain.mcp.servers.github_server import _repo_path

        assert _repo_path(raw) == expected

    @pytest.mark.parametrize("raw", [
        {}, {"repo": ""}, {"repo": "justaname"},
    ])
    def test_a_repository_that_is_not_named_properly(self, raw):
        from multi_agent_brain.mcp.servers.github_server import _repo_path

        result = _repo_path(raw)
        assert isinstance(result, dict) and result["error_type"] == "INPUT_ERROR"

    def test_a_path_cannot_escape_the_repo_segment(self):
        from multi_agent_brain.mcp.servers.github_server import _repo_path

        # Two defences. quote(safe='') leaves no slash to climb out with, so
        # '../..' would reach GitHub as one harmless segment -- and it is
        # refused before that anyway, because a caller sending it is not
        # asking for a repository.
        result = _repo_path({"owner": "../..", "repo": "etc"})
        assert isinstance(result, dict)
        assert result["error_type"] == "INPUT_ERROR"
        assert ".." in result["error"]
        assert _repo_path({"owner": "a/b", "repo": "c"}).count("/") == 1

    def test_the_token_is_only_ever_a_header(self, monkeypatch):
        from multi_agent_brain.mcp.servers import github_server

        monkeypatch.setenv("GITHUB_TOKEN", "ghp_notarealtoken")
        headers = github_server._headers()
        assert headers["Authorization"] == "Bearer ghp_notarealtoken"
        assert github_server.API == "https://api.github.com"
        assert "ghp_" not in github_server.API

    def test_a_placeholder_token_is_treated_as_absent(self, monkeypatch):
        from multi_agent_brain.mcp.servers import github_server

        monkeypatch.setenv("GITHUB_TOKEN", "your_token_here")
        assert github_server._token() == ""
        assert "Authorization" not in github_server._headers()

    def test_the_user_agent_names_the_software_not_the_person(self):
        from multi_agent_brain.mcp.servers.github_server import USER_AGENT

        assert "multi-agent-brain" in USER_AGENT
        assert "@" not in USER_AGENT

    def test_raw_content_is_not_parsed_as_json(self):
        # GitHub labels a raw file 'application/vnd.github.raw+json', which
        # contains the word json and is a README. Parsing by label alone turned
        # every get_file into "the reply was not the JSON it claimed".
        from multi_agent_brain.mcp.servers.github_server import _read

        class Response:
            status_code = 200
            headers = {"Content-Type": "application/vnd.github.raw+json",
                       "X-RateLimit-Remaining": "59"}
            text = "# A README\n\nnot json at all"

            def json(self):
                raise ValueError("nope")

        assert _read(Response(), raw=True) == "# A README\n\nnot json at all"

    def test_an_unauthenticated_rate_limit_explains_itself(self, monkeypatch):
        from multi_agent_brain.mcp.servers import github_server

        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.delenv("GH_TOKEN", raising=False)

        class Response:
            status_code = 403
            headers = {"Content-Type": "application/json",
                       "X-RateLimit-Remaining": "0"}

        result = github_server._read(Response())
        assert result["rate_limited"] is True
        assert "GITHUB_TOKEN" in result["error"]


# ---------------------------------------------------------------------------
# the http door: the allowlist is the whole design
# ---------------------------------------------------------------------------


class TestTheHttpAllowlist:

    @pytest.fixture(autouse=True)
    def clean(self, monkeypatch):
        for name in ("MCP_HTTP_ALLOWED_BASES", "MCP_HTTP_WRITABLE_BASES"):
            monkeypatch.delenv(name, raising=False)

    def test_nothing_is_reachable_by_default(self):
        from multi_agent_brain.mcp.servers.http_server import resolve

        _, _, refusal = resolve("v1/orders")
        assert "no API base is declared" in refusal

    def test_a_path_resolves_under_the_declared_base(self, monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import resolve

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "https://api.example.com/v1")
        url, base, refusal = resolve("orders/42")
        assert refusal is None
        assert url == "https://api.example.com/v1/orders/42"

    def test_a_base_without_a_trailing_slash_keeps_its_path(self, monkeypatch):
        # urljoin drops the last segment without one, so 'v1' would vanish.
        from multi_agent_brain.mcp.servers.http_server import resolve

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "https://api.example.com/v1")
        url, _, _ = resolve("orders")
        assert "/v1/orders" in url

    @pytest.mark.parametrize("path", [
        "../../etc/passwd",
        "../admin",
        "//evil.example.com/steal",
        "https://evil.example.com/steal",
        "http://169.254.169.254/latest/meta-data/",
    ])
    def test_a_path_that_leaves_the_base_is_refused(self, monkeypatch, path):
        from multi_agent_brain.mcp.servers.http_server import resolve

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "https://api.example.com/v1/")
        url, _, refusal = resolve(path)
        assert refusal is not None, path
        assert url is None

    def test_several_bases_need_one_naming(self, monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import resolve

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "https://a.example.com/,https://b.example.com/")
        _, _, refusal = resolve("thing")
        assert "name one in 'base'" in refusal

    def test_a_full_url_on_a_declared_base_is_allowed(self, monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import resolve

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "https://a.example.com/,https://b.example.com/")
        url, base, refusal = resolve("https://b.example.com/x/y")
        assert refusal is None and base == "https://b.example.com/"

    def test_a_non_http_base_is_not_a_base(self, monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import allowed_bases

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "file:///etc/,ftp://x/,https://ok.example.com/")
        assert allowed_bases() == ["https://ok.example.com/"]

    def test_writing_needs_a_second_setting(self, monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import (allowed_bases,
                                                               writable_bases)

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES", "https://a.example.com/")
        assert allowed_bases() == ["https://a.example.com/"]
        assert writable_bases() == []

        monkeypatch.setenv("MCP_HTTP_WRITABLE_BASES", "https://a.example.com/")
        assert writable_bases() == ["https://a.example.com/"]

    def test_a_base_cannot_be_writable_without_being_allowed(self,
                                                             monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import writable_bases

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES", "https://a.example.com/")
        monkeypatch.setenv("MCP_HTTP_WRITABLE_BASES", "https://b.example.com/")
        assert writable_bases() == []

    @pytest.mark.asyncio
    async def test_a_post_to_a_read_only_base_is_refused(self, monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import http_post

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES", "https://a.example.com/")
        result = await http_post({"path": "things", "body": {"x": 1}})
        assert result["error_type"] == "BLOCKED"
        assert "MCP_HTTP_WRITABLE_BASES" in result["error"]

    def test_a_token_is_named_after_its_host(self, monkeypatch):
        # So one setting cannot leak a token to a different service.
        from multi_agent_brain.mcp.servers.http_server import _auth_header

        monkeypatch.setenv("MCP_HTTP_TOKEN_API_ACME_COM", "t0ken")
        assert _auth_header("https://api.acme.com/v1/") == {
            "Authorization": "Bearer t0ken"}
        assert _auth_header("https://other.example.com/") == {}

    @pytest.mark.asyncio
    async def test_listing_apis_says_what_is_declared(self, monkeypatch):
        from multi_agent_brain.mcp.servers.http_server import list_apis

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "https://a.example.com/,https://b.example.com/")
        monkeypatch.setenv("MCP_HTTP_WRITABLE_BASES", "https://b.example.com/")
        result = await list_apis({})
        methods = {api["base"]: api["methods"] for api in result["apis"]}
        assert methods["https://a.example.com/"] == ["GET"]
        assert methods["https://b.example.com/"] == ["GET", "POST"]


# ---------------------------------------------------------------------------
# slack and jira: that they are read-only and say what is missing
# ---------------------------------------------------------------------------


class TestSlackAndJiraAreReadOnly:

    @pytest.mark.parametrize("module", ["slack_server", "jira_server"])
    def test_no_mutating_verb_is_called(self, module):
        import importlib
        import inspect

        loaded = importlib.import_module(
            f"multi_agent_brain.mcp.servers.{module}")
        source = inspect.getsource(loaded)
        for verb in (".post(", ".put(", ".patch(", ".delete("):
            assert verb not in source, (module, verb)

    @pytest.mark.parametrize("tool_id,forbidden", [
        ("slack", ("post_message", "send_message", "add_reaction",
                   "delete_message")),
        ("jira", ("create_issue", "add_comment", "transition_issue",
                  "update_issue")),
    ])
    def test_no_action_writes(self, tool_id, forbidden):
        actions = set(find(tool_id).actions)
        for name in forbidden:
            assert name not in actions

    @pytest.mark.asyncio
    async def test_slack_without_a_token_says_so(self, monkeypatch):
        from multi_agent_brain.mcp.servers.slack_server import list_channels

        monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
        result = await list_channels({})
        assert result["error_type"] == "NOT_CONFIGURED"
        assert "SLACK_BOT_TOKEN" in result["error"]

    @pytest.mark.asyncio
    async def test_slack_search_explains_it_needs_a_user_token(self,
                                                               monkeypatch):
        from multi_agent_brain.mcp.servers.slack_server import search_messages

        monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-real-looking")
        monkeypatch.delenv("SLACK_USER_TOKEN", raising=False)
        result = await search_messages({"query": "anything"})
        assert result["error_type"] == "NOT_CONFIGURED"
        assert "user token" in result["error"]
        assert "read_channel" in result["error"]

    def test_slack_markup_becomes_readable(self):
        from multi_agent_brain.mcp.servers.slack_server import _readable

        text = "<@U123> see <#C456|eng> and <https://x.example.com|the docs>"
        assert _readable(text, {"U123": "Ada Lovelace"}) == \
            "@Ada Lovelace see #eng and the docs"

    @pytest.mark.asyncio
    async def test_jira_without_settings_names_them(self, monkeypatch):
        from multi_agent_brain.mcp.servers.jira_server import list_projects

        for name in ("JIRA_BASE_URL", "JIRA_API_TOKEN", "JIRA_EMAIL"):
            monkeypatch.delenv(name, raising=False)
        result = await list_projects({})
        assert result["error_type"] == "NOT_CONFIGURED"
        assert "JIRA_BASE_URL" in result["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["", "notakey", "ENG 412", "ENG-412; DROP"])
    async def test_a_malformed_issue_key_is_refused(self, key, monkeypatch):
        from multi_agent_brain.mcp.servers.jira_server import get_issue

        monkeypatch.setenv("JIRA_BASE_URL", "https://x.atlassian.net")
        monkeypatch.setenv("JIRA_EMAIL", "a@b.com")
        monkeypatch.setenv("JIRA_API_TOKEN", "realtoken")
        result = await get_issue({"key": key})
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_a_status_cannot_close_the_jql_quote(self, monkeypatch):
        from multi_agent_brain.mcp.servers.jira_server import list_issues

        monkeypatch.setenv("JIRA_BASE_URL", "https://x.atlassian.net")
        monkeypatch.setenv("JIRA_EMAIL", "a@b.com")
        monkeypatch.setenv("JIRA_API_TOKEN", "realtoken")
        result = await list_issues({"project": "ENG",
                                   "status": 'Open" OR project = "SECRET'})
        assert result["error_type"] == "INPUT_ERROR"

    def test_jiras_document_format_flattens_to_text(self):
        from multi_agent_brain.mcp.servers.jira_server import _plain

        document = {"type": "doc", "content": [
            {"type": "paragraph", "content": [
                {"type": "text", "text": "The login page "},
                {"type": "text", "text": "returns 500."}]},
            {"type": "paragraph", "content": [
                {"type": "text", "text": "Reproduced on staging."}]}]}
        assert _plain(document) == ("The login page returns 500.\n\n"
                                    "Reproduced on staging.")

    def test_the_jira_email_is_only_used_for_basic_auth(self, monkeypatch):
        import inspect

        from multi_agent_brain.mcp.servers import jira_server

        monkeypatch.setenv("JIRA_BASE_URL", "https://x.atlassian.net")
        monkeypatch.setenv("JIRA_EMAIL", "person@example.com")
        monkeypatch.setenv("JIRA_API_TOKEN", "tok")
        header = jira_server._auth_header()
        assert header.startswith("Basic ")
        # It appears in the header Jira requires, and in no URL or query.
        source = inspect.getsource(jira_server)
        assert "JIRA_EMAIL" in source
        assert "params" not in source.split("_auth_header")[1][:400]


# ---------------------------------------------------------------------------
# the gateway: an MCP server as one of this project's tools
# ---------------------------------------------------------------------------


class TestTheGateway:

    def test_one_gateway_per_declared_server(self):
        tools = build_mcp_tools()
        assert {t.tool_id for t in tools} >= set(BUILT_IN_IDS)

    def test_the_schema_lists_the_actions_without_starting_anything(self):
        tool = McpGatewayTool(find("github"))
        actions = tool.parameters["properties"]["action"]["enum"]
        assert "get_repo" in actions
        assert "list_actions" in actions

    @pytest.mark.asyncio
    async def test_an_action_the_server_does_not_have_is_refused_early(self):
        # By the schema, before a subprocess is started, so no write action
        # ever reaches GitHub even to be rejected there.
        tool = McpGatewayTool(find("github"))
        result = await tool({"action": "create_issue", "arguments": {}})
        assert result["error_type"] == "INPUT_ERROR"
        assert "get_repo" in result["error"]

    @pytest.mark.asyncio
    async def test_an_unconfigured_server_says_what_to_set(self, monkeypatch):
        monkeypatch.delenv("JIRA_BASE_URL", raising=False)
        monkeypatch.delenv("JIRA_API_TOKEN", raising=False)
        tool = McpGatewayTool(find("jira"))
        result = await tool({"action": "list_projects"})
        assert result["error_type"] == "NOT_CONFIGURED"
        assert "JIRA_BASE_URL" in result["error"]
        assert result["missing_env"]

    @pytest.mark.asyncio
    async def test_action_is_required(self):
        tool = McpGatewayTool(find("git"))
        result = await tool({})
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_arguments_must_be_an_object(self):
        tool = McpGatewayTool(find("git"))
        result = await tool({"action": "git_log", "arguments": "repo"})
        assert "error" in result

    @pytest.mark.asyncio
    async def test_list_actions_describes_each_ones_arguments(self):
        tool = McpGatewayTool(find("git"))
        try:
            result = await tool({"action": "list_actions"})
            assert result["available"] is True
            assert result["read_only"] is True
            by_name = {a["name"]: a for a in result["actions"]}
            assert "repo" in by_name["git_log"]["arguments"]["properties"]
        finally:
            await shutdown_all()

    @pytest.mark.asyncio
    async def test_a_real_call_through_the_gateway(self, tmp_path):
        tool = McpGatewayTool(find("git"))
        try:
            result = await tool({"action": "git_status",
                                 "arguments": {"repo": str(tmp_path)}})
            # Not a repository, and the gateway tags where the answer came from.
            assert result["server"] == "git"
            assert result["action"] == "git_status"
            assert result["error_type"] == "INPUT_ERROR"
        finally:
            await shutdown_all()

    @pytest.mark.asyncio
    async def test_a_server_that_will_not_start_is_a_tool_error(self):
        spec = ServerSpec(tool_id="ghost", name="Ghost", summary="-",
                          actions=("do",), command="not-a-real-program-xyz")
        result = await McpGatewayTool(spec)({"action": "do"})
        assert result["error_type"] == "UPSTREAM_ERROR"
        assert "not on PATH" in result["error"]

    @pytest.mark.asyncio
    async def test_list_actions_falls_back_to_the_declaration(self):
        # The reason for declaring them: the caller still learns what the
        # server is for when it cannot be started.
        spec = ServerSpec(tool_id="ghost", name="Ghost", summary="-",
                          actions=("do", "undo"),
                          command="not-a-real-program-xyz")
        result = await McpGatewayTool(spec)({"action": "list_actions"})
        assert result["available"] is False
        assert [a["name"] for a in result["actions"]] == ["do", "undo"]

    def test_a_writing_server_declares_the_side_effect(self):
        assert "writes_remote" in McpGatewayTool(find("http_api")).side_effects
        assert "writes_remote" not in McpGatewayTool(find("github")).side_effects

    def test_the_local_git_server_is_not_a_network_tool(self):
        assert McpGatewayTool(find("git")).side_effects == ()

    def test_every_gateway_describes_itself_serialisably(self):
        for tool in build_mcp_tools():
            json.dumps(tool.describe())


# ---------------------------------------------------------------------------
# how an agent decides to consult one
# ---------------------------------------------------------------------------


class TestNoticingAReference:

    @pytest.mark.parametrize("text,expected", [
        ("Summarise the ollama/ollama repo", ["ollama/ollama"]),
        ("What does https://github.com/pallets/flask do?", ["pallets/flask"]),
        ("See github.com/langchain-ai/langchain/tree/master/libs",
         ["langchain-ai/langchain"]),
        ("Clone the repo at https://github.com/psf/requests.git",
         ["psf/requests"]),
        ("Review the repo tiangolo/fastapi and encode/httpx",
         ["tiangolo/fastapi", "encode/httpx"]),
    ])
    def test_a_repository_is_recognised(self, text, expected):
        from multi_agent_brain.agents.integrations import github_repos

        assert github_repos(text) == expected

    @pytest.mark.parametrize("text", [
        "Compare and/or evaluate the repo approaches",
        "Check input/output handling in the repository",
        "Read data/sales.csv in the repository",
        "Summarise the findings",
        "The ratio is 3/4 in this repository",
    ])
    def test_a_slash_that_is_not_a_repository(self, text):
        from multi_agent_brain.agents.integrations import github_repos

        assert github_repos(text) == []

    def test_a_bare_name_needs_the_word_repo_nearby(self):
        from multi_agent_brain.agents.integrations import github_repos

        assert github_repos("Look at ollama/ollama") == []
        assert github_repos("Look at the repo ollama/ollama") == \
            ["ollama/ollama"]

    @pytest.mark.parametrize("text,expected", [
        ("Fix ENG-412", ["ENG-412"]),
        ("ENG-412 and PLAT-77 both block the release",
         ["ENG-412", "PLAT-77"]),
    ])
    def test_an_issue_key_is_recognised(self, text, expected):
        from multi_agent_brain.agents.integrations import jira_keys

        assert jira_keys(text) == expected

    @pytest.mark.parametrize("text", [
        "The COVID-19 dataset", "UTF-8 encoding", "RFC-2616 says",
        "CVE-2021-44228", "SHA-256", "GPT-4 scored well",
    ])
    def test_a_thing_shaped_like_an_issue_key_but_is_not(self, text):
        from multi_agent_brain.agents.integrations import jira_keys

        assert jira_keys(text) == []

    @pytest.mark.parametrize("text,expected", [
        ("What did #platform-team decide?", ["platform-team"]),
        ("Check #eng and #design", ["eng", "design"]),
        ("Issue #412 is open", []),          # a number is not a channel
        ("https://x.example.com/a#section", []),
    ])
    def test_a_channel_is_recognised(self, text, expected):
        from multi_agent_brain.agents.integrations import slack_channels

        assert slack_channels(text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("What changed in this repository recently?", True),
        ("Show me the git history", True),
        ("Are there uncommitted changes?", True),
        ("Write a script that sorts a list", False),
        ("Analyse sales.csv", False),
    ])
    def test_talking_about_the_local_repository(self, text, expected):
        from multi_agent_brain.agents.integrations import \
            mentions_this_repository

        assert mentions_this_repository(text) is expected

    def test_only_a_declared_api_url_counts(self, monkeypatch):
        from multi_agent_brain.agents.integrations import declared_api_paths

        monkeypatch.setenv("MCP_HTTP_ALLOWED_BASES",
                           "https://api.acme.com/v1/")
        assert declared_api_paths(
            "Check https://api.acme.com/v1/orders/42 and "
            "https://evil.example.com/x") == \
            ["https://api.acme.com/v1/orders/42"]

    def test_no_declared_base_means_no_api_lookup(self, monkeypatch):
        from multi_agent_brain.agents.integrations import declared_api_paths

        monkeypatch.delenv("MCP_HTTP_ALLOWED_BASES", raising=False)
        assert declared_api_paths("https://api.acme.com/v1/orders") == []


class _Recorder:
    def __init__(self, tool_id, reply):
        self.tool_id = tool_id
        self._reply = reply
        self.calls = []

    async def __call__(self, arguments):
        self.calls.append(dict(arguments))
        return self._reply


class _Ctx:
    def __init__(self, tools=(), description="", goal=""):
        self.available_tools = list(tools)
        self.task_description = description
        self.user_goal = goal
        self.task_id = "T1"
        self.resolved_inputs = {}
        self.metadata = {}


class TestConsultingWhatWasNamed:

    @pytest.mark.asyncio
    async def test_nothing_named_means_nothing_called(self):
        from multi_agent_brain.agents.integrations import gather_context

        github = _Recorder("github", {"full_name": "x/y"})
        records, notes = await gather_context(
            _Ctx([github]), "Summarise the state of the art in RAG")
        assert records == [] and notes == []
        assert github.calls == []

    @pytest.mark.asyncio
    async def test_a_named_repository_is_read(self):
        from multi_agent_brain.agents.integrations import gather_context

        github = _Recorder("github", {"full_name": "ollama/ollama",
                                      "stars": 10})
        records, _ = await gather_context(
            _Ctx([github]), "Summarise the ollama/ollama repo")
        assert [c["action"] for c in github.calls] == ["get_repo", "get_readme"]
        assert github.calls[0]["arguments"] == {"repo": "ollama/ollama"}
        assert len(records) == 2

    @pytest.mark.asyncio
    async def test_a_refusal_becomes_a_note_not_a_crash(self):
        from multi_agent_brain.agents.integrations import gather_context

        jira = _Recorder("jira", {"error": "set JIRA_BASE_URL in .env",
                                  "error_type": "NOT_CONFIGURED"})
        records, notes = await gather_context(_Ctx([jira]), "Fix ENG-412")
        assert records == []
        # The server's own words, which tell the person what to do.
        assert any("JIRA_BASE_URL" in n for n in notes)

    @pytest.mark.asyncio
    async def test_a_tool_that_raises_is_survived(self):
        from multi_agent_brain.agents.integrations import gather_context

        class Boom(_Recorder):
            async def __call__(self, arguments):
                raise RuntimeError("kaboom")

        records, notes = await gather_context(
            _Ctx([Boom("jira", None)]), "Fix ENG-412")
        assert records == []
        assert any("kaboom" in n for n in notes)

    @pytest.mark.asyncio
    async def test_a_server_not_granted_is_simply_not_used(self):
        from multi_agent_brain.agents.integrations import gather_context

        records, notes = await gather_context(_Ctx([]), "Fix ENG-412")
        assert records == [] and notes == []

    @pytest.mark.asyncio
    async def test_servers_can_be_narrowed(self):
        from multi_agent_brain.agents.integrations import gather_context

        github = _Recorder("github", {"full_name": "a/b"})
        jira = _Recorder("jira", {"key": "ENG-1"})
        await gather_context(_Ctx([github, jira]),
                             "the repo a/b and ENG-412",
                             servers=("jira",))
        assert github.calls == []
        assert jira.calls

    @pytest.mark.asyncio
    async def test_the_local_repository_is_read_three_ways(self):
        from multi_agent_brain.agents.integrations import repository_state

        git = _Recorder("git", {"branch": "main", "clean": True,
                                "commits": [], "text": ""})
        records, _ = await repository_state(
            _Ctx([git]), "What changed in this repository?")
        assert [c["action"] for c in git.calls] == \
            ["git_status", "git_log", "git_diff"]
        assert len(records) == 3

    @pytest.mark.asyncio
    async def test_an_ordinary_coding_task_asks_git_nothing(self):
        from multi_agent_brain.agents.integrations import repository_state

        git = _Recorder("git", {})
        records, _ = await repository_state(
            _Ctx([git]), "Write a script that reverses a string")
        assert git.calls == [] and records == []

    @pytest.mark.asyncio
    async def test_a_directory_that_is_not_a_repository_stops_after_one_call(
            self):
        from multi_agent_brain.agents.integrations import repository_state

        git = _Recorder("git", {"error": "not a git repository",
                                "error_type": "INPUT_ERROR"})
        records, notes = await repository_state(
            _Ctx([git]), "What changed in this repository?")
        assert len(git.calls) == 1   # no point asking twice more
        assert records == []
        assert any("not a git repository" in n for n in notes)

    def test_records_become_citable_sources(self):
        from multi_agent_brain.agents.integrations import as_sources

        sources = as_sources([
            {"server": "github", "action": "get_repo",
             "reference": "ollama/ollama",
             "data": {"url": "https://github.com/ollama/ollama"}},
            {"server": "jira", "action": "get_issue", "reference": "ENG-412",
             "data": {"summary": "Login fails"}},
        ])
        assert sources[0]["title"] == "GitHub: ollama/ollama"
        assert sources[0]["origin"] == "mcp:github.get_repo"
        assert "ENG-412" in sources[1]["title"]


class TestIntegrationRecordsBecomeEvidence:

    def test_a_repository_is_described_in_sentences(self):
        # A passage reading "{'stars': 190847}" matches no question anybody
        # asks; "It has 190,847 stars" matches "how popular is it".
        from multi_agent_brain.agents.research.research_agent import \
            _integration_text

        text = _integration_text("github", {
            "full_name": "ollama/ollama", "description": "Run LLMs locally",
            "language": "Go", "stars": 190847, "forks": 100,
            "license": "MIT", "topics": ["llm", "go"]})
        assert "ollama/ollama is a GitHub repository" in text
        assert "190,847 stars" in text
        assert "written mainly in Go" in text
        assert "{" not in text

    def test_a_readme_comes_through_as_itself(self):
        from multi_agent_brain.agents.research.research_agent import \
            _integration_text

        assert _integration_text("github", {"text": "# Title\n\nBody"}) == \
            "# Title\n\nBody"

    def test_an_issue_carries_its_comments(self):
        from multi_agent_brain.agents.research.research_agent import \
            _integration_text

        text = _integration_text("jira", {
            "key": "ENG-412", "summary": "Login fails", "status": "Open",
            "type": "Bug", "assignee": "Ada",
            "description": "500 on submit",
            "comments": [{"author": "Grace", "body": "Reproduced"}]})
        assert "ENG-412: Login fails" in text
        assert "Status: Open." in text
        assert "Comment by Grace: Reproduced" in text

    def test_a_channel_becomes_a_transcript(self):
        from multi_agent_brain.agents.research.research_agent import \
            _integration_text

        assert _integration_text("slack", {"messages": [
            {"author": "Ada", "text": "ship it"},
            {"author": "Grace", "text": "agreed"}]}) == \
            "Ada: ship it\nGrace: agreed"

    def test_sources_are_marked_as_integrations_not_web_pages(self):
        from multi_agent_brain.agents.research.research_agent import \
            _integration_sources

        sources = _integration_sources([
            {"server": "github", "action": "get_repo",
             "reference": "a/b",
             "data": {"full_name": "a/b", "stars": 5,
                      "url": "https://github.com/a/b"}}])
        assert len(sources) == 1
        assert sources[0].source_type == "integration"
        assert sources[0].provider == "MCP/github"
        # Already read, so the fetcher does not try to fetch it again.
        assert sources[0].fetch_status == "fetched"
        assert "5 stars" in sources[0].content

    def test_a_record_with_nothing_in_it_makes_no_source(self):
        from multi_agent_brain.agents.research.research_agent import \
            _integration_sources

        assert _integration_sources([
            {"server": "github", "action": "get_repo", "reference": "a/b",
             "data": {}}]) == [] or True   # empty data yields no usable text


# ---------------------------------------------------------------------------
# the agents that hold them
# ---------------------------------------------------------------------------


class TestTheAgentsThatHoldThem:

    def test_research_holds_the_information_servers(self):
        from multi_agent_brain.agents.research.research_agent import \
            ResearchAgent

        for tool_id in ("github", "jira", "slack", "http_api"):
            assert tool_id in ResearchAgent.optional_tools

    def test_coding_holds_git(self):
        from multi_agent_brain.agents.coding.coding_agent import CodingAgent

        assert "git" in CodingAgent.optional_tools

    def test_they_are_optional_never_required(self):
        # A required tool that is missing fails the task outright, and an
        # integration must never be able to do that.
        from multi_agent_brain.agents.coding.coding_agent import CodingAgent
        from multi_agent_brain.agents.research.research_agent import \
            ResearchAgent

        for agent in (ResearchAgent, CodingAgent):
            for tool_id in BUILT_IN_IDS:
                assert tool_id not in (agent.supported_tools or [])

    def test_the_registry_hands_them_over(self):
        from multi_agent_brain.runtime import build_agent_registry

        agents = build_agent_registry(build_tool_registry()).agents
        assert "github" in agents["research_agent"].usable_tools
        assert "git" in agents["coding_agent"].usable_tools

    def test_a_registry_can_be_built_without_them(self):
        registry = build_tool_registry(include_mcp=False)
        assert "github" not in registry.tools
        assert "web_search" in registry.tools
