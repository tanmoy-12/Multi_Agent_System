"""A read-only MCP server for Slack.

"What did the team decide about X" is a research question whose answer lives in
a channel, and a research agent that cannot read Slack answers it from the open
web instead, which is worse than saying it does not know.

**Reading only.** Listing channels, reading history, reading a thread, and
searching. There is no tool here that posts, reacts, edits or deletes. That is
a deliberate narrowing of what was asked for: posting to a channel is an
outward-facing action that reaches real colleagues, it cannot be taken back,
and an agent deciding on its own to send it is a different risk from an agent
reading what is already there. The write side is a small addition when it is
wanted -- gated behind an explicit confirmation -- and this server is built so
that adding it does not mean rewriting anything.

Needs ``SLACK_BOT_TOKEN`` (a ``xoxb-`` token) in ``.env``, with at least
``channels:read``, ``channels:history`` and ``users:read``. ``search:read``
additionally requires a user token, which Slack does not grant bots; the search
tool says so rather than failing as a scope error.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from ._server import McpServer, run

API = "https://slack.com/api"
TIMEOUT = 20.0
MAX_MESSAGES = 200
DEFAULT_MESSAGES = 50

server = McpServer(
    "slack",
    instructions=(
        "Read-only access to Slack: channels, message history, threads and "
        "search. No tool here posts, edits, reacts or deletes."
    ),
)


def _token(kind: str = "bot") -> str:
    name = "SLACK_USER_TOKEN" if kind == "user" else "SLACK_BOT_TOKEN"
    raw = (os.getenv(name) or "").strip()
    if raw.lower().startswith(("your_", "your-", "<", "xoxb-your", "replace",
                               "changeme", "todo")):
        return ""
    return raw


async def _call(method: str, params: Optional[Dict[str, Any]] = None,
                *, token_kind: str = "bot") -> Any:
    """One Slack Web API method. GET only; Slack accepts query parameters.

    Slack answers 200 with ``{"ok": false, "error": "..."}`` for failures, so
    the status code is nearly useless and ``ok`` is what matters.
    """
    token = _token(token_kind)
    if not token:
        name = "SLACK_USER_TOKEN" if token_kind == "user" else "SLACK_BOT_TOKEN"
        return {"error": f"{name} is not set in .env, so Slack cannot be "
                         f"reached", "error_type": "NOT_CONFIGURED"}
    try:
        import httpx
    except ImportError:  # pragma: no cover
        return {"error": "httpx is not installed", "error_type": "NOT_CONFIGURED"}

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            response = await client.get(
                f"{API}/{method}", params=params or {},
                headers={"Authorization": f"Bearer {token}",
                         "User-Agent": "multi-agent-brain/1.0"})
    except httpx.TimeoutException:
        return {"error": "Slack did not answer in time", "error_type": "TIMEOUT"}
    except httpx.HTTPError as exc:
        return {"error": f"could not reach Slack: {type(exc).__name__}",
                "error_type": "UPSTREAM_ERROR"}

    try:
        payload = response.json()
    except ValueError:
        return {"error": "Slack's reply was not JSON",
                "error_type": "UPSTREAM_ERROR"}

    if not payload.get("ok"):
        code = payload.get("error", "unknown")
        hints = {
            "missing_scope": "the token lacks a scope this call needs "
                             f"(needed: {payload.get('needed', '?')})",
            "not_in_channel": "the bot has not been invited to that channel",
            "channel_not_found": "no channel by that name or id",
            "invalid_auth": "the token is not valid",
            "account_inactive": "the token's account is deactivated",
            "ratelimited": "Slack is rate-limiting this token",
        }
        return {"error": f"Slack refused: {code}"
                         + (f" -- {hints[code]}" if code in hints else ""),
                "error_type": ("NOT_CONFIGURED" if code in
                               ("missing_scope", "invalid_auth",
                                "account_inactive")
                               else "UPSTREAM_ERROR"),
                "slack_error": code}
    return payload


def _failed(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get("error"))


def _count(arguments: Dict[str, Any]) -> int:
    try:
        value = int(arguments.get("limit") or DEFAULT_MESSAGES)
    except (TypeError, ValueError):
        value = DEFAULT_MESSAGES
    return max(1, min(value, MAX_MESSAGES))


_MENTION = re.compile(r"<@([UW][A-Z0-9]+)(?:\|([^>]*))?>")
_LINK = re.compile(r"<(https?://[^|>]+)(?:\|([^>]*))?>")
_CHANNEL = re.compile(r"<#(C[A-Z0-9]+)(?:\|([^>]*))?>")


def _readable(text: str, names: Dict[str, str]) -> str:
    """Slack's markup turned into something a model can read.

    ``<@U0123>`` is not a name, and a transcript full of them is a transcript
    in which nobody can tell who said what.
    """
    text = _MENTION.sub(
        lambda m: "@" + (m.group(2) or names.get(m.group(1)) or m.group(1)),
        text or "")
    text = _CHANNEL.sub(lambda m: "#" + (m.group(2) or m.group(1)), text)
    text = _LINK.sub(lambda m: m.group(2) or m.group(1), text)
    return text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")


async def _user_names(ids: List[str]) -> Dict[str, str]:
    """Display names for user ids, as far as the token can see them."""
    names: Dict[str, str] = {}
    for user_id in list(dict.fromkeys(i for i in ids if i))[:40]:
        info = await _call("users.info", {"user": user_id})
        if _failed(info):
            continue
        profile = (info.get("user") or {})
        names[user_id] = (profile.get("real_name")
                          or (profile.get("profile") or {}).get("display_name")
                          or profile.get("name") or user_id)
    return names


async def _resolve_channel(value: str) -> Any:
    """A channel id from an id or a ``#name``."""
    text = str(value or "").strip().lstrip("#")
    if not text:
        return {"error": "'channel' is required", "error_type": "INPUT_ERROR"}
    if re.fullmatch(r"[CGD][A-Z0-9]{5,}", text):
        return text

    cursor = ""
    for _ in range(10):  # at most 10 pages, so a huge workspace terminates
        params = {"limit": 1000, "exclude_archived": "true",
                  "types": "public_channel,private_channel"}
        if cursor:
            params["cursor"] = cursor
        page = await _call("conversations.list", params)
        if _failed(page):
            return page
        for channel in page.get("channels") or []:
            if channel.get("name") == text:
                return channel.get("id")
        cursor = ((page.get("response_metadata") or {}).get("next_cursor")
                  or "").strip()
        if not cursor:
            break
    return {"error": f"no channel called '{text}' is visible to this token",
            "error_type": "NOT_FOUND"}


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------


@server.tool("list_channels", "Channels this token can see.",
             {"type": "object",
              "properties": {
                  "include_private": {"type": "boolean",
                                      "description": "Include private channels "
                                                     "the bot is in."},
                  "limit": {"type": "integer",
                            "description": "Most channels to return."}}})
async def list_channels(arguments: Dict[str, Any]) -> Any:
    types = "public_channel"
    if arguments.get("include_private"):
        types += ",private_channel"
    page = await _call("conversations.list",
                       {"limit": min(int(arguments.get("limit") or 200), 1000),
                        "exclude_archived": "true", "types": types})
    if _failed(page):
        return page
    channels = [{"id": c.get("id"), "name": c.get("name"),
                 "is_private": c.get("is_private"),
                 "members": c.get("num_members"),
                 "topic": ((c.get("topic") or {}).get("value") or "")[:200],
                 "purpose": ((c.get("purpose") or {}).get("value") or "")[:200]}
                for c in (page.get("channels") or []) if isinstance(c, dict)]
    return {"count": len(channels), "channels": channels}


@server.tool("read_channel",
             "Recent messages in a channel, oldest first, with names resolved.",
             {"type": "object",
              "properties": {
                  "channel": {"type": "string",
                              "description": "Channel id or #name."},
                  "limit": {"type": "integer",
                            "description": f"1-{MAX_MESSAGES}, default "
                                           f"{DEFAULT_MESSAGES}."},
                  "oldest": {"type": "string",
                             "description": "Only messages after this Slack "
                                            "timestamp."}},
              "required": ["channel"]})
async def read_channel(arguments: Dict[str, Any]) -> Any:
    channel = await _resolve_channel(arguments.get("channel"))
    if _failed(channel):
        return channel

    params: Dict[str, Any] = {"channel": channel, "limit": _count(arguments)}
    if arguments.get("oldest"):
        params["oldest"] = str(arguments["oldest"])
    page = await _call("conversations.history", params)
    if _failed(page):
        return page

    raw = [m for m in (page.get("messages") or []) if isinstance(m, dict)]
    names = await _user_names([m.get("user", "") for m in raw])
    messages = [{"ts": m.get("ts"),
                 "author": names.get(m.get("user", ""), m.get("user")
                                     or m.get("bot_id") or "unknown"),
                 "text": _readable(m.get("text", ""), names),
                 "thread_replies": m.get("reply_count", 0),
                 "reactions": [r.get("name")
                               for r in (m.get("reactions") or [])
                               if isinstance(r, dict)]}
                for m in raw]
    messages.reverse()  # Slack returns newest first; a transcript reads forward
    return {"channel": channel, "count": len(messages),
            "has_more": bool(page.get("has_more")), "messages": messages}


@server.tool("read_thread", "Every reply in one thread.",
             {"type": "object",
              "properties": {
                  "channel": {"type": "string",
                              "description": "Channel id or #name."},
                  "thread_ts": {"type": "string",
                                "description": "The parent message's ts."},
                  "limit": {"type": "integer", "description": "Most replies."}},
              "required": ["channel", "thread_ts"]})
async def read_thread(arguments: Dict[str, Any]) -> Any:
    channel = await _resolve_channel(arguments.get("channel"))
    if _failed(channel):
        return channel
    page = await _call("conversations.replies",
                       {"channel": channel,
                        "ts": str(arguments.get("thread_ts")),
                        "limit": _count(arguments)})
    if _failed(page):
        return page
    raw = [m for m in (page.get("messages") or []) if isinstance(m, dict)]
    names = await _user_names([m.get("user", "") for m in raw])
    return {"channel": channel, "thread_ts": arguments.get("thread_ts"),
            "count": len(raw),
            "messages": [{"ts": m.get("ts"),
                          "author": names.get(m.get("user", ""),
                                              m.get("user") or "unknown"),
                          "text": _readable(m.get("text", ""), names)}
                         for m in raw]}


@server.tool("search_messages",
             "Search messages across the workspace. Slack only allows this "
             "with a user token (SLACK_USER_TOKEN), not a bot token.",
             {"type": "object",
              "properties": {
                  "query": {"type": "string", "description": "The search."},
                  "limit": {"type": "integer", "description": "Most results."}},
              "required": ["query"]})
async def search_messages(arguments: Dict[str, Any]) -> Any:
    query = str(arguments.get("query") or "").strip()
    if not query:
        return {"error": "'query' is required", "error_type": "INPUT_ERROR"}
    if not _token("user"):
        return {"error": "Slack's search API needs a user token. Set "
                         "SLACK_USER_TOKEN (xoxp-) in .env; a bot token "
                         "cannot search. Reading a channel directly with "
                         "read_channel works with the bot token.",
                "error_type": "NOT_CONFIGURED"}
    page = await _call("search.messages",
                       {"query": query, "count": _count(arguments)},
                       token_kind="user")
    if _failed(page):
        return page
    matches = ((page.get("messages") or {}).get("matches") or [])
    return {"query": query,
            "total": (page.get("messages") or {}).get("total"),
            "count": len(matches),
            "matches": [{"channel": (m.get("channel") or {}).get("name"),
                         "author": m.get("username"),
                         "ts": m.get("ts"),
                         "text": _readable(m.get("text", ""), {}),
                         "permalink": m.get("permalink")}
                        for m in matches if isinstance(m, dict)]}


@server.tool("whoami",
             "Which workspace and identity the configured token belongs to.",
             {"type": "object", "properties": {}})
async def whoami(arguments: Dict[str, Any]) -> Any:
    payload = await _call("auth.test")
    if _failed(payload):
        return payload
    return {"team": payload.get("team"), "user": payload.get("user"),
            "bot_id": payload.get("bot_id"), "url": payload.get("url"),
            "access": "read-only"}


if __name__ == "__main__":  # pragma: no cover - the process entry point
    run(server)
