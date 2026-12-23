"""A read-only MCP server for Jira.

The issue tracker holds the reason the work exists: what was asked for, who
asked, what was decided in the comments, and what is still open. An agent
writing a status report or planning a change should be reading from it rather
than from whatever the person remembered to paste in.

**Reading only.** Projects, issues, one issue with its comments, and JQL
search. Nothing here creates an issue, transitions one, or comments.

Needs three settings in ``.env``::

    JIRA_BASE_URL=https://yourcompany.atlassian.net
    JIRA_EMAIL=the-account@yourcompany.com
    JIRA_API_TOKEN=...

Jira Cloud authenticates with HTTP Basic using the account email as the
username and an API token as the password. ``JIRA_EMAIL`` is the operator's
own setting, read from the environment by this server process; it is sent to
the Jira host that the operator configured and to nowhere else, and it is
never written to a log line or returned in a result.

Jira Server and Data Centre use a bearer Personal Access Token instead. Set
``JIRA_AUTH=bearer`` and leave the email out, and this sends the token that way.
"""

from __future__ import annotations

import base64
import os
from typing import Any, Dict, List, Optional

from ._server import McpServer, run

TIMEOUT = 25.0
MAX_ISSUES = 100
DEFAULT_ISSUES = 25

#: Only these fields are requested. Jira returns around 150 by default, most
#: of them null, and asking for what is wanted is both faster and smaller.
_FIELDS = ("summary,status,issuetype,priority,assignee,reporter,created,"
           "updated,resolutiondate,labels,components,parent,duedate,"
           "description")

server = McpServer(
    "jira",
    instructions=(
        "Read-only access to Jira: projects, issues, comments and JQL search. "
        "No tool here creates, transitions or comments on an issue."
    ),
)


def _setting(name: str) -> str:
    raw = (os.getenv(name) or "").strip()
    if raw.lower().startswith(("your_", "your-", "<", "replace", "changeme",
                               "todo", "insert_")):
        return ""
    return raw


def _base() -> str:
    base = _setting("JIRA_BASE_URL").rstrip("/")
    return base


def _auth_header() -> Optional[str]:
    token = _setting("JIRA_API_TOKEN")
    if not token:
        return None
    if _setting("JIRA_AUTH").lower() == "bearer":
        return f"Bearer {token}"
    email = _setting("JIRA_EMAIL")
    if not email:
        return None
    pair = f"{email}:{token}".encode("utf-8")
    return "Basic " + base64.b64encode(pair).decode("ascii")


def _not_configured() -> Optional[Dict[str, Any]]:
    if not _base():
        return {"error": "JIRA_BASE_URL is not set in .env",
                "error_type": "NOT_CONFIGURED"}
    if _auth_header() is None:
        return {"error": "Jira needs JIRA_API_TOKEN, plus JIRA_EMAIL for Jira "
                         "Cloud (or JIRA_AUTH=bearer for Server/Data Centre)",
                "error_type": "NOT_CONFIGURED"}
    return None


async def _get(path: str, params: Optional[Dict[str, Any]] = None) -> Any:
    """GET one Jira REST path. The only network call in this module."""
    missing = _not_configured()
    if missing:
        return missing
    try:
        import httpx
    except ImportError:  # pragma: no cover
        return {"error": "httpx is not installed", "error_type": "NOT_CONFIGURED"}

    url = f"{_base()}/rest/api/3{path}"
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT,
                                     follow_redirects=False) as client:
            response = await client.get(
                url, params=params,
                headers={"Accept": "application/json",
                         "Authorization": _auth_header(),
                         "User-Agent": "multi-agent-brain/1.0"})
    except httpx.TimeoutException:
        return {"error": "Jira did not answer in time", "error_type": "TIMEOUT"}
    except httpx.HTTPError as exc:
        return {"error": f"could not reach Jira: {type(exc).__name__}",
                "error_type": "UPSTREAM_ERROR"}

    if response.status_code in (401, 403):
        return {"error": "Jira refused the credentials, or the account cannot "
                         "see that item", "error_type": "NOT_CONFIGURED"}
    if response.status_code == 404:
        return {"error": "Jira has no such project or issue, or this account "
                         "cannot see it", "error_type": "NOT_FOUND"}
    if response.status_code >= 400:
        detail = ""
        try:
            body = response.json()
            messages = body.get("errorMessages") or []
            detail = "; ".join(str(m) for m in messages)[:300]
        except ValueError:
            pass
        return {"error": f"Jira answered {response.status_code}"
                         + (f": {detail}" if detail else ""),
                "error_type": "UPSTREAM_ERROR"}
    try:
        return response.json()
    except ValueError:
        return {"error": "Jira's reply was not JSON",
                "error_type": "UPSTREAM_ERROR"}


def _failed(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get("error"))


def _count(arguments: Dict[str, Any]) -> int:
    try:
        value = int(arguments.get("limit") or DEFAULT_ISSUES)
    except (TypeError, ValueError):
        value = DEFAULT_ISSUES
    return max(1, min(value, MAX_ISSUES))


def _plain(document: Any) -> str:
    """Atlassian Document Format flattened to text.

    Jira Cloud returns descriptions and comments as a nested document tree.
    Passed through raw it is unreadable; this walks it and keeps the words,
    putting a blank line between blocks so paragraphs survive.
    """
    if document is None:
        return ""
    if isinstance(document, str):
        return document
    if not isinstance(document, dict):
        return ""

    pieces: List[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            pieces.append(node)
            return
        if isinstance(node, list):
            for item in node:
                walk(item)
            return
        if not isinstance(node, dict):
            return
        kind = node.get("type")
        if kind == "text":
            pieces.append(node.get("text") or "")
        elif kind == "hardBreak":
            pieces.append("\n")
        for child_key in ("content",):
            if node.get(child_key):
                walk(node[child_key])
        if kind in ("paragraph", "heading", "listItem", "codeBlock",
                    "blockquote"):
            pieces.append("\n\n")

    walk(document)
    text = "".join(pieces)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def _issue_summary(raw: Dict[str, Any], *, body: bool = False) -> Dict[str, Any]:
    fields = raw.get("fields") or {}

    def name_of(key: str) -> str:
        value = fields.get(key) or {}
        return value.get("name") or value.get("displayName") or "" \
            if isinstance(value, dict) else ""

    summary = {
        "key": raw.get("key"),
        "summary": fields.get("summary"),
        "status": name_of("status"),
        "type": name_of("issuetype"),
        "priority": name_of("priority"),
        "assignee": name_of("assignee") or "unassigned",
        "reporter": name_of("reporter"),
        "labels": fields.get("labels") or [],
        "components": [c.get("name") for c in (fields.get("components") or [])
                       if isinstance(c, dict)],
        "parent": (fields.get("parent") or {}).get("key"),
        "created": fields.get("created"),
        "updated": fields.get("updated"),
        "resolved": fields.get("resolutiondate"),
        "due": fields.get("duedate"),
        "url": f"{_base()}/browse/{raw.get('key')}" if raw.get("key") else "",
    }
    if body:
        summary["description"] = _plain(fields.get("description"))[:20_000]
    return summary


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------


@server.tool("list_projects", "Projects this account can see.",
             {"type": "object",
              "properties": {"limit": {"type": "integer",
                                       "description": "Most projects."}}})
async def list_projects(arguments: Dict[str, Any]) -> Any:
    payload = await _get("/project/search",
                         {"maxResults": _count(arguments)})
    if _failed(payload):
        return payload
    values = payload.get("values") if isinstance(payload, dict) else None
    if not isinstance(values, list):
        return {"error": "Jira's project list was not a list",
                "error_type": "UPSTREAM_ERROR"}
    return {"count": len(values),
            "projects": [{"key": p.get("key"), "name": p.get("name"),
                          "type": p.get("projectTypeKey"),
                          "lead": (p.get("lead") or {}).get("displayName")}
                         for p in values if isinstance(p, dict)]}


@server.tool("list_issues", "Issues in a project, newest first.",
             {"type": "object",
              "properties": {
                  "project": {"type": "string",
                              "description": "Project key, e.g. 'ENG'."},
                  "status": {"type": "string",
                             "description": "Only this status, e.g. 'In "
                                            "Progress'. 'open' means anything "
                                            "unresolved."},
                  "assignee": {"type": "string",
                               "description": "Account id, or 'currentUser'."},
                  "limit": {"type": "integer",
                            "description": f"1-{MAX_ISSUES}."}},
              "required": ["project"]})
async def list_issues(arguments: Dict[str, Any]) -> Any:
    project = str(arguments.get("project") or "").strip().upper()
    if not project.replace("_", "").isalnum():
        return {"error": "'project' must be a project key like 'ENG'",
                "error_type": "INPUT_ERROR"}

    # JQL is assembled from checked pieces rather than from caller text, so a
    # value cannot close the quote and append a clause of its own.
    clauses = [f'project = "{project}"']
    status = str(arguments.get("status") or "").strip()
    if status.lower() == "open":
        clauses.append("resolution = EMPTY")
    elif status:
        if '"' in status or "\\" in status:
            return {"error": "'status' may not contain quotes",
                    "error_type": "INPUT_ERROR"}
        clauses.append(f'status = "{status}"')

    assignee = str(arguments.get("assignee") or "").strip()
    if assignee:
        if assignee == "currentUser":
            clauses.append("assignee = currentUser()")
        elif assignee.replace("-", "").replace(":", "").isalnum():
            clauses.append(f'assignee = "{assignee}"')
        else:
            return {"error": "'assignee' must be an account id or "
                             "'currentUser'", "error_type": "INPUT_ERROR"}

    return await _search(" AND ".join(clauses) + " ORDER BY created DESC",
                         _count(arguments))


@server.tool("search_issues",
             "Search with JQL, e.g. 'project = ENG AND status = \"In "
             "Progress\" AND updated >= -7d'.",
             {"type": "object",
              "properties": {
                  "jql": {"type": "string", "description": "The JQL query."},
                  "limit": {"type": "integer",
                            "description": f"1-{MAX_ISSUES}."}},
              "required": ["jql"]})
async def search_issues(arguments: Dict[str, Any]) -> Any:
    jql = str(arguments.get("jql") or "").strip()
    if not jql:
        return {"error": "'jql' is required", "error_type": "INPUT_ERROR"}
    return await _search(jql, _count(arguments))


async def _search(jql: str, limit: int) -> Any:
    payload = await _get("/search/jql",
                         {"jql": jql, "maxResults": limit,
                          "fields": _FIELDS})
    if _failed(payload):
        # Jira Cloud moved this endpoint; the older path still answers on many
        # instances and on Server, so it is worth one retry before giving up.
        if payload.get("error_type") == "NOT_FOUND":
            payload = await _get("/search", {"jql": jql, "maxResults": limit,
                                             "fields": _FIELDS})
        if _failed(payload):
            return payload

    issues = payload.get("issues") if isinstance(payload, dict) else None
    if not isinstance(issues, list):
        return {"error": "Jira's search result had no issues",
                "error_type": "UPSTREAM_ERROR"}
    return {"jql": jql, "total": payload.get("total", len(issues)),
            "count": len(issues),
            "issues": [_issue_summary(i) for i in issues
                       if isinstance(i, dict)]}


@server.tool("get_issue", "One issue with its description and comments.",
             {"type": "object",
              "properties": {
                  "key": {"type": "string",
                          "description": "Issue key, e.g. 'ENG-412'."},
                  "limit": {"type": "integer",
                            "description": "Most comments to return."}},
              "required": ["key"]})
async def get_issue(arguments: Dict[str, Any]) -> Any:
    key = str(arguments.get("key") or "").strip().upper()
    if not key or "-" not in key:
        return {"error": "'key' must be an issue key like 'ENG-412'",
                "error_type": "INPUT_ERROR"}
    if not key.replace("-", "").replace("_", "").isalnum():
        return {"error": f"'{key}' is not a valid issue key",
                "error_type": "INPUT_ERROR"}

    raw = await _get(f"/issue/{key}", {"fields": _FIELDS})
    if _failed(raw):
        return raw
    issue = _issue_summary(raw, body=True)

    comments = await _get(f"/issue/{key}/comment",
                          {"maxResults": _count(arguments),
                           "orderBy": "created"})
    if not _failed(comments) and isinstance(comments, dict):
        issue["comments"] = [
            {"author": (c.get("author") or {}).get("displayName"),
             "created": c.get("created"),
             "body": _plain(c.get("body"))[:4_000]}
            for c in (comments.get("comments") or []) if isinstance(c, dict)]
    else:
        issue["comments"] = []
    return issue


@server.tool("whoami", "Which Jira site and account the settings point at.",
             {"type": "object", "properties": {}})
async def whoami(arguments: Dict[str, Any]) -> Any:
    payload = await _get("/myself")
    if _failed(payload):
        return payload
    return {"site": _base(),
            "display_name": payload.get("displayName"),
            "account_id": payload.get("accountId"),
            "access": "read-only"}


if __name__ == "__main__":  # pragma: no cover - the process entry point
    run(server)
