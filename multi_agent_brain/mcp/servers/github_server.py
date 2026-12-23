"""A read-only MCP server for GitHub.

"Go and get the repo info" is the most ordinary thing a project asks for, and
until now this system could only reach GitHub the way it reaches any web page:
fetch the HTML and hope. The API answers the same questions exactly, so this
asks it properly -- stars, topics, languages, issues, pull requests, commits,
the README, a file at a ref, and search across repositories and code.

**It cannot write.** Not "does not by default": the HTTP layer takes no method
argument and issues ``GET`` only, there is no path by which a caller can reach
a mutating endpoint, and every tool here is declared ``readOnlyHint``. An agent
that decides it would like to open an issue finds nothing to call. That was the
instruction and it is enforced in the one place that cannot be talked around,
which is the request itself.

Authentication is optional. With ``GITHUB_TOKEN`` in ``.env`` the allowance is
5,000 requests an hour and private repositories the token can see; without one
it is 60 an hour and public repositories, which is enough to answer most
questions and is reported in every result so nobody is guessing which mode they
are in. The token is sent in the Authorization header and appears nowhere else
-- not in a log line, not in an error message, not in a URL.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from ._server import McpServer, run

API = "https://api.github.com"

#: Identifies the software, never the person running it.
USER_AGENT = "multi-agent-brain/1.0 (local research assistant)"

#: Most items returned by a list call, so one question cannot pull a thousand.
MAX_ITEMS = 100
DEFAULT_ITEMS = 20

#: Most bytes of a file returned by ``get_file``. A source file is small; a
#: vendored bundle is not, and nobody is reading it through a tool anyway.
MAX_FILE_BYTES = 400_000

server = McpServer(
    "github",
    instructions=(
        "Read-only access to GitHub's REST API. Repository metadata, issues, "
        "pull requests, commits, file contents and search. No tool here can "
        "change anything on GitHub."
    ),
)


# ---------------------------------------------------------------------------
# the one place a request is made
# ---------------------------------------------------------------------------


def _token() -> str:
    raw = (os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN") or "").strip()
    # The same placeholder check the rest of the project uses: a key file
    # copied from an example is worse than no key, because it fails as 401
    # rather than as "not configured".
    if raw.lower().startswith(("your_", "your-", "<", "ghp_xxx", "replace",
                               "changeme", "todo", "insert_")):
        return ""
    return raw


def _headers() -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": USER_AGENT,
    }
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


async def _get(path: str, params: Optional[Dict[str, Any]] = None,
               *, accept: Optional[str] = None) -> Any:
    """GET one path on the API. The only way this module reaches the network.

    There is deliberately no ``method`` parameter. Adding one is the single
    change that would make this server able to write, which makes its absence
    the thing to protect.
    """
    try:
        import httpx
    except ImportError:  # pragma: no cover - httpx is a dependency
        return {"error": "httpx is not installed", "error_type": "NOT_CONFIGURED"}

    headers = _headers()
    if accept:
        headers["Accept"] = accept
    url = path if path.startswith("http") else f"{API}{path}"

    try:
        async with httpx.AsyncClient(timeout=20.0,
                                     follow_redirects=True) as client:
            response = await client.get(url, params=params, headers=headers)
    except httpx.TimeoutException:
        return {"error": "GitHub did not answer in time",
                "error_type": "TIMEOUT"}
    except httpx.HTTPError as exc:
        # Deliberately not formatting the exception's request, which would
        # carry the headers.
        return {"error": f"could not reach GitHub: {type(exc).__name__}",
                "error_type": "UPSTREAM_ERROR"}

    return _read(response, raw=bool(accept and ".raw" in accept))


def _read(response, *, raw: bool = False) -> Any:
    remaining = response.headers.get("X-RateLimit-Remaining")
    authenticated = bool(_token())

    if response.status_code == 404:
        return {"error": "GitHub has no such repository, file or item, or the "
                         "token in use cannot see it",
                "error_type": "NOT_FOUND"}
    if response.status_code in (401, 403):
        if remaining == "0":
            return {
                "error": (
                    "GitHub's rate limit is used up for this hour"
                    + ("" if authenticated else
                       ". No GITHUB_TOKEN is set, so the limit is 60 requests "
                       "an hour; setting one raises it to 5,000")),
                "error_type": "UPSTREAM_ERROR", "rate_limited": True,
                "authenticated": authenticated}
        return {"error": ("GitHub refused the request"
                          + (" -- the token may lack the scope for it"
                             if authenticated else
                             " -- this may need a GITHUB_TOKEN")),
                "error_type": "UPSTREAM_ERROR",
                "authenticated": authenticated}
    if response.status_code >= 400:
        return {"error": f"GitHub answered {response.status_code}",
                "error_type": "UPSTREAM_ERROR"}

    media = (response.headers.get("Content-Type") or "").lower()
    # Raw file content comes back as ``application/vnd.github.raw+json``, which
    # contains the word json and is not JSON -- it is the README. Parsing it
    # by content type alone turned every get_file into "the reply was not the
    # JSON it claimed". What was asked for decides, not what it is labelled.
    if raw and "+json" in media and ".raw" in media:
        return response.text
    if "json" in media:
        try:
            return response.json()
        except ValueError:
            return {"error": "GitHub's reply was not the JSON it claimed",
                    "error_type": "UPSTREAM_ERROR"}
    return response.text


def _rate_note() -> Dict[str, Any]:
    return {"authenticated": bool(_token()),
            "access": "read-only"}


def _failed(payload: Any) -> bool:
    return isinstance(payload, dict) and bool(payload.get("error"))


def _repo_path(arguments: Dict[str, Any]) -> Any:
    """``owner/name`` from either spelling, as a URL path fragment.

    Accepts ``repo="owner/name"`` and the pair ``owner`` + ``repo``, because
    a model asked for "the repo" produces both and refusing one of them is a
    failure nobody learns anything from.
    """
    repo = str(arguments.get("repo") or "").strip().strip("/")
    owner = str(arguments.get("owner") or "").strip().strip("/")

    if repo.startswith("http"):
        # A pasted browser URL: https://github.com/owner/name/tree/main/...
        parts = [p for p in repo.split("github.com/", 1)[-1].split("/") if p]
        if len(parts) >= 2:
            owner, repo = parts[0], parts[1]
        else:
            return {"error": f"'{repo}' is not a GitHub repository URL",
                    "error_type": "INPUT_ERROR"}
    elif "/" in repo:
        owner, _, repo = repo.partition("/")

    if not owner or not repo:
        return {"error": "name the repository as 'owner/name', or give "
                         "'owner' and 'repo' separately",
                "error_type": "INPUT_ERROR"}
    # Percent-encoding already stops a slash from climbing out of the segment,
    # so '../..' would reach GitHub as one harmless 404-ing segment. It is
    # refused anyway: a caller sending it is not asking for a repository, and
    # a refusal says so where a 404 does not.
    if ".." in owner or ".." in repo:
        return {"error": "a repository name may not contain '..'",
                "error_type": "INPUT_ERROR"}
    return f"{quote(owner, safe='')}/{quote(repo, safe='')}"


def _count(arguments: Dict[str, Any]) -> int:
    raw = arguments.get("limit")
    try:
        value = int(raw) if raw is not None else DEFAULT_ITEMS
    except (TypeError, ValueError):
        value = DEFAULT_ITEMS
    return max(1, min(value, MAX_ITEMS))


# ---------------------------------------------------------------------------
# shaping what comes back
# ---------------------------------------------------------------------------
# GitHub's objects carry eighty fields each, most of them URLs to other
# objects. Passed through whole they bury the answer and burn the context an
# agent has to think in. Each of these keeps what somebody actually asked for.


def _repo_summary(raw: Dict[str, Any]) -> Dict[str, Any]:
    licence = raw.get("license") or {}
    owner = raw.get("owner") or {}
    return {
        "full_name": raw.get("full_name"),
        "description": raw.get("description"),
        "url": raw.get("html_url"),
        "owner": owner.get("login"),
        "owner_type": owner.get("type"),
        "default_branch": raw.get("default_branch"),
        "language": raw.get("language"),
        "topics": raw.get("topics") or [],
        "stars": raw.get("stargazers_count"),
        "forks": raw.get("forks_count"),
        "watchers": raw.get("subscribers_count"),
        "open_issues": raw.get("open_issues_count"),
        "size_kb": raw.get("size"),
        "license": licence.get("spdx_id") or licence.get("name"),
        "archived": raw.get("archived"),
        "fork": raw.get("fork"),
        "created_at": raw.get("created_at"),
        "updated_at": raw.get("updated_at"),
        "pushed_at": raw.get("pushed_at"),
        "homepage": raw.get("homepage"),
        "private": raw.get("private"),
    }


def _issue_summary(raw: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "number": raw.get("number"),
        "title": raw.get("title"),
        "state": raw.get("state"),
        "url": raw.get("html_url"),
        "author": (raw.get("user") or {}).get("login"),
        "labels": [l.get("name") for l in (raw.get("labels") or [])
                   if isinstance(l, dict)],
        "comments": raw.get("comments"),
        "created_at": raw.get("created_at"),
        "updated_at": raw.get("updated_at"),
        "closed_at": raw.get("closed_at"),
        # GitHub returns pull requests from the issues endpoint; saying which
        # is which saves the caller from wondering why "issue 12" is a PR.
        "is_pull_request": "pull_request" in raw,
    }


def _pr_summary(raw: Dict[str, Any]) -> Dict[str, Any]:
    head, base = raw.get("head") or {}, raw.get("base") or {}
    return {
        "number": raw.get("number"),
        "title": raw.get("title"),
        "state": raw.get("state"),
        "url": raw.get("html_url"),
        "author": (raw.get("user") or {}).get("login"),
        "draft": raw.get("draft"),
        "merged_at": raw.get("merged_at"),
        "from": head.get("label"), "into": base.get("label"),
        "created_at": raw.get("created_at"),
        "updated_at": raw.get("updated_at"),
    }


def _commit_summary(raw: Dict[str, Any]) -> Dict[str, Any]:
    commit = raw.get("commit") or {}
    author = commit.get("author") or {}
    return {
        "sha": (raw.get("sha") or "")[:12],
        "message": (commit.get("message") or "").strip().splitlines()[0][:200]
        if commit.get("message") else "",
        "author": author.get("name"),
        "date": author.get("date"),
        "url": raw.get("html_url"),
    }


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------

_REPO_SCHEMA = {
    "type": "object",
    "properties": {
        "repo": {"type": "string",
                 "description": "'owner/name', or a github.com URL."},
        "owner": {"type": "string",
                  "description": "Owner, if 'repo' is only the name."},
    },
    "required": ["repo"],
}


def _with(extra: Dict[str, Any], *, required=("repo",)) -> Dict[str, Any]:
    schema = {"type": "object",
              "properties": {**_REPO_SCHEMA["properties"], **extra},
              "required": list(required)}
    return schema


@server.tool("get_repo", "Everything GitHub knows about one repository: "
                         "description, language, topics, stars, forks, open "
                         "issue count, licence, default branch and dates.",
             _REPO_SCHEMA)
async def get_repo(arguments: Dict[str, Any]) -> Any:
    path = _repo_path(arguments)
    if _failed(path):
        return path
    raw = await _get(f"/repos/{path}")
    if _failed(raw):
        return raw
    summary = _repo_summary(raw)

    # The language breakdown is a second call and worth it: "what is this
    # written in" is usually the actual question, and ``language`` alone says
    # only which one wins.
    languages = await _get(f"/repos/{path}/languages")
    if isinstance(languages, dict) and not _failed(languages):
        total = sum(v for v in languages.values() if isinstance(v, int)) or 1
        summary["languages"] = {
            name: f"{(count / total) * 100:.1f}%"
            for name, count in sorted(languages.items(),
                                      key=lambda kv: -kv[1])[:8]
            if isinstance(count, int)}
    return {**summary, **_rate_note()}


@server.tool("get_readme", "The repository's README, decoded to text.",
             _with({"ref": {"type": "string",
                            "description": "Branch, tag or commit. Default: "
                                           "the default branch."}}))
async def get_readme(arguments: Dict[str, Any]) -> Any:
    path = _repo_path(arguments)
    if _failed(path):
        return path
    params = {}
    if arguments.get("ref"):
        params["ref"] = str(arguments["ref"])
    text = await _get(f"/repos/{path}/readme", params or None,
                      accept="application/vnd.github.raw+json")
    if _failed(text):
        return text
    if not isinstance(text, str):
        return {"error": "that repository has no README",
                "error_type": "NOT_FOUND"}
    truncated = len(text) > MAX_FILE_BYTES
    return {"repo": path, "bytes": len(text), "truncated": truncated,
            "text": text[:MAX_FILE_BYTES], **_rate_note()}


@server.tool("get_file", "One file's contents at a path in the repository.",
             _with({"path": {"type": "string",
                             "description": "Path inside the repository, "
                                            "e.g. src/main.py."},
                    "ref": {"type": "string",
                            "description": "Branch, tag or commit."}},
                   required=("repo", "path")))
async def get_file(arguments: Dict[str, Any]) -> Any:
    path = _repo_path(arguments)
    if _failed(path):
        return path
    inside = str(arguments.get("path") or "").strip().lstrip("/")
    if not inside:
        return {"error": "'path' is required", "error_type": "INPUT_ERROR"}

    params = {}
    if arguments.get("ref"):
        params["ref"] = str(arguments["ref"])
    body = await _get(f"/repos/{path}/contents/{quote(inside)}", params or None,
                      accept="application/vnd.github.raw+json")
    if _failed(body):
        return body
    if not isinstance(body, str):
        # A directory comes back as JSON rather than raw bytes.
        if isinstance(body, list):
            return {"repo": path, "path": inside, "is_directory": True,
                    "entries": [{"name": e.get("name"), "type": e.get("type"),
                                 "size": e.get("size")}
                                for e in body if isinstance(e, dict)][:MAX_ITEMS],
                    **_rate_note()}
        return {"error": f"{inside} is not a text file",
                "error_type": "INPUT_ERROR"}
    return {"repo": path, "path": inside, "ref": arguments.get("ref") or "",
            "bytes": len(body), "truncated": len(body) > MAX_FILE_BYTES,
            "text": body[:MAX_FILE_BYTES], **_rate_note()}


@server.tool("list_issues", "Issues on the repository, newest first.",
             _with({"state": {"type": "string",
                              "enum": ["open", "closed", "all"],
                              "description": "Default open."},
                    "labels": {"type": "string",
                               "description": "Comma-separated label names."},
                    "limit": {"type": "integer",
                              "description": f"1-{MAX_ITEMS}, default "
                                             f"{DEFAULT_ITEMS}."}}))
async def list_issues(arguments: Dict[str, Any]) -> Any:
    path = _repo_path(arguments)
    if _failed(path):
        return path
    params: Dict[str, Any] = {"state": arguments.get("state") or "open",
                              "per_page": _count(arguments),
                              "sort": "created", "direction": "desc"}
    if arguments.get("labels"):
        params["labels"] = str(arguments["labels"])
    raw = await _get(f"/repos/{path}/issues", params)
    if _failed(raw):
        return raw
    if not isinstance(raw, list):
        return {"error": "GitHub's issue list was not a list",
                "error_type": "UPSTREAM_ERROR"}
    issues = [_issue_summary(item) for item in raw if isinstance(item, dict)]
    return {"repo": path, "state": params["state"], "count": len(issues),
            "issues": issues, **_rate_note()}


@server.tool("get_issue", "One issue with its body and comments.",
             _with({"number": {"type": "integer",
                               "description": "The issue number."},
                    "limit": {"type": "integer",
                              "description": "Most comments to return."}},
                   required=("repo", "number")))
async def get_issue(arguments: Dict[str, Any]) -> Any:
    path = _repo_path(arguments)
    if _failed(path):
        return path
    try:
        number = int(arguments.get("number"))
    except (TypeError, ValueError):
        return {"error": "'number' must be an issue number",
                "error_type": "INPUT_ERROR"}

    raw = await _get(f"/repos/{path}/issues/{number}")
    if _failed(raw):
        return raw
    issue = _issue_summary(raw)
    issue["body"] = (raw.get("body") or "")[:20_000]

    comments: List[Dict[str, Any]] = []
    if raw.get("comments"):
        fetched = await _get(f"/repos/{path}/issues/{number}/comments",
                             {"per_page": _count(arguments)})
        if isinstance(fetched, list):
            comments = [{"author": (c.get("user") or {}).get("login"),
                         "created_at": c.get("created_at"),
                         "body": (c.get("body") or "")[:4_000]}
                        for c in fetched if isinstance(c, dict)]
    return {"repo": path, **issue, "comment_bodies": comments, **_rate_note()}


@server.tool("list_pull_requests", "Pull requests on the repository.",
             _with({"state": {"type": "string",
                              "enum": ["open", "closed", "all"],
                              "description": "Default open."},
                    "limit": {"type": "integer",
                              "description": f"1-{MAX_ITEMS}."}}))
async def list_pull_requests(arguments: Dict[str, Any]) -> Any:
    path = _repo_path(arguments)
    if _failed(path):
        return path
    params = {"state": arguments.get("state") or "open",
              "per_page": _count(arguments),
              "sort": "created", "direction": "desc"}
    raw = await _get(f"/repos/{path}/pulls", params)
    if _failed(raw):
        return raw
    if not isinstance(raw, list):
        return {"error": "GitHub's pull request list was not a list",
                "error_type": "UPSTREAM_ERROR"}
    return {"repo": path, "state": params["state"],
            "count": len(raw),
            "pull_requests": [_pr_summary(p) for p in raw
                              if isinstance(p, dict)], **_rate_note()}


@server.tool("list_commits", "Recent commits, newest first.",
             _with({"ref": {"type": "string",
                            "description": "Branch, tag or commit to start from."},
                    "path": {"type": "string",
                             "description": "Only commits touching this path."},
                    "author": {"type": "string",
                               "description": "Only this author."},
                    "limit": {"type": "integer",
                              "description": f"1-{MAX_ITEMS}."}}))
async def list_commits(arguments: Dict[str, Any]) -> Any:
    path = _repo_path(arguments)
    if _failed(path):
        return path
    params: Dict[str, Any] = {"per_page": _count(arguments)}
    for key, field in (("ref", "sha"), ("path", "path"), ("author", "author")):
        if arguments.get(key):
            params[field] = str(arguments[key])
    raw = await _get(f"/repos/{path}/commits", params)
    if _failed(raw):
        return raw
    if not isinstance(raw, list):
        return {"error": "GitHub's commit list was not a list",
                "error_type": "UPSTREAM_ERROR"}
    return {"repo": path, "count": len(raw),
            "commits": [_commit_summary(c) for c in raw
                        if isinstance(c, dict)], **_rate_note()}


@server.tool("search_repositories",
             "Search GitHub for repositories. Supports GitHub's search "
             "qualifiers, e.g. 'language:python stars:>1000 topic:agents'.",
             {"type": "object",
              "properties": {
                  "query": {"type": "string", "description": "The search."},
                  "sort": {"type": "string",
                           "enum": ["stars", "forks", "updated", "best"],
                           "description": "Default best match."},
                  "limit": {"type": "integer",
                            "description": f"1-{MAX_ITEMS}."}},
              "required": ["query"]})
async def search_repositories(arguments: Dict[str, Any]) -> Any:
    query = str(arguments.get("query") or "").strip()
    if not query:
        return {"error": "'query' is required", "error_type": "INPUT_ERROR"}
    params: Dict[str, Any] = {"q": query, "per_page": _count(arguments)}
    sort = arguments.get("sort")
    if sort and sort != "best":
        params["sort"] = sort
    raw = await _get("/search/repositories", params)
    if _failed(raw):
        return raw
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return {"error": "GitHub's search result had no items",
                "error_type": "UPSTREAM_ERROR"}
    return {"query": query, "total": raw.get("total_count"),
            "count": len(items),
            "repositories": [_repo_summary(r) for r in items
                             if isinstance(r, dict)], **_rate_note()}


@server.tool("search_code",
             "Search code across GitHub, or within one repository by adding "
             "'repo:owner/name' to the query. Needs a GITHUB_TOKEN.",
             {"type": "object",
              "properties": {
                  "query": {"type": "string", "description": "The search."},
                  "limit": {"type": "integer",
                            "description": f"1-{MAX_ITEMS}."}},
              "required": ["query"]})
async def search_code(arguments: Dict[str, Any]) -> Any:
    query = str(arguments.get("query") or "").strip()
    if not query:
        return {"error": "'query' is required", "error_type": "INPUT_ERROR"}
    if not _token():
        # Saying this up front is better than a 401 the caller has to decode.
        return {"error": "GitHub's code search requires authentication. Set "
                         "GITHUB_TOKEN in .env to use it.",
                "error_type": "NOT_CONFIGURED"}
    raw = await _get("/search/code", {"q": query,
                                      "per_page": _count(arguments)})
    if _failed(raw):
        return raw
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return {"error": "GitHub's search result had no items",
                "error_type": "UPSTREAM_ERROR"}
    return {"query": query, "total": raw.get("total_count"),
            "count": len(items),
            "matches": [{"repo": (m.get("repository") or {}).get("full_name"),
                         "path": m.get("path"),
                         "url": m.get("html_url")}
                        for m in items if isinstance(m, dict)], **_rate_note()}


@server.tool("rate_limit",
             "How many API requests are left this hour, and whether a token "
             "is in use.",
             {"type": "object", "properties": {}})
async def rate_limit(arguments: Dict[str, Any]) -> Any:
    raw = await _get("/rate_limit")
    if _failed(raw):
        return raw
    core = ((raw.get("resources") or {}).get("core")
            or raw.get("rate") or {}) if isinstance(raw, dict) else {}
    return {"limit": core.get("limit"), "remaining": core.get("remaining"),
            "resets_at": core.get("reset"), **_rate_note()}


if __name__ == "__main__":  # pragma: no cover - the process entry point
    run(server)
