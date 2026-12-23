"""An MCP server for calling a declared set of HTTP APIs.

Every company has internal services an agent would be useful against, and none
of them have an MCP server. This is the generic door: declare a base URL, and
agents can call paths underneath it.

The whole design is the allowlist. ``web_fetch`` exists already and reaches
arbitrary pages through a net guard; a tool that can call *APIs* is a
different proposition, because an API call carries headers, a body and often
a token, and "fetch any URL" plus "send this token" is how an agent ends up
posting a company's credentials to somebody else's host. So:

- A base URL must be named in ``MCP_HTTP_ALLOWED_BASES``. Nothing else is
  reachable, and an empty setting means this server has no tools worth calling
  and says so.
- A request path is resolved against its base and then **checked to still be
  underneath it**, because ``../`` and a scheme-relative ``//evil.com`` both
  escape a naive prefix test.
- ``GET`` is available on every declared base. ``POST`` only on a base also
  named in ``MCP_HTTP_WRITABLE_BASES``, so making a call that changes
  something takes two deliberate settings rather than one.
- Tokens come from the environment per base, are sent as a header, and are
  never put in a URL, a log line or an error message.
- The project's own ``netguard`` runs on the resolved URL regardless, so a
  declared base that resolves to the metadata service or to localhost is
  refused anyway.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

from ._server import McpServer, run

#: Longest a call may take.
TIMEOUT = 25.0

#: Most characters of a response body returned.
MAX_BODY = 200_000

server = McpServer(
    "http_api",
    instructions=(
        "Calls HTTP APIs that the operator has declared in "
        "MCP_HTTP_ALLOWED_BASES. GET on any declared base; POST only on a "
        "base also listed in MCP_HTTP_WRITABLE_BASES. No other host is "
        "reachable."
    ),
)


# ---------------------------------------------------------------------------
# what has been declared
# ---------------------------------------------------------------------------


def _declared(variable: str) -> List[str]:
    raw = (os.getenv(variable) or "").strip()
    if not raw:
        return []
    bases = []
    for piece in raw.replace(";", ",").split(","):
        piece = piece.strip()
        if not piece:
            continue
        if not piece.startswith(("http://", "https://")):
            continue
        # A base is a prefix, so it ends in a slash. Without one, urljoin
        # drops the last path segment and "api.example.com/v2" silently
        # becomes "api.example.com".
        bases.append(piece if piece.endswith("/") else piece + "/")
    return bases


def allowed_bases() -> List[str]:
    return _declared("MCP_HTTP_ALLOWED_BASES")


def writable_bases() -> List[str]:
    writable = set(_declared("MCP_HTTP_WRITABLE_BASES"))
    # A base cannot be writable without being allowed at all.
    return [b for b in allowed_bases() if b in writable]


def _auth_header(base: str) -> Dict[str, str]:
    """A token declared for this base, as a header.

    The variable name is derived from the host so one setting cannot leak a
    token to a different service: ``https://api.acme.com/v1/`` reads
    ``MCP_HTTP_TOKEN_API_ACME_COM``.
    """
    host = (urlsplit(base).hostname or "").upper().replace(".", "_").replace("-", "_")
    if not host:
        return {}
    token = (os.getenv(f"MCP_HTTP_TOKEN_{host}") or "").strip()
    if not token:
        return {}
    scheme = (os.getenv(f"MCP_HTTP_AUTH_SCHEME_{host}") or "Bearer").strip()
    header = (os.getenv(f"MCP_HTTP_AUTH_HEADER_{host}") or "Authorization").strip()
    return {header: f"{scheme} {token}".strip() if scheme else token}


# ---------------------------------------------------------------------------
# resolving a call to a URL that is definitely inside a declared base
# ---------------------------------------------------------------------------


def resolve(url_or_path: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (absolute url, its base, refusal).

    Accepts a full URL that starts with a declared base, or a path that is
    resolved against the only declared base -- or against the one named by a
    ``base`` argument when there are several.
    """
    bases = allowed_bases()
    if not bases:
        return None, None, ("no API base is declared. Set "
                            "MCP_HTTP_ALLOWED_BASES in .env to the base URL "
                            "of the API this should reach.")

    target = str(url_or_path or "").strip()
    if not target:
        return None, None, "'path' is required"

    if target.startswith(("http://", "https://")):
        base = next((b for b in bases if target.startswith(b)), None)
        if base is None:
            return None, None, (
                f"{urlsplit(target).hostname or target} is not a declared API "
                f"base. Declared: " + ", ".join(bases))
        absolute = target
    elif target.startswith("//"):
        # '//other.host/path' means "same scheme, different host". Stripping
        # the slashes turns it into a path under the declared base, which is
        # safe but not what was asked for, and silently answering a different
        # question than the one put is worse than refusing.
        return None, None, (f"'{target[:60]}' names another host; only a path "
                            f"under a declared base can be called")
    else:
        if len(bases) > 1:
            return None, None, (
                "several API bases are declared, so name one in 'base': "
                + ", ".join(bases))
        base = bases[0]
        # A leading slash would make urljoin throw the base's path away.
        absolute = urljoin(base, target.lstrip("/"))

    # The containment re-check. urljoin resolves '..' and a scheme-relative
    # '//other.host/x' before we see it, so this is where an escape is caught.
    if not absolute.startswith(base):
        return None, None, (f"that path resolves to {absolute}, which is "
                            f"outside {base}")
    return absolute, base, None


def _base_named(arguments: Dict[str, Any]) -> Optional[str]:
    named = str(arguments.get("base") or "").strip()
    if not named:
        return None
    if not named.endswith("/"):
        named += "/"
    return next((b for b in allowed_bases() if b == named), None)


async def _request(method: str, arguments: Dict[str, Any]) -> Any:
    path = str(arguments.get("path") or "").strip()
    chosen = _base_named(arguments)
    if chosen and not path.startswith(("http://", "https://")):
        path = urljoin(chosen, path.lstrip("/"))

    absolute, base, refusal = resolve(path)
    if refusal:
        return {"error": refusal,
                "error_type": "NOT_CONFIGURED" if "declared" in refusal
                else "BLOCKED"}

    if method == "POST" and base not in writable_bases():
        return {"error": f"{base} is not listed in MCP_HTTP_WRITABLE_BASES, so "
                         f"only GET is allowed against it",
                "error_type": "BLOCKED"}

    # The project's own guard, on the resolved URL. A declared base pointing at
    # 169.254.169.254 or localhost is still refused here.
    try:
        from ...agents.research.netguard import check_url
        verdict = check_url(absolute)
        if not verdict.allowed:
            return {"error": f"refused: {verdict.reason}", "error_type": "BLOCKED"}
    except ImportError:  # pragma: no cover
        pass

    try:
        import httpx
    except ImportError:  # pragma: no cover
        return {"error": "httpx is not installed", "error_type": "NOT_CONFIGURED"}

    headers = {"Accept": "application/json",
               "User-Agent": "multi-agent-brain/1.0"}
    headers.update(_auth_header(base))
    extra = arguments.get("headers")
    if isinstance(extra, dict):
        # A caller may add headers but not overwrite the authorization, which
        # is the operator's to set.
        protected = {k.lower() for k in _auth_header(base)}
        headers.update({str(k): str(v) for k, v in extra.items()
                        if str(k).lower() not in protected})

    body = arguments.get("body")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT,
                                     follow_redirects=False) as client:
            if method == "GET":
                response = await client.get(
                    absolute, params=arguments.get("query") or None,
                    headers=headers)
            else:
                response = await client.post(
                    absolute, json=body if body is not None else None,
                    headers=headers)
    except httpx.TimeoutException:
        return {"error": f"{urlsplit(absolute).hostname} did not answer within "
                         f"{TIMEOUT:.0f}s", "error_type": "TIMEOUT"}
    except httpx.HTTPError as exc:
        # The exception is not formatted: it carries the request, headers
        # included.
        return {"error": f"the call failed: {type(exc).__name__}",
                "error_type": "UPSTREAM_ERROR"}

    # Redirects are not followed, because a redirect off a declared base is
    # exactly the escape the allowlist exists to prevent.
    if 300 <= response.status_code < 400:
        destination = response.headers.get("Location", "")
        return {"error": f"the API redirected to {destination[:200]!r}; "
                         f"redirects are not followed",
                "error_type": "BLOCKED", "status": response.status_code}

    media = (response.headers.get("Content-Type") or "").lower()
    payload: Any
    if "json" in media:
        try:
            payload = response.json()
        except ValueError:
            payload = response.text[:MAX_BODY]
    else:
        payload = response.text[:MAX_BODY]

    result = {
        "url": absolute,
        "status": response.status_code,
        "ok": response.is_success,
        "content_type": media.split(";")[0],
        "body": payload,
        "truncated": isinstance(payload, str) and len(response.text) > MAX_BODY,
    }
    if not response.is_success:
        result["error"] = f"{urlsplit(absolute).hostname} answered " \
                          f"{response.status_code}"
        result["error_type"] = ("INPUT_ERROR" if response.status_code < 500
                                else "UPSTREAM_ERROR")
    return result


# ---------------------------------------------------------------------------
# the tools
# ---------------------------------------------------------------------------

_CALL_PROPERTIES = {
    "path": {"type": "string",
             "description": "Path under the API base, e.g. 'v1/orders/42', or "
                            "a full URL that starts with a declared base."},
    "base": {"type": "string",
             "description": "Which declared base, when more than one is set."},
    "headers": {"type": "object",
                "description": "Extra request headers. Cannot override the "
                               "operator's authorization header."},
}


@server.tool("http_get", "GET a path on a declared API and return its body.",
             {"type": "object",
              "properties": {**_CALL_PROPERTIES,
                             "query": {"type": "object",
                                       "description": "Query string parameters."}},
              "required": ["path"]})
async def http_get(arguments: Dict[str, Any]) -> Any:
    return await _request("GET", arguments)


@server.tool("http_post",
             "POST a JSON body to a declared API. Only works on a base listed "
             "in MCP_HTTP_WRITABLE_BASES.",
             {"type": "object",
              "properties": {**_CALL_PROPERTIES,
                             "body": {"type": "object",
                                      "description": "JSON body to send."}},
              "required": ["path"]},
             read_only=False)
async def http_post(arguments: Dict[str, Any]) -> Any:
    return await _request("POST", arguments)


@server.tool("list_apis",
             "Which API bases are declared, and which of them accept POST.",
             {"type": "object", "properties": {}})
async def list_apis(arguments: Dict[str, Any]) -> Any:
    allowed = allowed_bases()
    writable = writable_bases()
    if not allowed:
        return {"error": "no API base is declared. Set MCP_HTTP_ALLOWED_BASES "
                         "in .env to use this server.",
                "error_type": "NOT_CONFIGURED"}
    return {
        "count": len(allowed),
        "apis": [{"base": base,
                  "methods": ["GET", "POST"] if base in writable else ["GET"],
                  # Whether a token exists, never what it is.
                  "authenticated": bool(_auth_header(base))}
                 for base in allowed],
    }


if __name__ == "__main__":  # pragma: no cover - the process entry point
    run(server)
