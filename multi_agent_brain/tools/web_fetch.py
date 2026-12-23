# multi_agent_brain/tools/web_fetch.py
"""Read a web page or a PDF at a URL and return its text.

Search gives titles and snippets; answering a real question usually needs the page.
The planner's vocabulary even advertised a ``webpage_reader`` for a while, with no
tool behind it, and tasks that asked for it could not be routed anywhere.

Every URL goes through the research agent's ``netguard.check_url`` first. That is not
decoration: a tool that fetches an arbitrary string reaches ``169.254.169.254`` and
``http://localhost:11434`` as happily as it reaches a news site, and the model
choosing the URL is influenced by whatever it just read. The guard rejects
non-http(s) schemes, loopback and link-local addresses, and private ranges.
"""
from typing import Any, Dict

from .base import BaseTool, tool_error

MAX_CHARS = 100_000
DEFAULT_CHARS = 20_000


class WebFetchTool(BaseTool):
    tool_id = "web_fetch"
    name = "Web Fetch"
    description = (
        "Downloads a URL and returns its text. Handles HTML and PDF. "
        "Refuses anything that is not public http(s). Pair with web_search."
    )
    side_effects = ("network",)

    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "An http(s) URL to read."},
            "max_chars": {"type": "integer",
                          "description": f"Truncate the text at this length "
                                         f"(default {DEFAULT_CHARS}, max {MAX_CHARS})."},
        },
        "required": ["url"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        url = str(arguments.get("url", "")).strip()
        if not url:
            return tool_error("'url' must not be empty")

        from ..agents.research.netguard import check_url
        from ..agents.research.providers.fetch import fetch_page

        verdict = check_url(url)
        if not verdict.allowed:
            return tool_error(f"refused to fetch {url}: {verdict.reason}", "BLOCKED",
                              url=url)

        try:
            max_chars = int(arguments.get("max_chars") or DEFAULT_CHARS)
        except (TypeError, ValueError):
            return tool_error("'max_chars' must be a whole number")
        max_chars = max(500, min(max_chars, MAX_CHARS))

        try:
            # fetch_page caps a PDF's pages itself, from configuration; it takes a
            # character budget, not a page count.
            page = await fetch_page(url, max_chars=max_chars)
        except Exception as exc:
            return tool_error(f"could not fetch {url}: {type(exc).__name__}: {exc}",
                              "UPSTREAM_ERROR", url=url)

        # FetchedPage.ok is "fetched, and there is actually text".
        if not page.ok:
            detail = page.detail or page.status or "unknown"
            return tool_error(f"could not read {url}: {detail}", "UPSTREAM_ERROR",
                              url=url, status=page.status)

        text = page.text.strip()

        truncated = len(text) > max_chars
        return {
            "url": url,
            "final_url": page.final_url or url,
            "title": page.title,
            "content_type": page.content_type,
            "text": text[:max_chars],
            "chars": min(len(text), max_chars),
            "truncated": truncated,
        }
