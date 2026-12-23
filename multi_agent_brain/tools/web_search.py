# multi_agent_brain/tools/web_search.py
"""Search the web, for real.

This tool used to return a hardcoded sentence about Elon Musk for any query
containing "biography", and ``Mock search results for <query>`` for everything else.
It was registered, offered to the planner, and handed to agents, so a task could be
routed here, "succeed", and hand fabricated text downstream with nothing marking it
as fake. A mock that is indistinguishable from the real thing at the call site is
worse than no tool at all.

It is now backed by the same provider chain the research agent uses: Tavily or Brave
when a key is configured, Wikipedia otherwise, which needs no key. That chain already
handles retries, typed provider errors and the "no key anywhere" case, so none of
that is reimplemented here.
"""
from typing import Any, Dict

from .base import BaseTool, tool_error

MAX_LIMIT = 25


class WebSearchTool(BaseTool):
    tool_id = "web_search"
    name = "Web Search"
    description = (
        "Searches the web and returns ranked results with title, URL and snippet. "
        "Uses Tavily or Brave when an API key is set, otherwise Wikipedia. "
        "Returns results only; use web_fetch to read a page's full text."
    )
    side_effects = ("network",)

    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "limit": {"type": "integer",
                      "description": f"Maximum results, 1-{MAX_LIMIT}. Default 5."},
            "provider": {"type": "string", "enum": ["tavily", "brave", "wikipedia"],
                         "description": "Force one provider instead of the usual order."},
        },
        "required": ["query"],
    }

    async def execute(self, arguments: Dict[str, Any]) -> Any:
        query = str(arguments.get("query", "")).strip()
        if not query:
            return tool_error("'query' must not be empty")

        try:
            limit = int(arguments.get("limit") or 5)
        except (TypeError, ValueError):
            return tool_error("'limit' must be a whole number")
        limit = max(1, min(limit, MAX_LIMIT))

        # Imported here, not at module import: the provider chain pulls in httpx and
        # the research package, and a run that never searches should not pay for it.
        from ..agents.research.providers.web import web_search as provider_search

        try:
            outcome = await provider_search(
                query, limit, preferred=arguments.get("provider"))
        except Exception as exc:  # a provider bug must not take the task down
            return tool_error(f"search failed: {type(exc).__name__}: {exc}",
                              "UPSTREAM_ERROR")

        results = [
            {
                "title": source.title,
                "url": source.url,
                "snippet": source.snippet or source.abstract,
                "provider": source.provider,
                "published": source.published or None,
            }
            for source in outcome.items[:limit]
        ]

        payload: Dict[str, Any] = {
            "query": query,
            "count": len(results),
            "results": results,
            "providers_used": outcome.providers_used,
        }

        # Errors travel beside the results rather than replacing them: one provider
        # failing while another answers is worth reporting, not worth failing on.
        if outcome.errors:
            payload["provider_errors"] = outcome.errors

        if not results:
            reason = "; ".join(
                f"{e.get('provider', '?')}: {e.get('message', e.get('code', '?'))}"
                for e in outcome.errors) or "every provider returned nothing"
            not_configured = all(e.get("code") == "not_configured"
                                 for e in outcome.errors) if outcome.errors else False
            return tool_error(
                f"no results for {query!r} ({reason})",
                "NOT_CONFIGURED" if not_configured else "UPSTREAM_ERROR",
                query=query, results=[], providers_used=outcome.providers_used)

        return payload
