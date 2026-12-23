"""General web search.

Three back ends, tried in order of what is configured:

* **Tavily** -- a search API built for LLM use; returns extracted content, not just links.
* **Brave** -- an independent index, used when Tavily is absent or failing.
* **Wikipedia** -- needs no key at all, so the agent still works with nothing configured.

The fallback chain matters more than any single provider. An agent that returns nothing
because a key is missing is useless on a fresh checkout, and one that silently answers
from the model instead is worse than useless.
"""
from __future__ import annotations

import html
import logging
import re
from typing import Any, Dict, List, Optional

import httpx

from ....config import settings
from ..sources import Source
from .base import ProviderError, ProviderOutcome, http_error, request_error

logger = logging.getLogger(__name__)

WEB_PROVIDERS = ("Tavily", "Brave", "Wikipedia")


def _timeout() -> httpx.Timeout:
    total = float(settings.RESEARCH_REQUEST_TIMEOUT)
    return httpx.Timeout(total, connect=min(8.0, total))


def _headers() -> Dict[str, str]:
    return {"User-Agent": settings.RESEARCH_USER_AGENT,
            "Accept": "application/json"}


# --------------------------------------------------------------------------- Tavily

async def search_tavily(query: str, limit: int) -> List[Source]:
    key = settings.tavily_key()
    if not key:
        raise ProviderError("Tavily", "not_configured",
                            "No Tavily API key is configured.")
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=_headers()) as client:
            # The key goes in the Authorization header, not the JSON body. Tavily
            # accepts both, but a key in a body is logged by proxies far more often
            # than one in a header, and this one is a real credential.
            response = await client.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "query": query,
                    "max_results": max(1, min(int(limit), 20)),
                    "search_depth": settings.RESEARCH_TAVILY_DEPTH,
                    "include_answer": False,
                    "include_raw_content": False,
                },
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as error:
        raise http_error("Tavily", error) from None
    except (httpx.RequestError, ValueError, TypeError) as error:
        raise request_error("Tavily", error) from None

    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ProviderError("Tavily", "invalid_response",
                            "Tavily returned no result list.")

    return [
        Source(
            title=item.get("title") or "Untitled",
            url=item.get("url") or "",
            provider="Tavily",
            source_type="web",
            snippet=(item.get("content") or "")[:2000],
            published=item.get("published_date") or "",
        )
        for item in results
        if isinstance(item, dict) and item.get("url")
    ]


search_tavily.provider_name = "Tavily"


# ---------------------------------------------------------------------------- Brave

async def search_brave(query: str, limit: int) -> List[Source]:
    key = settings.brave_key()
    if not key:
        raise ProviderError("Brave", "not_configured",
                            "No Brave Search API key is configured.")
    headers = {**_headers(), "X-Subscription-Token": key}
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=headers) as client:
            response = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": max(1, min(int(limit), 20))},
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as error:
        raise http_error("Brave", error) from None
    except (httpx.RequestError, ValueError, TypeError) as error:
        raise request_error("Brave", error) from None

    results = (payload.get("web") or {}).get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ProviderError("Brave", "invalid_response",
                            "Brave returned no web result list.")

    return [
        Source(
            title=_strip_tags(item.get("title") or "Untitled"),
            url=item.get("url") or "",
            provider="Brave",
            source_type="web",
            snippet=_strip_tags(item.get("description") or "")[:2000],
            published=item.get("age") or item.get("page_age") or "",
        )
        for item in results
        if isinstance(item, dict) and item.get("url")
    ]


search_brave.provider_name = "Brave"


# ------------------------------------------------------------------------ Wikipedia

async def search_wikipedia(query: str, limit: int) -> List[Source]:
    """Keyless fallback, and a genuinely useful reference provider in its own right.

    The extract is pulled with the search so the source carries real text rather than a
    highlighted fragment; a snippet full of search-term markup makes a poor basis for
    quote verification.
    """
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": max(1, min(int(limit), 20)),
        "prop": "extracts|info",
        "explaintext": "1",
        "exintro": "0",
        "exchars": "1800",
        "inprop": "url",
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout(),
                                     headers={"User-Agent": settings.RESEARCH_USER_AGENT},
                                     follow_redirects=True) as client:
            response = await client.get("https://en.wikipedia.org/w/api.php", params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as error:
        # Wikipedia has no API key, so the generic 401/403 handling would report
        # "rejected the configured API key" -- true of every other provider and
        # nonsense here. A 403 means the User-Agent breached their API etiquette
        # policy, which asks every client to identify itself with a contact URL.
        # That URL is the operator's to supply, not ours to invent, so the error
        # names the setting rather than guessing.
        if error.response.status_code == 403:
            raise ProviderError(
                "Wikipedia", "provider_error",
                "Wikipedia refused the request (HTTP 403). Its API policy requires a "
                "User-Agent carrying a contact URL for the person running the client. "
                "Set RESEARCH_USER_AGENT to something like "
                "'YourProject/1.0 (https://your.site/contact)'.") from None
        raise http_error("Wikipedia", error) from None
    except (httpx.RequestError, ValueError, TypeError) as error:
        raise request_error("Wikipedia", error) from None

    pages = ((payload.get("query") or {}).get("pages")
             if isinstance(payload, dict) else None)
    if pages is None:
        # A search with no hits is a legitimate empty answer, not a provider failure.
        return []
    if isinstance(pages, dict):          # formatversion=1 shape, just in case
        pages = list(pages.values())
    if not isinstance(pages, list):
        raise ProviderError("Wikipedia", "invalid_response",
                            "Wikipedia returned an unexpected page list.")

    sources: List[Source] = []
    for page in pages:
        if not isinstance(page, dict) or not page.get("title"):
            continue
        title = page["title"]
        extract = (page.get("extract") or "").strip()
        sources.append(Source(
            title=title,
            url=page.get("fullurl")
                or "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
            provider="Wikipedia",
            source_type="reference",
            snippet=extract[:2000],
            abstract=extract,
        ))
    return sources


search_wikipedia.provider_name = "Wikipedia"


def _strip_tags(text: str) -> str:
    """Brave marks query terms with <strong>; those tags are not part of the text."""
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


# ----------------------------------------------------------------------- the chain

async def web_search(query: str, limit: int,
                     *, preferred: Optional[str] = None) -> ProviderOutcome:
    """Search the web, falling through the configured providers.

    Every provider that was tried and failed is reported, even when a later one
    succeeded: a run that quietly fell back to Wikipedia because a Tavily key expired
    looks identical to a healthy run unless the failure is surfaced.
    """
    chain: List[Any] = []
    if preferred == "Brave" and settings.brave_key():
        chain.append(search_brave)
    if settings.tavily_key() and search_tavily not in chain:
        chain.append(search_tavily)
    if settings.brave_key() and search_brave not in chain:
        chain.append(search_brave)
    chain.append(search_wikipedia)

    errors: List[Dict[str, Any]] = []
    for provider in chain:
        try:
            items = await provider(query, limit)
        except ProviderError as error:
            errors.append(error.as_dict())
            continue
        except Exception as exc:  # noqa: BLE001
            errors.append(ProviderError(
                getattr(provider, "provider_name", "web_search"),
                "provider_error", f"Search failed: {type(exc).__name__}.").as_dict())
            continue
        if items:
            return ProviderOutcome(
                items=items,
                providers_used=[provider.provider_name],
                errors=errors,
            )
        # An empty but successful search still counts as that provider having answered.
        errors.append({"provider": provider.provider_name, "code": "provider_error",
                       "message": "The search returned no results."})

    return ProviderOutcome(errors=errors)
