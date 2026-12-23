"""Scholarly indexes: OpenAlex, Crossref, arXiv and Semantic Scholar.

All four are free and three need no key at all, which is why academic search is on by
default while web search depends on configuration. Each returns the same
:class:`~..sources.Source` shape so the agent never has to know which index a paper
came from -- only the ``provider`` field records that, for the citation.
"""
from __future__ import annotations

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import httpx

from ....config import settings
from ..sources import Source
from .base import ProviderError, http_error, provider_call, request_error

logger = logging.getLogger(__name__)

ACADEMIC_PROVIDERS = ("OpenAlex", "Crossref", "arXiv", "Semantic Scholar")

_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def _timeout() -> httpx.Timeout:
    total = float(settings.RESEARCH_REQUEST_TIMEOUT)
    return httpx.Timeout(total, connect=min(8.0, total))


def _headers() -> Dict[str, str]:
    # OpenAlex and Crossref both give faster, more reliable service to requests that
    # identify themselves. The agent sends a generic client name only -- never the
    # operator's address -- so using it discloses nothing about who is running it.
    return {"User-Agent": settings.RESEARCH_USER_AGENT}


def _cap(limit: int) -> int:
    return max(1, min(int(limit), 25))


# -------------------------------------------------------------------------- OpenAlex

def _openalex_abstract(inverted: Optional[Dict[str, List[int]]]) -> str:
    """Rebuild prose from OpenAlex's inverted index ({word: [positions]})."""
    if not inverted:
        return ""
    positions: List[tuple] = []
    for word, places in inverted.items():
        if isinstance(places, list):
            positions.extend((place, word) for place in places
                             if isinstance(place, int))
    if not positions:
        return ""
    positions.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positions)


async def search_openalex(query: str, limit: int) -> List[Source]:
    params = {
        "search": query,
        "per-page": _cap(limit),
        "select": ("id,doi,title,publication_year,publication_date,authorships,"
                   "primary_location,abstract_inverted_index,cited_by_count,"
                   "best_oa_location,type"),
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=_headers(),
                                     follow_redirects=True) as client:
            response = await client.get("https://api.openalex.org/works", params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as error:
        raise http_error("OpenAlex", error) from None
    except (httpx.RequestError, ValueError, TypeError) as error:
        raise request_error("OpenAlex", error) from None

    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ProviderError("OpenAlex", "invalid_response",
                            "OpenAlex returned no result list.")

    sources: List[Source] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        location = item.get("primary_location") or {}
        venue = location.get("source") or {}
        best_oa = item.get("best_oa_location") or {}
        abstract = _openalex_abstract(item.get("abstract_inverted_index"))
        url = (location.get("landing_page_url") or item.get("doi") or item.get("id") or "")
        sources.append(Source(
            title=item.get("title") or "Untitled paper",
            url=url,
            provider="OpenAlex",
            source_type="preprint" if item.get("type") == "preprint" else "academic",
            published=item.get("publication_date") or str(item.get("publication_year") or ""),
            doi=item.get("doi"),
            authors=[(a.get("author") or {}).get("display_name")
                     for a in item.get("authorships") or []
                     if (a.get("author") or {}).get("display_name")],
            abstract=abstract[:6000],
            snippet=abstract[:1200],
            journal=venue.get("display_name"),
            publisher=venue.get("host_organization_name"),
            citation_count=item.get("cited_by_count"),
            pdf_url=best_oa.get("pdf_url"),
        ))
    return sources


search_openalex.provider_name = "OpenAlex"


# -------------------------------------------------------------------------- Crossref

async def search_crossref(query: str, limit: int) -> List[Source]:
    params = {
        "query.bibliographic": query,
        "rows": _cap(limit),
        "select": "DOI,title,author,issued,URL,type,container-title,publisher,abstract,"
                  "is-referenced-by-count",
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=_headers(),
                                     follow_redirects=True) as client:
            response = await client.get("https://api.crossref.org/works", params=params)
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as error:
        raise http_error("Crossref", error) from None
    except (httpx.RequestError, ValueError, TypeError) as error:
        raise request_error("Crossref", error) from None

    items = ((payload.get("message") or {}).get("items")
             if isinstance(payload, dict) else None)
    if not isinstance(items, list):
        raise ProviderError("Crossref", "invalid_response",
                            "Crossref returned no item list.")

    sources: List[Source] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or ["Untitled"])
        title = title[0] if isinstance(title, list) and title else str(title)
        doi = item.get("DOI")
        parts = ((item.get("issued") or {}).get("date-parts") or [[]])[0]
        published = "-".join(f"{p:02d}" if index else str(p)
                             for index, p in enumerate(parts) if isinstance(p, int))
        # Crossref abstracts arrive as JATS XML fragments; the tags are not prose.
        abstract = _strip_xml(item.get("abstract") or "")
        sources.append(Source(
            title=title,
            url=item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
            provider="Crossref",
            source_type="posted-content" if item.get("type") == "posted-content" else "academic",
            published=published,
            doi=doi,
            authors=[" ".join(filter(None, [a.get("given"), a.get("family")])).strip()
                     for a in item.get("author") or []
                     if a.get("given") or a.get("family")],
            abstract=abstract[:6000],
            snippet=(abstract or title)[:1200],
            journal=(item.get("container-title") or [None])[0]
                    if isinstance(item.get("container-title"), list)
                    else item.get("container-title"),
            publisher=item.get("publisher"),
            citation_count=item.get("is-referenced-by-count"),
        ))
    # Crossref's "posted-content" is a preprint; map it onto the vocabulary we publish.
    for source in sources:
        if source.source_type == "posted-content":
            source.source_type = "preprint"
    return sources


search_crossref.provider_name = "Crossref"


def _strip_xml(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


# ----------------------------------------------------------------------------- arXiv

async def search_arxiv(query: str, limit: int) -> List[Source]:
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": _cap(limit),
        "sortBy": "relevance",
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=_headers(),
                                     follow_redirects=True) as client:
            response = await client.get("https://export.arxiv.org/api/query", params=params)
            response.raise_for_status()
            body = response.text
    except httpx.HTTPStatusError as error:
        raise http_error("arXiv", error) from None
    except (httpx.RequestError, ValueError, TypeError) as error:
        raise request_error("arXiv", error) from None

    try:
        feed = ET.fromstring(body)
    except ET.ParseError as error:
        raise ProviderError("arXiv", "invalid_response",
                            f"arXiv returned unparseable Atom: {error}") from None

    sources: List[Source] = []
    for entry in feed.findall("a:entry", _ATOM):
        title = " ".join(entry.findtext("a:title", default="", namespaces=_ATOM).split())
        summary = " ".join(entry.findtext("a:summary", default="", namespaces=_ATOM).split())
        link = next((link_el.attrib.get("href", "")
                     for link_el in entry.findall("a:link", _ATOM)
                     if link_el.attrib.get("rel") == "alternate"), "")
        pdf = next((link_el.attrib.get("href", "")
                    for link_el in entry.findall("a:link", _ATOM)
                    if link_el.attrib.get("title") == "pdf"), "")
        doi = entry.findtext("{http://arxiv.org/schemas/atom}doi",
                             default="", namespaces={}) or None
        if not title and not link:
            continue
        sources.append(Source(
            title=title or "Untitled preprint",
            url=link,
            provider="arXiv",
            source_type="preprint",
            published=entry.findtext("a:published", default="", namespaces=_ATOM)[:10],
            doi=doi,
            authors=[" ".join(author.findtext("a:name", default="",
                                              namespaces=_ATOM).split())
                     for author in entry.findall("a:author", _ATOM)
                     if author.findtext("a:name", default="", namespaces=_ATOM)],
            abstract=summary[:6000],
            snippet=summary[:1200],
            pdf_url=pdf,
        ))
    return sources


search_arxiv.provider_name = "arXiv"


# ------------------------------------------------------------------ Semantic Scholar

async def search_semantic_scholar(query: str, limit: int) -> List[Source]:
    headers = dict(_headers())
    key = settings.semantic_scholar_key()
    if key:
        headers["x-api-key"] = key
    params = {
        "query": query,
        "limit": _cap(limit),
        "fields": ("title,abstract,url,year,publicationDate,externalIds,authors,"
                   "citationCount,journal,openAccessPdf,publicationTypes"),
    }
    try:
        async with httpx.AsyncClient(timeout=_timeout(), headers=headers,
                                     follow_redirects=True) as client:
            response = await client.get(
                "https://api.semanticscholar.org/graph/v1/paper/search", params=params)
            # Semantic Scholar rate-limits keyless traffic hard and recovers on its
            # own; it is reported as rate-limited rather than treated as broken.
            if response.status_code == 429:
                raise ProviderError("Semantic Scholar", "rate_limited",
                                    "Semantic Scholar rate limit reached "
                                    "(an API key raises the allowance).")
            response.raise_for_status()
            payload = response.json()
    except ProviderError:
        raise
    except httpx.HTTPStatusError as error:
        raise http_error("Semantic Scholar", error) from None
    except (httpx.RequestError, ValueError, TypeError) as error:
        raise request_error("Semantic Scholar", error) from None

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ProviderError("Semantic Scholar", "invalid_response",
                            "Semantic Scholar returned no data list.")

    sources: List[Source] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        doi = (item.get("externalIds") or {}).get("DOI")
        abstract = item.get("abstract") or ""
        kinds = [str(k).lower() for k in (item.get("publicationTypes") or [])]
        sources.append(Source(
            title=item.get("title") or "Untitled paper",
            url=item.get("url") or (f"https://doi.org/{doi}" if doi else ""),
            provider="Semantic Scholar",
            source_type="preprint" if "preprint" in kinds else "academic",
            published=item.get("publicationDate") or str(item.get("year") or ""),
            doi=doi,
            authors=[a.get("name") for a in item.get("authors") or [] if a.get("name")],
            abstract=abstract[:6000],
            snippet=abstract[:1200],
            journal=(item.get("journal") or {}).get("name"),
            citation_count=item.get("citationCount"),
            pdf_url=(item.get("openAccessPdf") or {}).get("url"),
        ))
    return sources


search_semantic_scholar.provider_name = "Semantic Scholar"


ACADEMIC_FUNCTIONS = {
    "OpenAlex": search_openalex,
    "Crossref": search_crossref,
    "arXiv": search_arxiv,
    "Semantic Scholar": search_semantic_scholar,
}


async def academic_search(query: str, limit: int,
                          providers: Optional[List[str]] = None):
    """Query several indexes at once and return their outcomes.

    Run concurrently because they are independent services; the slowest decides the
    wall-clock cost, not their sum.
    """
    chosen = [ACADEMIC_FUNCTIONS[name] for name in (providers or ACADEMIC_PROVIDERS)
              if name in ACADEMIC_FUNCTIONS]
    if not chosen:
        return []
    return await asyncio.gather(
        *(provider_call(fn, query, limit,
                        timeout=settings.RESEARCH_PROVIDER_TIMEOUT) for fn in chosen))
