"""Reading the pages a search returned.

A search snippet is the engine's summary, not the source's words. Quoting one and
calling it a citation is how a research tool ends up attributing a sentence to a page
that never contained it, so the agent reads the page itself wherever it can.

Three things here are deliberate and were wrong in the code this replaces:

1. **Redirects are followed, and re-checked.** The original passed
   ``follow_redirects=False``; since ``raise_for_status`` does not treat 3xx as an
   error, a redirected page returned an empty string and was recorded as a source with
   no content. Here each hop is validated again, because a public host may redirect to
   a private one.
2. **The body is size-capped while streaming**, not after. A content-length header is a
   claim, not a limit, and a 2 GB response would otherwise be read into memory first.
3. **PDFs are read**, not discarded. Most open-access scholarship is a PDF, and
   PyMuPDF is already a dependency of this project for the vision agent.
"""
from __future__ import annotations

import asyncio
import html
import logging
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple

import httpx

from ....config import settings
from ..netguard import check_url

logger = logging.getLogger(__name__)

#: Content types worth reading. Anything else (video, archives, binaries) is skipped
#: with a reason rather than downloaded and thrown away.
_HTML_TYPES = ("text/html", "application/xhtml+xml")
_TEXT_TYPES = ("text/plain", "text/markdown", "application/json", "text/csv")
_PDF_TYPES = ("application/pdf", "application/x-pdf")

_MAX_REDIRECTS = 5


@dataclass
class FetchedPage:
    url: str
    final_url: str = ""
    status: str = "failed"        # fetched | skipped | failed
    detail: str = ""
    text: str = ""
    title: str = ""
    content_type: str = ""
    bytes_read: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "fetched" and bool(self.text.strip())


# --------------------------------------------------------------------- HTML to text

class _PageTextExtractor(HTMLParser):
    """Turn an article page into readable text, dropping the furniture.

    Written on the standard library rather than BeautifulSoup to avoid adding a
    dependency for one job the project's vision agent already does this way.

    Boilerplate is removed by tag, not by heuristics about class names: nav, header,
    footer, aside, form and script contribute nothing to a quotation and everything to
    a false one, since a cookie banner quoted as evidence is still a verbatim match.
    """

    _DROP = {"script", "style", "noscript", "template", "svg", "canvas", "iframe",
             "nav", "header", "footer", "aside", "form", "button", "select",
             "figure", "figcaption"}
    _BLOCK = {"p", "div", "section", "article", "li", "tr", "br", "blockquote",
              "pre", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th", "dd", "dt"}
    _MAIN = {"main", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._drop_depth = 0
        self._in_title = False
        self._buffer: List[str] = []
        self.title = ""
        #: Text collected inside <main>/<article>, preferred when it is substantial.
        self._main_depth = 0
        self.main_parts: List[str] = []
        self.all_parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._DROP:
            self._drop_depth += 1
            return
        if tag == "title":
            self._in_title = True
            return
        if tag in self._MAIN:
            self._flush()
            self._main_depth += 1
            return
        if tag in self._BLOCK:
            self._flush()

    def handle_startendtag(self, tag, attrs):
        if tag == "br":
            self._flush()

    def handle_endtag(self, tag):
        if tag in self._DROP:
            self._drop_depth = max(0, self._drop_depth - 1)
            return
        if tag == "title":
            self._in_title = False
            return
        if tag in self._MAIN:
            self._flush()
            self._main_depth = max(0, self._main_depth - 1)
            return
        if tag in self._BLOCK:
            self._flush()

    def handle_data(self, data):
        if self._drop_depth:
            return
        if self._in_title:
            self.title = (self.title + " " + data.strip()).strip()[:300]
            return
        if data.strip():
            self._buffer.append(data.strip())

    def _flush(self) -> None:
        if not self._buffer:
            return
        text = " ".join(self._buffer).strip()
        self._buffer.clear()
        if not text:
            return
        self.all_parts.append(text)
        if self._main_depth:
            self.main_parts.append(text)

    def close(self) -> None:
        super().close()
        self._flush()

    def text(self) -> str:
        """Prefer <main>/<article> when it holds most of the page's words.

        A site that wraps a nav sidebar in <main> would otherwise lose the body; the
        ratio test keeps the main region only when it is clearly the content.
        """
        main = "\n".join(self.main_parts)
        everything = "\n".join(self.all_parts)
        if len(main) >= 400 and len(main) >= 0.3 * len(everything):
            return main
        return everything


def html_to_text(raw_html: str) -> Tuple[str, str]:
    """Return (text, title). Never raises: a malformed page yields what parsed."""
    parser = _PageTextExtractor()
    try:
        parser.feed(raw_html)
        parser.close()
    except Exception as exc:  # noqa: BLE001 - HTMLParser can choke on broken markup
        logger.debug("HTML parsing stopped early: %s", exc)
    text = re.sub(r"\n{3,}", "\n\n", parser.text())
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip(), html.unescape(parser.title or "").strip()


def pdf_to_text(data: bytes, max_pages: int) -> Tuple[str, str]:
    """Extract a PDF's text layer. Returns ("", reason) when there is none."""
    try:
        import pymupdf  # type: ignore
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore
        except ImportError:
            return "", "PyMuPDF is not installed, so PDFs cannot be read."
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            pages = []
            for index, page in enumerate(document):
                if index >= max_pages:
                    pages.append(f"[truncated after {max_pages} pages]")
                    break
                pages.append(page.get_text("text"))
    except Exception as exc:  # noqa: BLE001 - a corrupt PDF must not end the run
        return "", f"the PDF could not be read ({type(exc).__name__})"
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(pages)).strip()
    if not text:
        # A scanned PDF has no text layer. The vision agent OCRs those; this agent
        # says so rather than reporting an empty source as successfully read.
        return "", "the PDF has no text layer (it is probably scanned)"
    return text, ""


# ------------------------------------------------------------------------- fetching

def _classify(content_type: str) -> str:
    base = (content_type or "").split(";")[0].strip().lower()
    if base in _HTML_TYPES:
        return "html"
    if base in _PDF_TYPES:
        return "pdf"
    if base in _TEXT_TYPES or base.startswith("text/"):
        return "text"
    return "other"


async def _read_capped(response: httpx.Response, max_bytes: int) -> Tuple[bytes, bool]:
    """Read at most ``max_bytes``, reporting whether the body was cut short."""
    chunks: List[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        chunks.append(chunk)
        total += len(chunk)
        if total >= max_bytes:
            return b"".join(chunks)[:max_bytes], True
    return b"".join(chunks), False


async def fetch_page(url: str, *, client: Optional[httpx.AsyncClient] = None,
                     max_chars: Optional[int] = None) -> FetchedPage:
    """Read one page, following redirects safely.

    Redirects are walked by hand instead of with ``follow_redirects=True`` for one
    reason: every hop has to pass :func:`check_url` again. httpx offers no hook between
    hops, so automatic redirects would validate only the URL the search gave us.
    """
    max_chars = max_chars or settings.RESEARCH_MAX_PAGE_CHARS
    max_bytes = settings.RESEARCH_MAX_PAGE_BYTES
    page = FetchedPage(url=url)

    verdict = check_url(url)
    if not verdict:
        page.status = "skipped"
        page.detail = f"not fetched: {verdict.reason}"
        return page

    owns_client = client is None
    timeout = httpx.Timeout(settings.RESEARCH_FETCH_TIMEOUT,
                            connect=min(8.0, settings.RESEARCH_FETCH_TIMEOUT))
    headers = {
        "User-Agent": settings.RESEARCH_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.5",
        "Accept-Language": "en",
    }
    if owns_client:
        client = httpx.AsyncClient(timeout=timeout, headers=headers,
                                   follow_redirects=False)

    current = url
    try:
        for hop in range(_MAX_REDIRECTS + 1):
            try:
                request = client.build_request("GET", current, headers=headers)
                response = await client.send(request, stream=True,
                                             follow_redirects=False)
            except httpx.TimeoutException:
                page.detail = "the server did not respond in time"
                return page
            except httpx.RequestError as exc:
                page.detail = f"the server could not be reached ({type(exc).__name__})"
                return page

            try:
                if response.is_redirect:
                    location = response.headers.get("location", "")
                    if not location:
                        page.detail = f"HTTP {response.status_code} with no destination"
                        return page
                    target = str(httpx.URL(current).join(location))
                    hop_verdict = check_url(target)
                    if not hop_verdict:
                        page.status = "skipped"
                        page.detail = (f"redirect to a disallowed address was refused: "
                                       f"{hop_verdict.reason}")
                        return page
                    current = target
                    continue

                if response.status_code >= 400:
                    page.detail = f"the server returned HTTP {response.status_code}"
                    return page

                content_type = response.headers.get("content-type", "")
                kind = _classify(content_type)
                page.content_type = content_type
                page.final_url = str(response.url)

                if kind == "other":
                    page.status = "skipped"
                    page.detail = (f"content type '{content_type.split(';')[0] or 'unknown'}'"
                                   " is not readable text")
                    return page

                data, truncated = await _read_capped(response, max_bytes)
                page.bytes_read = len(data)
            finally:
                await response.aclose()

            if kind == "pdf":
                text, problem = pdf_to_text(data, settings.RESEARCH_MAX_PDF_PAGES)
                if not text:
                    page.status = "skipped"
                    page.detail = problem
                    return page
                page.text = text[:max_chars]
                page.title = ""
            elif kind == "html":
                decoded = _decode(data, response.headers.get("content-type", ""))
                text, title = html_to_text(decoded)
                page.text = text[:max_chars]
                page.title = title
            else:
                page.text = _decode(data, content_type)[:max_chars]

            if not page.text.strip():
                page.status = "skipped"
                page.detail = "the page contained no readable text"
                return page

            page.status = "fetched"
            page.detail = "truncated at the size limit" if truncated else ""
            return page

        page.detail = f"more than {_MAX_REDIRECTS} redirects"
        return page
    finally:
        if owns_client:
            await client.aclose()


def _decode(data: bytes, content_type: str) -> str:
    """Decode bytes using the declared charset, then the usual suspects."""
    match = re.search(r"charset=([\w-]+)", content_type or "", re.IGNORECASE)
    encodings = [match.group(1)] if match else []
    encodings += ["utf-8", "cp1252", "latin-1"]
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


async def fetch_pages(urls: List[str], *, concurrency: int = 4,
                      max_chars: Optional[int] = None) -> Dict[str, FetchedPage]:
    """Fetch several pages at once, bounded.

    Concurrency is bounded because this opens connections to third-party servers; a
    research agent that fires twenty simultaneous requests at one domain is
    indistinguishable from a crawler being rude.
    """
    unique = list(dict.fromkeys(u for u in urls if u))
    if not unique:
        return {}

    semaphore = asyncio.Semaphore(max(1, concurrency))
    timeout = httpx.Timeout(settings.RESEARCH_FETCH_TIMEOUT,
                            connect=min(8.0, settings.RESEARCH_FETCH_TIMEOUT))

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        async def one(target: str) -> Tuple[str, FetchedPage]:
            async with semaphore:
                try:
                    return target, await fetch_page(target, client=client,
                                                    max_chars=max_chars)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Fetching %s raised %s", target, exc)
                    return target, FetchedPage(
                        url=target, status="failed",
                        detail=f"an unexpected error occurred ({type(exc).__name__})")

        results = await asyncio.gather(*(one(u) for u in unique))
    return dict(results)
