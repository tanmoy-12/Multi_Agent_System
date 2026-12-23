"""URL safety and canonicalisation for anything this agent fetches.

A research agent follows links chosen by a search engine and, indirectly, by whoever
wrote the pages it reads. That makes every fetch an opportunity for server-side request
forgery: a result pointing at ``http://169.254.169.254/`` or ``http://localhost:11434``
would have this process read the machine's own cloud metadata or its Ollama daemon and
paste the contents into a report.

So a URL is checked before it is opened, and **again after every redirect**, because a
public hostname is free to redirect to a private one. The submission validated only the
first URL and then disabled redirects entirely, which closed the hole by breaking the
feature: a 301 returned no content and the source was silently recorded as empty.

The check resolves the hostname and rejects any address that is not globally routable.
That leaves a narrow DNS-rebinding window between this resolution and the connection,
which is documented rather than papered over; closing it means pinning the connection to
the resolved address, which httpx cannot do without a custom transport.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from typing import Optional, Set
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

#: Hostnames that never belong in a research citation.
_BLOCKED_HOSTS = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})

#: Suffixes used for machine-local and private network discovery.
_BLOCKED_SUFFIXES = (".local", ".localhost", ".internal", ".intranet", ".home.arpa")

#: Only these schemes are ever opened. file:// and data:// would read local disk.
_ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Query parameters that identify a visitor or a campaign rather than a document.
#: Stripping them means two links to the same article deduplicate instead of both being
#: fetched, cited and counted as independent corroboration.
_TRACKING_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
    "utm_name", "utm_reader", "utm_brand", "utm_social", "utm_social-type",
    "fbclid", "gclid", "gclsrc", "dclid", "msclkid", "twclid", "igshid", "mc_cid",
    "mc_eid", "ref", "ref_src", "referrer", "source", "spm", "scid", "yclid",
    "_hsenc", "_hsmi", "hsctatracking", "vero_id", "wickedid", "oly_enc_id",
})


@dataclass(frozen=True)
class UrlVerdict:
    allowed: bool
    reason: str = ""

    def __bool__(self) -> bool:  # lets callers write `if verdict:`
        return self.allowed


def _host_is_blocked(host: str) -> Optional[str]:
    if host in _BLOCKED_HOSTS:
        return f"'{host}' is a loopback name"
    for suffix in _BLOCKED_SUFFIXES:
        if host.endswith(suffix):
            return f"'{host}' is a machine-local name"
    return None


def _address_is_public(raw: str) -> bool:
    """True only for a globally routable address.

    ``is_global`` already excludes loopback, link-local (169.254.0.0/16, which carries
    cloud instance metadata), RFC1918 private ranges, multicast and reserved space, so it
    is checked rather than reimplemented. IPv4-mapped IPv6 addresses are unwrapped first,
    because ``::ffff:127.0.0.1`` reports itself as global otherwise.
    """
    try:
        address = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if getattr(address, "ipv4_mapped", None) is not None:
        address = address.ipv4_mapped
    return bool(address.is_global)


def check_url(url: str, *, resolve: bool = True) -> UrlVerdict:
    """Decide whether this process may open ``url``."""
    if not url or not isinstance(url, str):
        return UrlVerdict(False, "no URL was supplied")

    try:
        parts = urlsplit(url.strip())
    except ValueError as exc:
        return UrlVerdict(False, f"the URL could not be parsed: {exc}")

    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        return UrlVerdict(False, f"scheme '{parts.scheme or 'none'}' is not http or https")

    # Credentials in a URL are a redirect-laundering trick and are never needed here.
    if parts.username or parts.password:
        return UrlVerdict(False, "the URL carries embedded credentials")

    host = (parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        return UrlVerdict(False, "the URL has no hostname")

    blocked = _host_is_blocked(host)
    if blocked:
        return UrlVerdict(False, blocked)

    try:
        port = parts.port
    except ValueError:
        return UrlVerdict(False, "the URL has an invalid port")

    # A literal IP needs no DNS lookup, and must be checked even when resolution is off.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not _address_is_public(host):
            return UrlVerdict(False, f"{host} is not a public address")
        return UrlVerdict(True)

    if not resolve:
        return UrlVerdict(True)

    try:
        infos = socket.getaddrinfo(host, port or (443 if parts.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        return UrlVerdict(False, f"'{host}' could not be resolved ({exc.strerror or exc})")
    except OSError as exc:
        return UrlVerdict(False, f"'{host}' could not be resolved ({exc})")

    if not infos:
        return UrlVerdict(False, f"'{host}' resolved to no addresses")

    # Every address must be public. A name that resolves to one public and one private
    # address is a rebinding attempt, and which one gets connected to is not ours to pick.
    for info in infos:
        if not _address_is_public(info[4][0]):
            return UrlVerdict(False, f"'{host}' resolves to the non-public address {info[4][0]}")

    return UrlVerdict(True)


def canonical_url(url: str) -> str:
    """A stable key for the same document reached by different links.

    Lowercases the host, drops the fragment and tracking parameters, removes a default
    port and a bare trailing slash. The path's case is preserved: it is case-sensitive on
    most servers, and folding it would merge two genuinely different pages.
    """
    if not url:
        return ""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip().lower()

    host = (parts.hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    try:
        port = parts.port
    except ValueError:
        port = None
    default_port = 443 if parts.scheme.lower() == "https" else 80
    netloc = host if port in (None, default_port) else f"{host}:{port}"

    query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                       if k.lower() not in _TRACKING_PARAMS])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), netloc, path, query, ""))


def registrable_host(url: str) -> str:
    """The host, without ``www.``, used to spot several citations to one site.

    This is not a public-suffix implementation: ``bbc.co.uk`` and ``news.bbc.co.uk``
    stay distinct. It exists to report source concentration, not to make trust decisions.
    """
    try:
        host = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def hosts_of(urls) -> Set[str]:
    return {h for h in (registrable_host(u) for u in urls) if h}
