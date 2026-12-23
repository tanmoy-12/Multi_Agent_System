"""Shared provider plumbing: typed errors and a uniform call wrapper."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

#: Error codes a provider can report. Kept small and stable: the agent turns them into
#: user-facing limitations, and a free-text message is no basis for that decision.
ERROR_CODES = (
    "invalid_api_key",     # the key was rejected; the user must fix configuration
    "rate_limited",        # back off and try later
    "quota_exhausted",     # the plan's allowance is spent
    "timeout",
    "network_error",       # the host could not be reached at all
    "provider_error",      # the service answered with an error
    "invalid_response",    # the service answered with something unparseable
    "not_configured",      # no key, so this provider was never attempted
)


class ProviderError(Exception):
    def __init__(self, provider: str, code: str, message: str,
                 causes: Optional[List[Dict[str, str]]] = None):
        super().__init__(message)
        self.provider = provider
        self.code = code if code in ERROR_CODES else "provider_error"
        self.message = message
        self.causes = causes or []

    def as_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"provider": self.provider, "code": self.code,
                                   "message": self.message}
        if self.causes:
            payload["causes"] = self.causes
        return payload


@dataclass
class ProviderOutcome:
    """What one provider produced, successfully or not."""
    items: List[Any] = field(default_factory=list)
    providers_used: List[str] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def http_error(provider: str, error: httpx.HTTPStatusError) -> ProviderError:
    """Translate an HTTP status into an actionable code.

    The distinction that matters is 401/403 against 429: the first means the operator
    must change a key, the second means wait. Collapsing them, as a generic handler
    does, sends the user to the wrong fix.
    """
    status = error.response.status_code
    if status in (401, 403):
        return ProviderError(provider, "invalid_api_key",
                             f"{provider} rejected the configured API key "
                             f"(HTTP {status}).")
    if status == 429:
        return ProviderError(provider, "rate_limited",
                             f"{provider} rate limit reached (HTTP 429).")
    if status == 402:
        return ProviderError(provider, "quota_exhausted",
                             f"{provider} reports the account's quota is spent.")
    return ProviderError(provider, "provider_error",
                         f"{provider} returned HTTP {status}.")


def request_error(provider: str, error: Exception) -> ProviderError:
    if isinstance(error, (httpx.TimeoutException, asyncio.TimeoutError)):
        return ProviderError(provider, "timeout", f"{provider} did not respond in time.")
    if isinstance(error, httpx.RequestError):
        return ProviderError(provider, "network_error",
                             f"{provider} could not be reached: {error}.")
    return ProviderError(provider, "invalid_response",
                         f"{provider} returned a response that could not be read.")


async def provider_call(fn: Callable[..., Awaitable[List[Any]]], *args,
                        timeout: Optional[float] = None) -> ProviderOutcome:
    """Run one provider, converting any failure into a reported error.

    A provider that fails must never take the research run down with it: with five back
    ends configured, one being rate-limited is normal operation.
    """
    name = getattr(fn, "provider_name", getattr(fn, "__name__", "provider"))
    try:
        if timeout:
            items = await asyncio.wait_for(fn(*args), timeout=timeout)
        else:
            items = await fn(*args)
        return ProviderOutcome(items=list(items or []), providers_used=[name])
    except ProviderError as error:
        logger.info("Provider %s failed: %s", name, error.message)
        return ProviderOutcome(errors=[error.as_dict()])
    except asyncio.TimeoutError:
        return ProviderOutcome(errors=[ProviderError(
            name, "timeout", f"{name} exceeded the {timeout}s search budget."
        ).as_dict()])
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - a provider must not crash the run
        logger.warning("Provider %s raised %s: %s", name, type(exc).__name__, exc)
        return ProviderOutcome(errors=[ProviderError(
            name, "provider_error", f"{name} failed: {type(exc).__name__}."
        ).as_dict()])
