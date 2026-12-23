"""Discovery back ends: web search engines and academic indexes.

Every provider returns a :class:`~..sources.Source` list and raises
:class:`ProviderError` on failure, so the agent can report *which* back end failed and
why instead of showing an empty result list and leaving the user to guess.
"""
from .base import ProviderError, ProviderOutcome, provider_call
from .web import WEB_PROVIDERS, web_search
from .academic import ACADEMIC_PROVIDERS, academic_search

__all__ = [
    "ProviderError", "ProviderOutcome", "provider_call",
    "WEB_PROVIDERS", "web_search", "ACADEMIC_PROVIDERS", "academic_search",
]
