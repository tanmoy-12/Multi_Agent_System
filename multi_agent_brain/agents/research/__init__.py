"""The research agent package.

Searches the live web and the open academic indexes, reads the pages it finds, and
answers with citations that are verified against the sources' own text before the
answer is shown.
"""
from .citations import CitationReport, CitationVerifier, CitedAnswer
from .depth import DEFAULT_DEPTH, VALID_DEPTHS, DepthProfile, normalize_depth, profile_for
from .planner import (
    ResearchPlan, build_plan, needs_live_information, wants_scholarship)
from .research_agent import OUTPUT_CONTRACT_VERSION, ResearchAgent
from .sources import (
    Source, credibility, dedupe_sources, rank_sources, relevance)

__all__ = [
    "ResearchAgent", "OUTPUT_CONTRACT_VERSION",
    "Source", "credibility", "dedupe_sources", "rank_sources", "relevance",
    "CitationVerifier", "CitationReport", "CitedAnswer",
    "DepthProfile", "normalize_depth", "profile_for", "DEFAULT_DEPTH", "VALID_DEPTHS",
    "ResearchPlan", "build_plan", "needs_live_information", "wants_scholarship",
]
