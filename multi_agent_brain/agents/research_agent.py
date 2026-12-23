"""Compatibility shim.

The research agent moved into the ``research`` package when it grew from a mock into
the real thing. Anything importing ``multi_agent_brain.agents.research_agent`` keeps
working; the previous stub is kept in ``legacy_stubs/`` for reference.
"""
from .research import ResearchAgent

__all__ = ["ResearchAgent"]
