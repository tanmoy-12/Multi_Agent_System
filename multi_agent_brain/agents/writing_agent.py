"""Backwards-compatible import path.

The writing agent lives in ``agents/writing/`` now, as the other built agents do.
Existing imports of ``agents.writing_agent`` keep working.
"""
from .writing import WritingAgent

__all__ = ["WritingAgent"]
