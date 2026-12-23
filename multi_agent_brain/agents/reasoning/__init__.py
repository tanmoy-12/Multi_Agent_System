"""Reasoning agent: deterministic reasoning with an advisory language model.

The engines compute; the model only explains. Every figure and every logical verdict is
produced by SymPy, NetworkX or NumPy and then independently recomputed by the verifier,
so a wrong model never becomes a wrong answer.

Three effort modes (low, medium, high) trade explanation and self-checking against load
on the shared local model server. See effort.py: low makes no model calls at all.
"""
from .effort import DEFAULT_EFFORT, PROFILES, VALID_EFFORTS, EffortProfile, profile_for
from .reasoning_agent import ReasoningAgent

__all__ = [
    "ReasoningAgent",
    "EffortProfile",
    "PROFILES",
    "VALID_EFFORTS",
    "DEFAULT_EFFORT",
    "profile_for",
]
