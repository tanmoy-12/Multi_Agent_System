"""Backwards-compatible import path for the reasoning agent.

The agent now lives in ``multi_agent_brain.agents.reasoning``, a package rather than a
single module, because it carries the deterministic engines, the planner, the verifier
and the effort profiles. This shim keeps ``from multi_agent_brain.agents.reasoning_agent
import ReasoningAgent`` working, since ``reasoning_agent`` is also the default value of
``TaskExecutionDetail.agent_type`` and appears throughout existing plans and tests.

The previous keyword-matching stub is kept, unused, at
``agents/legacy_stubs/reasoning_agent_stub.py`` for reference.
"""
from .reasoning import ReasoningAgent

__all__ = ["ReasoningAgent"]
