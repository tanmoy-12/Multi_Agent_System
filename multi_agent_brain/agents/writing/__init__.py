"""The writing agent: the other agents' verified output, as one document."""
from .composer import compose, compose_brief, compose_report, compose_summary
from .findings import (
    Bibliography, Finding, SourceRef, build_bibliography, finding_from_upstream,
    findings_from_inputs,
)
from .grounding import NarrativeCheck, NarrativeGuard, collect_supported_values
from .ledger import Ledger, OutstandingItem, build_ledger, deduplicate_outstanding
from .style import WritingStyle, normalize_format, normalize_mode, style_for
from .writing_agent import WritingAgent

__all__ = [
    "WritingAgent",
    "Finding", "SourceRef", "Bibliography", "build_bibliography",
    "finding_from_upstream", "findings_from_inputs",
    "Ledger", "OutstandingItem", "build_ledger", "deduplicate_outstanding",
    "NarrativeGuard", "NarrativeCheck", "collect_supported_values",
    "WritingStyle", "style_for", "normalize_mode", "normalize_format",
    "compose", "compose_report", "compose_summary", "compose_brief",
]
