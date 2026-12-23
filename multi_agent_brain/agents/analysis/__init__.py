"""Data Analysis Agent package."""
from .analysis_agent import DataAnalysisAgent
from .analytics import analyze_dataframe, combine_tables, json_safe
from .grounding import NarrativePayload, NumericGuard, collect_numbers
from .insights import Finding, derive_findings, findings_to_dicts
from .query import DirectAnswer, answer_directly
from .reporting import build_report
from .tabular import (
    TABULAR_EXTENSIONS, Table, TabularError, TabularLimits, load_tables,
)

__all__ = [
    "DataAnalysisAgent",
    "analyze_dataframe", "combine_tables", "json_safe",
    "NarrativePayload", "NumericGuard", "collect_numbers",
    "Finding", "derive_findings", "findings_to_dicts",
    "DirectAnswer", "answer_directly",
    "build_report",
    "TABULAR_EXTENSIONS", "Table", "TabularError", "TabularLimits", "load_tables",
]
