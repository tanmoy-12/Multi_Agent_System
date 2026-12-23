"""The tools, and the one list of what exists.

``TOOL_IDS`` is derived from the tool classes themselves rather than written out by
hand. A hand-written list drifts, and it drifted: the planner offered the model a
``webpage_reader`` tool that was never built, the model duly asked for it on a news
task, and the scheduler's agent selector -- which treats required tools as a hard
gate -- then found that no agent supported it and routed the task nowhere. The run
died with "No capable agent found" for a task any agent could have done.

Nothing here imports agents, planning or the scheduler, so this module is safe to
import from any of them.
"""
from .base import BaseTool
from .registry import ToolRegistry
from .web_search import WebSearchTool
from .web_fetch import WebFetchTool
from .file_reader import FileReaderTool
from .file_writer import FileWriterTool
from .file_search import FileSearchTool
from .python_executor import PythonExecutorTool
from .python_test_runner import PythonTestRunnerTool
from .code_runner import CodeRunnerTool
from .document_export import DocumentExportTool
from .chart_renderer import ChartRendererTool
from .sql_query import SqlQueryTool
from .calculator import CalculatorTool
from .current_datetime import CurrentDateTimeTool
from .table_convert import TableConvertTool
from .archive_tools import ArchiveExtractTool
from .pdf_toolkit import PdfToolkitTool

#: Every tool class the system builds. Add a tool here and it becomes visible to the
#: registry, to the planner's vocabulary and to the agent selector at once.
TOOL_CLASSES = (
    # Reaching the world
    WebSearchTool,
    WebFetchTool,
    # Files
    FileReaderTool,
    FileWriterTool,
    FileSearchTool,
    # Running code
    PythonExecutorTool,
    PythonTestRunnerTool,
    CodeRunnerTool,
    # Producing something a person can open
    DocumentExportTool,
    ChartRendererTool,
    TableConvertTool,
    PdfToolkitTool,
    # Getting at what was handed over
    ArchiveExtractTool,
    # Computing an answer rather than guessing one
    SqlQueryTool,
    CalculatorTool,
    CurrentDateTimeTool,
)


def _mcp_tools() -> list:
    """A gateway tool for every declared MCP server.

    Imported inside the function rather than at module scope: ``mcp.gateway``
    imports ``tools.base``, and doing it at import time would make the cycle
    depend on which module a caller happened to touch first. A failure to load
    the MCP layer at all is survived -- the native tools are the ones agents
    cannot work without, and losing all fifteen because a catalogue entry is
    malformed would be the wrong trade.
    """
    try:
        from ..mcp.gateway import build_mcp_tools
        return build_mcp_tools()
    except Exception:  # noqa: BLE001
        import logging
        logging.getLogger(__name__).exception(
            "the MCP servers could not be loaded; continuing without them")
        return []


def build_tool_registry(include_mcp: bool = True) -> ToolRegistry:
    """A registry holding one instance of every tool.

    MCP servers are included by default and appear as one tool each. They are
    registered even when unconfigured, because a tool that says "set
    JIRA_BASE_URL in .env" tells the person what to do, while a missing tool
    makes the planner route the task elsewhere and answer confidently from the
    wrong source.
    """
    registry = ToolRegistry()
    for tool_class in TOOL_CLASSES:
        registry.register(tool_class())
    if include_mcp:
        for tool in _mcp_tools():
            registry.register(tool)
    return registry


def _tool_ids() -> tuple:
    # tool_id is set on the instance in every tool here, so the classes are
    # instantiated once at import to read it. They are cheap: no tool does work in
    # __init__, and the sandbox backend is resolved lazily at call time.
    native = [tool_class().tool_id for tool_class in TOOL_CLASSES]
    # The MCP server ids are *declared* in the catalogue, not discovered from a
    # running server, precisely so this list is the same on every run. A server
    # that will not start must be a tool error at call time, never a task that
    # routes nowhere -- which is the failure this module's docstring is about.
    try:
        from ..mcp.catalog import all_servers
        native.extend(spec.tool_id for spec in all_servers())
    except Exception:  # noqa: BLE001 - see _mcp_tools
        pass
    return tuple(sorted(set(native)))


#: The id of every tool that exists. The planner offers exactly these to the model,
#: and the agent selector gates on exactly these.
TOOL_IDS = _tool_ids()

def describe_tools(include_mcp: bool = True) -> list:
    """Every tool's schema, for a planner, an agent or an MCP bridge."""
    described = [tool_class().describe() for tool_class in TOOL_CLASSES]
    if include_mcp:
        described.extend(tool.describe() for tool in _mcp_tools())
    return described


__all__ = [
    "BaseTool", "ToolRegistry", "TOOL_CLASSES", "TOOL_IDS", "build_tool_registry",
    "describe_tools",
    "WebSearchTool", "WebFetchTool", "FileReaderTool", "FileWriterTool",
    "FileSearchTool", "PythonExecutorTool", "PythonTestRunnerTool",
    "DocumentExportTool", "ChartRendererTool", "SqlQueryTool", "CalculatorTool",
    "CurrentDateTimeTool",
]
