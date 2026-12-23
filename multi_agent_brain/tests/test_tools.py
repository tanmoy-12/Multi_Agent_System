"""Tests for the tool layer.

Offline by design: no test here reaches the network. The two tools that do
(web_search, web_fetch) are covered for argument validation and for the guard that
refuses a private address, which is the part worth protecting.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest

from multi_agent_brain.tools import (TOOL_CLASSES, TOOL_IDS, build_tool_registry,
                                     describe_tools)
from multi_agent_brain.tools.base import ERROR_TYPES, BaseTool, tool_error
from multi_agent_brain.tools._markdown import parse, strip_inline
from multi_agent_brain.runtime import build_agent_registry


@pytest.fixture
def registry():
    return build_tool_registry()


# ============================================================ the contract

class TestToolContract:
    def test_every_tool_declares_a_schema(self):
        for tool_class in TOOL_CLASSES:
            tool = tool_class()
            schema = tool.parameters
            assert isinstance(schema, dict), tool.tool_id
            assert schema.get("type") == "object", tool.tool_id
            assert isinstance(schema.get("properties"), dict), tool.tool_id

    def test_every_declared_property_is_documented_and_typed(self):
        for tool_class in TOOL_CLASSES:
            tool = tool_class()
            for name, spec in tool.parameters.get("properties", {}).items():
                assert spec.get("description"), f"{tool.tool_id}.{name} has no description"
                assert spec.get("type"), f"{tool.tool_id}.{name} has no type"

    def test_required_arguments_exist_as_properties(self):
        for tool_class in TOOL_CLASSES:
            tool = tool_class()
            properties = tool.parameters.get("properties", {})
            for name in tool.parameters.get("required", []):
                assert name in properties, f"{tool.tool_id} requires undeclared {name}"

    def test_ids_are_unique_and_registry_matches(self, registry):
        ids = [t().tool_id for t in TOOL_CLASSES]
        assert len(ids) == len(set(ids))
        assert set(registry.tools) == set(TOOL_IDS)

    def test_describe_is_serialisable(self):
        import json
        json.dumps(describe_tools())  # an MCP bridge has to send this over a wire

    def test_tool_error_rejects_an_unknown_error_type(self):
        assert tool_error("x", "NONSENSE")["error_type"] == "EXECUTION_ERROR"
        for code in ERROR_TYPES:
            assert tool_error("x", code)["error_type"] == code


class TestArgumentValidation:
    class _Probe(BaseTool):
        tool_id, name, description = "probe", "Probe", "test double"
        parameters = {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "d"},
                "count": {"type": "integer", "description": "d"},
                "flag": {"type": "boolean", "description": "d"},
                "mode": {"type": "string", "enum": ["a", "b"], "description": "d"},
            },
            "required": ["text"],
        }

        async def execute(self, arguments):
            return {"ok": True, "got": arguments}

    @pytest.mark.asyncio
    async def test_a_valid_call_reaches_execute(self):
        result = await self._Probe()({"text": "hi", "count": 2, "mode": "a"})
        assert result["ok"]

    @pytest.mark.asyncio
    async def test_a_missing_required_argument_is_refused_before_execute(self):
        result = await self._Probe()({"count": 1})
        assert result["error_type"] == "INPUT_ERROR"
        assert "text" in result["error"]

    @pytest.mark.asyncio
    async def test_a_wrong_type_is_named(self):
        result = await self._Probe()({"text": "hi", "count": "two"})
        assert "count" in result["error"] and "integer" in result["error"]

    @pytest.mark.asyncio
    async def test_a_boolean_is_not_accepted_as_a_number(self):
        # bool subclasses int in Python, so a naive isinstance check lets this past.
        result = await self._Probe()({"text": "hi", "count": True})
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_an_enum_is_enforced(self):
        result = await self._Probe()({"text": "hi", "mode": "z"})
        assert "mode" in result["error"]

    @pytest.mark.asyncio
    async def test_unknown_arguments_are_ignored_not_rejected(self):
        result = await self._Probe()({"text": "hi", "whatever": 1})
        assert result["ok"]


# ============================================================ calculator

class TestCalculator:
    @pytest.mark.asyncio
    async def test_arithmetic_is_exact(self, registry):
        assert (await registry.get("calculator")(
            {"expression": "2*(3+4)**2"}))["result"] == "98"

    @pytest.mark.asyncio
    async def test_an_exact_answer_comes_with_a_decimal(self, registry):
        result = await registry.get("calculator")({"expression": "sqrt(2)"})
        assert result["result"] == "sqrt(2)"
        assert abs(result["numeric"] - 1.4142135623) < 1e-8

    @pytest.mark.asyncio
    async def test_calculus_and_algebra(self, registry):
        calc = registry.get("calculator")
        derivative = await calc({"expression": "x**3 + 2*x", "mode": "derivative"})
        assert derivative["result"].replace(" ", "") == "3*x**2+2"
        solved = await calc({"expression": "x**2 - 5*x + 6", "mode": "solve"})
        assert solved["solutions"] == ["2", "3"]

    @pytest.mark.asyncio
    async def test_dunder_access_is_refused(self, registry):
        result = await registry.get("calculator")(
            {"expression": "__import__('os').system('echo hi')"})
        assert result["error_type"] == "BLOCKED"

    @pytest.mark.asyncio
    async def test_nonsense_is_an_input_error_not_a_crash(self, registry):
        result = await registry.get("calculator")({"expression": "2 +* 3"})
        assert result["error_type"] == "INPUT_ERROR"


# ============================================================ sql_query

@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(
        "region,units,price\nnorth,10,2.5\nsouth,5,3.0\nnorth,7,2.0\n",
        encoding="utf-8")
    return path


class TestSqlQuery:
    @pytest.mark.asyncio
    async def test_a_csv_becomes_a_table_named_after_it(self, registry, csv_file):
        result = await registry.get("sql_query")({
            "query": "SELECT region, SUM(units) total FROM orders GROUP BY region "
                     "ORDER BY total DESC",
            "files": [str(csv_file)]})
        assert result["columns"] == ["region", "total"]
        assert result["rows"][0]["region"] == "north"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("statement", [
        "DROP TABLE orders",
        "DELETE FROM orders",
        "INSERT INTO orders VALUES ('x', 1, 1)",
        "UPDATE orders SET units = 0",
        "CREATE TABLE evil (a)",
    ])
    async def test_writes_are_denied_by_the_engine(self, registry, csv_file, statement):
        # Denied by sqlite3's authorizer, not by scanning the text: a blocklist of
        # words is defeated by a comment or a second statement.
        result = await registry.get("sql_query")(
            {"query": statement, "files": [str(csv_file)]})
        assert result["error_type"] == "BLOCKED"

    @pytest.mark.asyncio
    async def test_a_ragged_row_does_not_abort_the_load(self, registry, tmp_path):
        path = tmp_path / "ragged.csv"
        path.write_text("a,b\n1,2\n3,4,5\n6\n", encoding="utf-8")
        result = await registry.get("sql_query")(
            {"query": "SELECT COUNT(*) n FROM ragged", "files": [str(path)]})
        assert result["rows"][0]["n"] == 3

    @pytest.mark.asyncio
    async def test_json_objects_load_too(self, registry, tmp_path):
        path = tmp_path / "people.json"
        path.write_text('[{"name":"ana","age":30},{"name":"bo","age":41}]',
                        encoding="utf-8")
        result = await registry.get("sql_query")(
            {"query": "SELECT name FROM people WHERE age > 35", "files": [str(path)]})
        assert result["rows"] == [{"name": "bo"}]

    @pytest.mark.asyncio
    async def test_a_missing_file_is_not_found(self, registry):
        result = await registry.get("sql_query")(
            {"query": "SELECT 1", "files": ["nope.csv"]})
        assert result["error_type"] == "NOT_FOUND"


# ============================================================ chart_renderer

class TestChartRenderer:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("chart_type", ["line", "bar", "barh", "scatter", "pie",
                                            "histogram", "area", "box"])
    async def test_every_chart_type_writes_a_png(self, registry, tmp_path, chart_type):
        result = await registry.get("chart_renderer")({
            "chart_type": chart_type, "values": [3, 1, 4, 1, 5],
            "labels": ["a", "b", "c", "d", "e"],
            "output_dir": str(tmp_path), "filename": chart_type})
        assert "error" not in result, result
        assert result["bytes"] > 1000
        with open(result["path"], "rb") as fh:
            assert fh.read(8) == b"\x89PNG\r\n\x1a\n"

    @pytest.mark.asyncio
    async def test_non_numeric_values_are_refused_with_the_offender_named(
            self, registry, tmp_path):
        result = await registry.get("chart_renderer")(
            {"values": [1, "banana"], "output_dir": str(tmp_path)})
        assert result["error_type"] == "INPUT_ERROR"
        assert "banana" in result["error"]

    @pytest.mark.asyncio
    async def test_several_series_plot_together(self, registry, tmp_path):
        result = await registry.get("chart_renderer")({
            "chart_type": "line", "series": {"a": [1, 2, 3], "b": [3, 2, 1]},
            "output_dir": str(tmp_path), "filename": "multi"})
        assert result["series"] == ["a", "b"] and result["points"] == 6

    @pytest.mark.asyncio
    async def test_nothing_to_plot_is_an_input_error(self, registry, tmp_path):
        result = await registry.get("chart_renderer")({"output_dir": str(tmp_path)})
        assert result["error_type"] == "INPUT_ERROR"


# ============================================================ document_export

SAMPLE = """# Quarterly Report

Revenue rose to **1,250,000 USD**. The derivative of x**3 + 2*x is 3*x**2 + 2.

## Detail

- North grew 12%
- South was flat

| Region | Units |
|---|---|
| North | 120 |
| South | 95 |

> Figures are unaudited.
"""


class TestDocumentExport:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("fmt", ["pdf", "docx", "xlsx", "html", "txt", "md"])
    async def test_every_format_writes_a_real_file(self, registry, tmp_path, fmt):
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": fmt, "filename": "report",
             "output_dir": str(tmp_path)})
        assert "error" not in result, result
        assert result["bytes"] > 0
        assert result["path"].endswith(f".{fmt}")

    @pytest.mark.asyncio
    async def test_the_pdf_opens_and_keeps_its_text(self, registry, tmp_path):
        import pymupdf
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": "pdf", "output_dir": str(tmp_path)})
        with pymupdf.open(result["path"]) as doc:
            text = "\n".join(page.get_text() for page in doc)
        assert "Quarterly Report" in text
        assert "1,250,000 USD" in text
        # The exponents must survive: a naive markdown reader pairs the ** in
        # x**3 ... 3*x**2 as bold and deletes them.
        assert "x**3" in text and "3*x**2" in text

    @pytest.mark.asyncio
    async def test_the_docx_opens_with_headings_and_a_table(self, registry, tmp_path):
        import docx
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": "docx", "output_dir": str(tmp_path)})
        document = docx.Document(result["path"])
        styles = {p.style.name for p in document.paragraphs if p.text.strip()}
        assert "Heading 1" in styles and "List Bullet" in styles
        assert len(document.tables) == 1
        assert document.tables[0].rows[0].cells[0].text == "Region"

    @pytest.mark.asyncio
    async def test_the_pdf_table_is_a_grid_that_can_be_read_back(
            self, registry, tmp_path):
        """A table drawn as "North  |  120" text is one this system can write

        and not read: a PDF table is located by its ruling lines. Writing a
        real grid is also the difference between a document and a paste."""
        import pymupdf
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": "pdf", "output_dir": str(tmp_path)})
        with pymupdf.open(result["path"]) as doc:
            tables = [t.extract() for page in doc
                      for t in page.find_tables().tables]
        assert len(tables) == 1
        assert tables[0][0] == ["Region", "Units"]
        assert ["North", "120"] in tables[0]

    @pytest.mark.asyncio
    async def test_a_table_wider_than_the_page_stays_on_the_page(
            self, registry, tmp_path):
        """Columns are scaled to fit rather than run off the right edge."""
        import pymupdf
        header = " | ".join(f"a_long_column_name_{i}" for i in range(8))
        divider = " | ".join("---" for _ in range(8))
        row = " | ".join(f"value_{i}" for i in range(8))
        content = f"# Wide\n\n| {header} |\n| {divider} |\n| {row} |\n"
        result = await registry.get("document_export")(
            {"content": content, "format": "pdf", "output_dir": str(tmp_path)})
        with pymupdf.open(result["path"]) as doc:
            page = doc[0]
            overflowing = [b for b in page.get_text("blocks")
                           if b[2] > page.rect.width - 1]
        assert not overflowing

    @pytest.mark.asyncio
    async def test_a_long_table_repeats_its_header_on_the_next_page(
            self, registry, tmp_path):
        """Figures under a header that was left on the previous page say

        nothing about what they measure."""
        import pymupdf
        rows = "".join(f"| region_{i} | {i} |\n" for i in range(90))
        content = f"# Long\n\n| region | units |\n| --- | --- |\n{rows}"
        result = await registry.get("document_export")(
            {"content": content, "format": "pdf", "output_dir": str(tmp_path)})
        with pymupdf.open(result["path"]) as doc:
            assert doc.page_count > 1
            for page in doc:
                assert "region" in page.get_text()

    @pytest.mark.asyncio
    async def test_the_xlsx_has_a_sheet_for_the_text_and_one_per_table(
            self, registry, tmp_path):
        import openpyxl
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": "xlsx", "output_dir": str(tmp_path)})
        book = openpyxl.load_workbook(result["path"])
        assert len(book.sheetnames) == 2
        sheet = book[book.sheetnames[1]]
        assert [c.value for c in sheet[1]] == ["Region", "Units"]

    @pytest.mark.asyncio
    async def test_xlsx_figures_are_numbers_not_text(self, registry, tmp_path):
        """A spreadsheet of strings cannot be summed, which is the one thing

        the person asked for a spreadsheet to do."""
        import openpyxl
        content = ("# Totals\n\n| item | amount | share |\n| --- | --- | --- |\n"
                   "| a | 1,240 | 12% |\n| b | $98.50 | 7.5% |\n")
        result = await registry.get("document_export")(
            {"content": content, "format": "xlsx", "output_dir": str(tmp_path)})
        book = openpyxl.load_workbook(result["path"])
        sheet = book[book.sheetnames[1]]
        assert sheet["B2"].value == 1240
        assert sheet["C2"].value == pytest.approx(0.12)
        assert sheet["B3"].value == pytest.approx(98.50)

    @pytest.mark.asyncio
    async def test_the_xlsx_table_header_is_frozen_and_filterable(
            self, registry, tmp_path):
        import openpyxl
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": "xlsx", "output_dir": str(tmp_path)})
        book = openpyxl.load_workbook(result["path"])
        sheet = book[book.sheetnames[1]]
        assert sheet.freeze_panes == "A2"
        assert sheet.auto_filter.ref is not None

    @pytest.mark.asyncio
    async def test_a_long_heading_becomes_a_legal_sheet_name(
            self, registry, tmp_path):
        """Excel refuses a name over 31 characters or holding []:*?/\\ ."""
        import openpyxl
        content = ("## Average order value by region and by quarter, 2024\n\n"
                   "| a | b |\n| --- | --- |\n| 1 | 2 |\n")
        result = await registry.get("document_export")(
            {"content": content, "format": "xlsx", "output_dir": str(tmp_path)})
        book = openpyxl.load_workbook(result["path"])
        for name in book.sheetnames:
            assert len(name) <= 31
            assert not set(name) & set("[]:*?/\\")

    @pytest.mark.asyncio
    async def test_two_tables_under_the_same_heading_get_separate_sheets(
            self, registry, tmp_path):
        import openpyxl
        content = ("## Results\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n\n"
                   "| a | b |\n| --- | --- |\n| 3 | 4 |\n")
        result = await registry.get("document_export")(
            {"content": content, "format": "xlsx", "output_dir": str(tmp_path)})
        book = openpyxl.load_workbook(result["path"])
        assert len(book.sheetnames) == 3
        assert len(set(book.sheetnames)) == 3

    @pytest.mark.asyncio
    async def test_a_document_with_no_table_still_exports_to_xlsx(
            self, registry, tmp_path):
        """Asking for a spreadsheet of a document that has no table should

        hand over the text, not an error."""
        import openpyxl
        result = await registry.get("document_export")(
            {"content": "# Note\n\nJust prose here.", "format": "xlsx",
             "output_dir": str(tmp_path)})
        assert "error" not in result, result
        book = openpyxl.load_workbook(result["path"])
        assert len(book.sheetnames) == 1
        assert "Just prose here." in [c.value for c in book.active["A"]]

    @pytest.mark.asyncio
    async def test_the_narrative_sheet_points_at_the_table_sheets(
            self, registry, tmp_path):
        """The table is not dropped from the story it belongs to; the place it

        sat says where it went."""
        import openpyxl
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": "xlsx", "output_dir": str(tmp_path)})
        book = openpyxl.load_workbook(result["path"])
        text = "\n".join(str(c.value) for c in book[book.sheetnames[0]]["A"]
                         if c.value)
        assert "[table:" in text

    @pytest.mark.asyncio
    async def test_the_extension_is_corrected_to_match_the_format(
            self, registry, tmp_path):
        result = await registry.get("document_export")(
            {"content": "# x", "format": "pdf", "filename": "thing.txt",
             "output_dir": str(tmp_path)})
        assert result["path"].endswith("thing.pdf")

    @pytest.mark.asyncio
    async def test_the_title_defaults_to_the_first_heading(self, registry, tmp_path):
        result = await registry.get("document_export")(
            {"content": SAMPLE, "format": "txt", "output_dir": str(tmp_path)})
        assert result["title"] == "Quarterly Report"


class TestMarkdownParser:
    def test_the_blocks_an_agent_emits_are_recognised(self):
        kinds = [b.kind for b in parse(SAMPLE)]
        for expected in ("heading", "paragraph", "bullets", "table", "quote"):
            assert expected in kinds

    def test_emphasis_does_not_eat_exponents(self):
        assert strip_inline("x**3 + 2*x is 3*x**2") == "x**3 + 2*x is 3*x**2"
        assert strip_inline("this is **bold** here") == "this is bold here"

    def test_crlf_input_parses(self):
        # A document written on Windows arrives with CRLF; a trailing \r breaks
        # patterns anchored with $.
        blocks = parse("# Title\r\n\r\n- one\r\n- two\r\n")
        assert blocks[0].kind == "heading"
        assert blocks[1].items == ["one", "two"]

    def test_a_line_no_branch_claims_still_advances(self):
        # "--- trailing text" is excluded by the paragraph guard but is not a rule.
        assert parse("--- trailing text\n\nafter") is not None


# ============================================================ file_search

class TestFileSearch:
    @pytest.mark.asyncio
    async def test_finds_by_glob(self, registry, tmp_path):
        (tmp_path / "a.csv").write_text("x", encoding="utf-8")
        (tmp_path / "b.txt").write_text("x", encoding="utf-8")
        result = await registry.get("file_search")(
            {"pattern": "*.csv", "root": str(tmp_path)})
        assert result["count"] == 1 and result["results"][0]["name"] == "a.csv"

    @pytest.mark.asyncio
    async def test_finds_by_content_and_reports_the_line(self, registry, tmp_path):
        (tmp_path / "notes.txt").write_text("alpha\nbeta gamma\n", encoding="utf-8")
        (tmp_path / "other.txt").write_text("nothing here\n", encoding="utf-8")
        result = await registry.get("file_search")(
            {"pattern": "*.txt", "root": str(tmp_path), "contains": r"beta\s+gamma"})
        assert result["count"] == 1
        assert result["results"][0]["matches"][0]["line"] == 2

    @pytest.mark.asyncio
    async def test_heavy_directories_are_skipped(self, registry, tmp_path):
        (tmp_path / "venv").mkdir()
        (tmp_path / "venv" / "junk.py").write_text("x", encoding="utf-8")
        (tmp_path / "real.py").write_text("x", encoding="utf-8")
        result = await registry.get("file_search")(
            {"pattern": "*.py", "root": str(tmp_path)})
        assert [r["name"] for r in result["results"]] == ["real.py"]

    @pytest.mark.asyncio
    async def test_a_bad_regex_is_an_input_error(self, registry, tmp_path):
        result = await registry.get("file_search")(
            {"root": str(tmp_path), "contains": "([unclosed"})
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_a_missing_root_is_not_found(self, registry):
        result = await registry.get("file_search")({"root": "/no/such/place/xyz"})
        assert result["error_type"] == "NOT_FOUND"


# ============================================================ network tools

class TestNetworkToolsRefuseUnsafeTargets:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("url", [
        "http://localhost:11434/api/tags",      # the Ollama daemon
        "http://127.0.0.1:8000/",               # the dashboard
        "http://169.254.169.254/latest/meta-data/",  # cloud credentials
        "file:///etc/passwd",
        "ftp://example.com/x",
    ])
    async def test_private_and_non_http_targets_are_blocked(self, registry, url):
        result = await registry.get("web_fetch")({"url": url})
        assert result["error_type"] == "BLOCKED", result

    @pytest.mark.asyncio
    async def test_web_search_validates_before_reaching_the_network(self, registry):
        assert (await registry.get("web_search")({}))["error_type"] == "INPUT_ERROR"
        bad = await registry.get("web_search")({"query": "x", "provider": "bing"})
        assert bad["error_type"] == "INPUT_ERROR"

    def test_web_search_is_no_longer_a_mock(self):
        # It returned a canned Elon Musk sentence for anything mentioning a
        # biography, indistinguishable from a real result at the call site.
        import inspect
        from multi_agent_brain.tools.web_search import WebSearchTool
        source = inspect.getsource(WebSearchTool)
        assert "Elon Musk" not in source
        assert "Mock search results" not in source


# ============================================================ wiring

class TestAgentsCanActuallyReachTheTools:
    def test_every_tool_an_agent_names_exists(self):
        registry = build_tool_registry()
        for agent in build_agent_registry(registry).get_all():
            for tool_id in agent.usable_tools:
                assert registry.get(tool_id) is not None, (
                    f"{agent.agent_id} names {tool_id}, which is not registered")

    def test_the_writing_agent_can_export_a_document(self):
        # The gap that made "...save it in my pc in pdf format" impossible.
        agents = build_agent_registry(build_tool_registry()).agents
        assert "document_export" in agents["writing_agent"].usable_tools

    def test_the_research_agent_can_read_a_page_and_tell_the_date(self):
        agents = build_agent_registry(build_tool_registry()).agents
        usable = agents["research_agent"].usable_tools
        assert "web_fetch" in usable and "current_datetime" in usable

    def test_optional_tools_are_not_required_tools(self):
        # The coding agent fails outright when something in supported_tools is
        # missing, so an optional tool must never land there.
        agents = build_agent_registry(build_tool_registry()).agents
        writing = agents["writing_agent"]
        assert "document_export" in writing.optional_tools
        assert "document_export" not in writing.supported_tools

    def test_no_agent_declares_a_tool_its_code_never_calls(self):
        """A declaration the agent does not honour is a claim the system cannot back.

        The selector routes work to an agent on the strength of its tool list. An
        agent that is handed a tool and ignores it still gets the task -- and then
        does not do the part the tool was for. These are the tools each agent's own
        code looks up in ``context.available_tools``.
        """
        honoured = {
            # code_runner compiles and runs the Java, JavaScript and C/C++
            # programs it writes (agents/coding/coding_agent._execute_other).
            "coding_agent": {"file_reader", "file_writer", "python_executor",
                             "python_test_runner", "git", "code_runner"},
            "data_analysis_agent": {"file_reader", "file_search", "sql_query",
                                    "chart_renderer", "calculator",
                                    "table_convert", "archive_extract"},
            "vision_agent": {"file_reader", "file_search", "pdf_toolkit",
                             "archive_extract"},
            # The MCP gateways are called through agents/integrations.py, which
            # consults a server only when the task names something in it: a
            # repository, an issue key, a channel, a declared API URL.
            "research_agent": {"web_search", "web_fetch", "current_datetime",
                               "github", "jira", "slack", "http_api"},
            "writing_agent": {"file_writer", "document_export"},
            "reasoning_agent": {"current_datetime"},
        }
        for agent in build_agent_registry(build_tool_registry()).get_all():
            declared = set(agent.usable_tools)
            expected = honoured.get(agent.agent_id)
            assert expected is not None, f"{agent.agent_id} is not in this list"
            assert declared == expected, (
                f"{agent.agent_id} declares {sorted(declared)} but its code "
                f"honours {sorted(expected)}")

    def test_every_registered_tool_is_reachable_by_some_agent(self):
        registry = build_tool_registry()
        reachable = {t for agent in build_agent_registry(registry).get_all()
                     for t in agent.usable_tools}
        orphans = set(registry.tools) - reachable
        assert not orphans, f"no agent can use {sorted(orphans)}"
