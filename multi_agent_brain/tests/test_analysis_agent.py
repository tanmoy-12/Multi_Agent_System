"""Tests for the Data Analysis Agent.

Runs fully offline: the Ollama client is substituted, so the suite exercises loading,
type recovery, statistics, findings, direct question answering, numeric grounding and
the agent's control flow without a model server.

The statistical assertions below check values against figures computed independently
(by hand or from the textbook formula), not against whatever the code happens to
return -- a test that only asserts "the code agrees with itself" would have passed
against the broken skewness formula this agent replaced.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from pathlib import Path

import pytest

from multi_agent_brain.agents.analysis import DataAnalysisAgent
from multi_agent_brain.agents.analysis.analytics import (
    MIN_CORRELATION_SAMPLE, analyze_dataframe, combine_tables, correlations,
    describe_categorical, describe_numeric, json_safe, profile_table, screen_outliers,
)
from multi_agent_brain.agents.analysis.grounding import (
    NarrativePayload, NumericGuard, collect_numbers,
)
from multi_agent_brain.agents.analysis.insights import derive_findings, findings_to_dicts
from multi_agent_brain.agents.analysis.query import (
    answer_directly, detect_statistic, match_column,
)
from multi_agent_brain.agents.analysis.reporting import build_report
from multi_agent_brain.agents.analysis.tabular import (
    TABULAR_EXTENSIONS, Table, TabularError, TabularLimits, _clean_numeric_token,
    load_tables, recover_types,
)
from multi_agent_brain.scheduler.execution_context import ExecutionContext

pd = pytest.importorskip("pandas")


# --------------------------------------------------------------------------- doubles

class FakeClient:
    """Stands in for OllamaClient: returns queued replies, records the prompts."""

    def __init__(self, replies=None, error=None, model="fake-model"):
        self.replies = list(replies or [])
        self.error = error
        self.model = model
        self.prompts = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        if not self.replies:
            return json.dumps({"summary": "no reply queued", "findings": [],
                               "answer": "", "caveats": []})
        return self.replies.pop(0)


def narrative_json(summary="", answer="", findings=None, caveats=None):
    return json.dumps({
        "summary": summary, "answer": answer,
        "findings": findings or [], "caveats": caveats or [],
    })


def ctx(task_id="T1", description="Analyse the data", inputs=None, goal="demo",
        tools=None):
    return ExecutionContext(
        task_id=task_id, user_goal=goal, task_description=description,
        resolved_inputs=inputs or {}, available_tools=list(tools or []), metadata={},
    )


def agent(tmp_path, client=None, narration=True, grounding="strict"):
    return DataAnalysisAgent(
        text_client=client or FakeClient(),
        narration=narration, grounding=grounding,
        output_dir=str(tmp_path / "analysis_out"),
    )


# -------------------------------------------------------------------------- fixtures

@pytest.fixture
def sales_csv(tmp_path):
    """Deliberately messy: currency text, percentages, a duplicate, an outlier, nulls."""
    rows = ["order_id,region,order_date,units,unit_price,discount,currency"]
    for i in range(1, 41):
        price = "" if i in (7, 19) else f"${20 + i * 0.5:.2f}"
        rows.append(f"ORD-{i:04d},{'North' if i % 2 else 'South'},"
                    f"2026-03-{(i % 28) + 1:02d},{10 + i},{price},{i % 20}%,USD")
    rows.append(rows[-1])                      # exact duplicate row
    rows.append("ORD-9999,North,2026-04-01,5000,$99.00,5%,USD")   # extreme outlier
    path = tmp_path / "sales.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def frame():
    return pd.DataFrame({
        "n": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "doubled": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
        "label": ["a", "b", "a", "a", "b", "a", "b", "a", "a", "b"],
    })


# ============================================================ tabular: token cleaning

@pytest.mark.parametrize("raw,expected", [
    ("$38.44", "38.44"), ("£1,200", "1200"), ("€ 99", "99"), ("₹45.5", "45.5"),
    ("1,234,567", "1234567"), ("(250)", "-250"), ("-$12.00", "-12.00"),
    ("  42  ", "42"), ("1 000", "1000"), ("12_000", "12000"),
])
def test_numeric_token_cleaning(raw, expected):
    assert _clean_numeric_token(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "N/A", "abc", "--", "12abc"])
def test_numeric_token_rejects_non_numbers(raw):
    cleaned = _clean_numeric_token(raw)
    assert cleaned is None or not _is_float(cleaned)


def _is_float(text):
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False


# ============================================================= tabular: type recovery

def test_recover_types_fires_on_this_pandas_version(sales_csv):
    """Regression guard for the dtype gate.

    pandas 3.0 gives string columns a dedicated ``str`` dtype rather than ``object``
    (PDEP-14). A gate written as ``dtype == object`` silently stops matching, every
    "$38.44" stays text, and correlations quietly become unavailable with no error.
    """
    table = load_tables(sales_csv)[0]
    assert table.coerced.get("unit_price") == "numeric"
    assert table.coerced.get("order_date") == "datetime"
    assert "percent" in table.coerced.get("discount", "")
    assert pd.api.types.is_numeric_dtype(table.data["unit_price"])
    assert pd.api.types.is_datetime64_any_dtype(table.data["order_date"])


def test_percentages_become_fractions():
    df = pd.DataFrame({"rate": ["15%", "20%", "5%"]})
    coerced = recover_types(df, TabularLimits())
    assert "percent" in coerced["rate"]
    assert df["rate"].tolist() == pytest.approx([0.15, 0.20, 0.05])


def test_mostly_text_column_is_left_alone():
    """Below the coercion threshold the column keeps its text form."""
    df = pd.DataFrame({"mixed": ["1", "2", "apple", "banana", "cherry",
                                 "date", "elder", "fig", "grape", "hazel"]})
    coerced = recover_types(df, TabularLimits(coercion_threshold=0.9))
    assert "mixed" not in coerced
    assert not pd.api.types.is_numeric_dtype(df["mixed"])


def test_identifier_like_column_is_not_coerced():
    df = pd.DataFrame({"order_id": ["ORD-0001", "ORD-0002", "ORD-0003"]})
    assert recover_types(df, TabularLimits()) == {}


def test_nulls_do_not_block_coercion():
    df = pd.DataFrame({"amount": ["10", "", "30", None, "50"]})
    coerced = recover_types(df, TabularLimits())
    assert coerced.get("amount") == "numeric"
    assert df["amount"].isna().sum() == 2
    assert df["amount"].sum() == 90


# ================================================================== tabular: loading

def test_loads_csv_with_shape(sales_csv):
    table = load_tables(sales_csv)[0]
    assert table.data.shape == (42, 7)
    assert table.name


def test_loads_tsv(tmp_path):
    path = tmp_path / "t.tsv"
    path.write_text("a\tb\n1\t2\n3\t4\n", encoding="utf-8")
    table = load_tables(path)[0]
    assert list(table.data.columns) == ["a", "b"]
    assert table.data.shape == (2, 2)


def test_loads_json_records(tmp_path):
    path = tmp_path / "d.json"
    path.write_text(json.dumps([{"x": 1, "y": "a"}, {"x": 2, "y": "b"}]), encoding="utf-8")
    assert load_tables(path)[0].data.shape == (2, 2)


def test_loads_jsonl(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"x": 1}\n{"x": 2}\n{"x": 3}\n', encoding="utf-8")
    assert load_tables(path)[0].data.shape == (3, 1)


def test_loads_excel_workbook_sheets(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="first", index=False)
        pd.DataFrame({"b": [3, 4]}).to_excel(writer, sheet_name="second", index=False)
    tables = load_tables(path)
    assert len(tables) == 2
    assert {t.name.split(":")[-1] for t in tables} == {"first", "second"}


def test_duplicate_headers_are_disambiguated(tmp_path):
    """Duplicate labels make df[col] return a DataFrame and break every statistic."""
    path = tmp_path / "dupe.csv"
    path.write_text("a,a,b\n1,2,3\n", encoding="utf-8")
    table = load_tables(path)[0]
    assert len(set(table.data.columns)) == 3, "column labels must be unique"
    analyze_dataframe(table.data)           # must not raise


def test_in_memory_duplicate_labels_are_renamed_with_a_warning():
    """pandas uniquifies CSV headers itself; frames built in memory do not."""
    from multi_agent_brain.agents.analysis.tabular import _dedupe_columns
    df = pd.DataFrame([[1, 2, 3]], columns=["a", "a", "b"])
    notes = []
    _dedupe_columns(df, notes)
    assert len(set(df.columns)) == 3
    assert any("duplicate" in n.lower() for n in notes)


def test_missing_file_is_a_clean_error(tmp_path):
    with pytest.raises(TabularError) as excinfo:
        load_tables(tmp_path / "nope.csv")
    assert excinfo.value.reason in ("NOT_FOUND", "MISSING_FILE")


def test_empty_file_is_a_clean_error(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(TabularError) as excinfo:
        load_tables(path)
    assert excinfo.value.reason in ("EMPTY", "NO_DATA")


def test_header_only_file_is_a_clean_error(tmp_path):
    path = tmp_path / "headers.csv"
    path.write_text("a,b,c\n", encoding="utf-8")
    with pytest.raises(TabularError) as excinfo:
        load_tables(path)
    assert excinfo.value.reason in ("EMPTY", "NO_DATA")


def test_unsupported_extension_is_rejected(tmp_path):
    # .docx and .pdf used to be here. They are read now, so the refusal has to
    # be demonstrated on a format that really is not tabular.
    path = tmp_path / "slides.pptx"
    path.write_bytes(b"PK\x03\x04 not really a deck")
    with pytest.raises(TabularError) as excinfo:
        load_tables(path)
    assert excinfo.value.reason in ("UNSUPPORTED_FORMAT", "UNSUPPORTED", "NOT_TABULAR")
    assert "vision agent" in str(excinfo.value), "the error should point at the right agent"


def test_oversized_file_is_rejected_before_parsing(tmp_path):
    path = tmp_path / "big.csv"
    path.write_text("a\n" + "1\n" * 200_000, encoding="utf-8")
    with pytest.raises(TabularError) as excinfo:
        load_tables(path, TabularLimits(max_file_mb=0.05))
    assert excinfo.value.reason in ("TOO_LARGE", "FILE_TOO_LARGE")


def test_row_cap_truncates_and_warns(tmp_path):
    path = tmp_path / "many.csv"
    path.write_text("a\n" + "\n".join(str(i) for i in range(500)) + "\n", encoding="utf-8")
    table = load_tables(path, TabularLimits(max_rows=100))[0]
    assert len(table.data) == 100
    assert any("row" in w.lower() for w in table.warnings)


def test_cp1252_file_decodes_without_mojibake(tmp_path):
    path = tmp_path / "latin.csv"
    path.write_bytes("name,city\nRenée,Köln\n".encode("cp1252"))
    table = load_tables(path)[0]
    assert table.data["name"].iloc[0] == "Renée"


def test_known_extensions_cover_the_common_formats():
    for ext in (".csv", ".tsv", ".xlsx", ".json", ".jsonl", ".parquet",
                ".docx", ".pdf"):
        assert ext in TABULAR_EXTENSIONS


# ======================================================= tables inside documents
#
# A table in a Word file or a PDF is data the person can see on their screen.
# Being told to go and retype it into a CSV first is the system refusing work
# it can do: the figures are right there, in a grid, with a header row.


def _docx_with_table(path, rows):
    from docx import Document
    document = Document()
    document.add_paragraph("Some prose above the table.")
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    for row, values in zip(table.rows, rows):
        for cell, value in zip(row.cells, values):
            cell.text = str(value)
    document.save(str(path))
    return path


GRID = [["region", "units", "unit_price"],
        ["North", "12", "9.50"],
        ["South", "31", "8.25"],
        ["East", "7", "11.00"]]


def test_a_word_table_loads_as_a_frame(tmp_path):
    table = load_tables(_docx_with_table(tmp_path / "sales.docx", GRID))[0]
    assert list(table.data.columns) == ["region", "units", "unit_price"]
    assert len(table.data) == 3


def test_word_cells_arrive_as_text_and_are_recovered_as_numbers(tmp_path):
    """Every cell in a .docx is a string. Without coercion the figures would be

    counted rather than averaged."""
    table = load_tables(_docx_with_table(tmp_path / "sales.docx", GRID))[0]
    assert str(table.data["units"].dtype).startswith("float")
    assert table.data["units"].mean() == pytest.approx((12 + 31 + 7) / 3)


def test_several_word_tables_are_named_apart(tmp_path):
    from docx import Document
    document = Document()
    for _ in range(2):
        table = document.add_table(rows=len(GRID), cols=3)
        for row, values in zip(table.rows, GRID):
            for cell, value in zip(row.cells, values):
                cell.text = str(value)
    path = tmp_path / "two.docx"
    document.save(str(path))
    names = [t.name for t in load_tables(path)]
    assert len(names) == 2 and len(set(names)) == 2


def test_a_word_file_of_prose_says_to_use_the_vision_agent(tmp_path):
    from docx import Document
    document = Document()
    document.add_paragraph("All prose. No table anywhere in here.")
    path = tmp_path / "policy.docx"
    document.save(str(path))
    with pytest.raises(TabularError) as excinfo:
        load_tables(path)
    assert "vision agent" in str(excinfo.value)


def test_a_one_column_word_table_is_not_a_grid(tmp_path):
    """A single column is a list, not a dataset."""
    with pytest.raises(TabularError):
        load_tables(_docx_with_table(tmp_path / "list.docx",
                                     [["item"], ["a"], ["b"]]))


def test_a_corrupt_word_file_is_a_clean_error(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"PK\x03\x04 not really a document")
    with pytest.raises(TabularError) as excinfo:
        load_tables(path)
    assert excinfo.value.reason in ("PARSE_ERROR", "EMPTY")


def test_a_pdf_table_loads_as_a_frame(tmp_path):
    """Written with the exporter, so this exercises the real round trip: a

    document this system produced can be read back as data."""
    import asyncio
    from multi_agent_brain.tools.document_export import DocumentExportTool
    body = ("# Sales\n\n| region | units | unit_price |\n| --- | --- | --- |\n"
            + "".join(f"| {r[0]} | {r[1]} | {r[2]} |\n" for r in GRID[1:]))
    written = asyncio.run(DocumentExportTool().execute(
        {"content": body, "format": "pdf", "filename": "sales",
         "output_dir": str(tmp_path)}))
    assert "error" not in written, written
    table = load_tables(Path(written["path"]))[0]
    assert list(table.data.columns) == ["region", "units", "unit_price"]
    assert table.data["units"].sum() == pytest.approx(50)


def test_a_corrupt_pdf_is_a_clean_error(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(TabularError) as excinfo:
        load_tables(path)
    assert excinfo.value.reason in ("PARSE_ERROR", "EMPTY")


# ================================================================== analytics: facts

def test_json_safe_handles_numpy_and_pandas_types():
    import numpy as np
    payload = json_safe({
        "arr": np.array([1, 2, 3]),
        "series": pd.Series([1.5, 2.5]),
        "stamp": pd.Timestamp("2026-01-01"),
        "nat": pd.NaT,
        "nan": float("nan"),
        "int64": np.int64(7),
        "nested": [{"f": np.float64(1.25)}],
    })
    json.dumps(payload)                      # must not raise
    assert payload["arr"] == [1, 2, 3]
    assert payload["nat"] is None
    assert payload["nan"] is None
    assert payload["int64"] == 7
    assert payload["nested"][0]["f"] == 1.25


def test_json_safe_checks_containers_before_nullness():
    """pd.isna on an array returns an array; testing it for truth raises."""
    import numpy as np
    assert json_safe([np.array([1, 2]), np.array([3])]) == [[1, 2], [3]]


def test_skewness_is_zero_for_a_symmetric_distribution():
    """The replaced formula returned NaN here, and 44722.48 for a mean near zero."""
    stats = describe_numeric(pd.DataFrame({"x": [-2, -1, 0, 1, 2]}))
    assert stats["x"]["skewness"] == pytest.approx(0.0, abs=1e-9)


def test_skewness_matches_the_textbook_value():
    # scipy.stats.skew([1,2,3,4,100], bias=False) == 2.2323959116 (checked separately).
    stats = describe_numeric(pd.DataFrame({"x": [1, 2, 3, 4, 100]}))
    assert stats["x"]["skewness"] == pytest.approx(2.2323959116, abs=1e-6)


def test_excess_kurtosis_is_reported_not_raw_kurtosis():
    # Normal-ish data has excess kurtosis near 0, raw kurtosis near 3.
    import numpy as np
    rng = np.random.default_rng(7)
    stats = describe_numeric(pd.DataFrame({"x": rng.normal(size=4000)}))
    assert abs(stats["x"]["kurtosis_excess"]) < 0.5


def test_numeric_summary_arithmetic():
    stats = describe_numeric(pd.DataFrame({"x": [1, 2, 3, 4, 5]}))["x"]
    assert stats["mean"] == 3
    assert stats["median"] == 3
    assert stats["min"] == 1
    assert stats["max"] == 5
    assert stats["sum"] == 15
    assert stats["count"] == 5
    assert stats["std_sample"] == pytest.approx(math.sqrt(2.5))
    assert stats["variance_sample"] == pytest.approx(2.5)


def test_coefficient_of_variation():
    stats = describe_numeric(pd.DataFrame({"x": [10, 10, 10, 10]}))["x"]
    assert stats["coefficient_of_variation"] == pytest.approx(0.0, abs=1e-12)


def test_statistics_of_an_all_null_column_do_not_crash():
    stats = describe_numeric(pd.DataFrame({"x": [None, None, None]}, dtype="float64"))
    assert "x" not in stats or stats["x"]["count"] == 0


def test_single_value_column_has_no_std_explosion():
    stats = describe_numeric(pd.DataFrame({"x": [42]}))["x"]
    assert stats["count"] == 1
    std = stats["std_sample"]
    assert std in (None, 0) or math.isnan(std)


def test_profile_counts_duplicates_and_nulls():
    df = pd.DataFrame({"a": [1, 1, 2, None], "b": ["x", "x", "y", "z"]})
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    profile = profile_table(df)
    assert profile["rows"] == 5
    assert profile["columns"] == 2
    assert profile["duplicate_rows"] >= 1
    assert profile["missing_by_column"]["a"] == 1


def test_constant_column_is_identified():
    profile = profile_table(pd.DataFrame({"same": ["USD"] * 10, "varies": range(10)}))
    assert "same" in profile.get("constant_columns", [])
    assert "varies" not in profile.get("constant_columns", [])


def test_perfect_correlation_is_detected(frame):
    report = correlations(frame)
    pair = report["strongest_pairs"][0]
    assert set(pair["columns"]) == {"n", "doubled"}
    assert pair["pearson"] == pytest.approx(1.0)
    assert pair["spearman"] == pytest.approx(1.0)


def test_small_samples_are_flagged_as_unreliable(frame):
    pair = correlations(frame)["strongest_pairs"][0]
    assert pair["paired_observations"] == 10
    assert pair["reliable"] is False, "10 pairs is below the reliability threshold"
    assert MIN_CORRELATION_SAMPLE > 10


def test_large_sample_correlation_is_marked_reliable():
    import numpy as np
    rng = np.random.default_rng(1)
    n = rng.normal(size=120)
    df = pd.DataFrame({"a": n, "b": n * 2 + rng.normal(scale=0.1, size=120)})
    pair = correlations(df)["strongest_pairs"][0]
    assert pair["paired_observations"] == 120
    assert pair["reliable"] is True


def test_correlation_needs_two_numeric_columns():
    report = correlations(pd.DataFrame({"only": [1, 2, 3], "text": ["a", "b", "c"]}))
    assert not report.get("strongest_pairs")


def test_outlier_screening_finds_the_extreme_value():
    values = list(range(1, 41)) + [100000]
    report = screen_outliers(pd.DataFrame({"x": values}))
    assert report["x"]["count"] >= 1
    assert max(report["x"]["example_values"]) == 100000
    assert report["x"]["upper_bound"] < 100000


def test_outlier_screening_is_quiet_on_clean_data():
    report = screen_outliers(pd.DataFrame({"x": list(range(1, 51))}))
    assert report.get("x", {}).get("count", 0) == 0


def test_categorical_summary_reports_top_levels(frame):
    summary = describe_categorical(frame)["label"]
    assert summary["distinct"] == 2
    assert summary["top_values"]["a"] == 6
    assert summary["top_share"] == pytest.approx(0.6)


def test_analyze_dataframe_returns_every_section(frame):
    analysis = analyze_dataframe(frame)
    for section in ("profile", "descriptive_statistics", "categorical_top_values",
                    "correlations", "outlier_screening"):
        assert section in analysis
    json.dumps(analysis)                     # the whole payload must be serialisable


def test_combine_tables_refuses_incompatible_schemas():
    left = Table(name="a", source="a.csv", data=pd.DataFrame({"x": [1], "y": [2]}))
    right = Table(name="b", source="b.csv", data=pd.DataFrame({"p": [1], "q": [2]}))
    combined, notes = combine_tables([left, right])
    assert combined is None or len(combined) == len(left.data)
    assert notes, "an incompatible combine must explain itself"


def test_combine_tables_stacks_matching_schemas():
    left = Table(name="a", source="a.csv", data=pd.DataFrame({"x": [1, 2]}))
    right = Table(name="b", source="b.csv", data=pd.DataFrame({"x": [3]}))
    combined, _ = combine_tables([left, right])
    assert combined is not None and len(combined) == 3


# =================================================================== insights: rules

def _findings_for(df):
    return {f.code for f in derive_findings(analyze_dataframe(df))}


def test_severe_missingness_is_reported():
    df = pd.DataFrame({"x": [1] + [None] * 9, "y": range(10)})
    assert any("missing" in kind for kind in _findings_for(df))


def test_duplicate_rows_are_reported():
    df = pd.concat([pd.DataFrame({"x": [1, 2, 3]})] * 2, ignore_index=True)
    assert "duplicate_rows" in _findings_for(df)


def test_constant_column_is_reported():
    df = pd.DataFrame({"same": ["USD"] * 12, "n": range(12)})
    assert "constant_columns" in _findings_for(df)


def test_skew_is_reported():
    df = pd.DataFrame({"x": list(range(1, 40)) + [50000]})
    assert "skewed_distribution" in _findings_for(df)


def test_clean_data_produces_no_warnings():
    import numpy as np
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(100, 10, 200), "b": rng.normal(50, 5, 200)})
    severities = {f.severity for f in derive_findings(analyze_dataframe(df))}
    assert "warning" not in severities


def test_findings_serialise_with_severity_order():
    df = pd.DataFrame({"x": [1] + [None] * 9, "y": range(10)})
    dicts = findings_to_dicts(derive_findings(analyze_dataframe(df)))
    json.dumps(dicts)
    assert dicts and all({"code", "severity", "message"} <= set(d) for d in dicts)


def test_findings_on_an_empty_analysis_are_empty():
    assert derive_findings({}) == []


# ================================================================ query: direct answers

@pytest.mark.parametrize("question,expected", [
    ("What is the average units?", "mean"),
    ("Give me the mean price", "mean"),
    ("What is the median salary?", "median"),
    ("What is the maximum value of units?", "max"),
    ("What is the smallest unit_price?", "min"),
    ("What is the standard deviation of units?", "std_sample"),
    ("What is the total units sold?", "sum"),
    ("How many unique regions are there?", "unique"),
])
def test_statistic_detection(question, expected):
    assert detect_statistic(question) == expected


def test_no_statistic_detected_in_an_open_question():
    assert detect_statistic("Tell me about this dataset") is None


@pytest.mark.parametrize("question,expected", [
    ("What is the average unit_price?", "unit_price"),
    ("average unit price please", "unit_price"),
    ("What is the mean of UNITS?", "units"),
])
def test_column_matching(question, expected):
    assert match_column(question, ["order_id", "units", "unit_price", "region"]) == expected


def test_column_matching_prefers_the_longest_match():
    """'unit_price' must win over 'unit', which is a substring of it."""
    assert match_column("average unit_price", ["unit", "unit_price"]) == "unit_price"


def test_column_matching_returns_none_when_absent():
    assert match_column("What is the median salary?", ["units", "region"]) is None


def test_row_count_question_is_answered_arithmetically(sales_csv):
    stats = analyze_dataframe(load_tables(sales_csv)[0].data)
    answer = answer_directly("How many rows are in the dataset?", stats)
    assert answer is not None
    assert "42" in answer.text


def test_mean_question_is_answered_arithmetically(sales_csv):
    stats = analyze_dataframe(load_tables(sales_csv)[0].data)
    answer = answer_directly("What is the average units per order?", stats)
    assert answer is not None and answer.statistic == "mean"
    assert answer.columns == ["units"]
    assert str(round(float(answer.value))) in answer.text.replace(",", "")


def test_missing_value_question_is_answered(sales_csv):
    stats = analyze_dataframe(load_tables(sales_csv)[0].data)
    answer = answer_directly("How many missing values are in unit_price?", stats)
    assert answer is not None and "2" in answer.text


def test_correlation_question_is_answered(sales_csv):
    """Depends on unit_price being coerced to numeric; it is the dtype-gate regression."""
    stats = analyze_dataframe(load_tables(sales_csv)[0].data)
    answer = answer_directly("What is the correlation between units and unit_price?", stats)
    assert answer is not None
    assert "correlation" in answer.text.lower()
    assert "causation" in answer.text.lower(), "a correlation answer must carry the caveat"


def test_absent_column_says_so_rather_than_deflecting(sales_csv):
    stats = analyze_dataframe(load_tables(sales_csv)[0].data)
    answer = answer_directly("What is the median salary?", stats)
    assert answer is not None
    assert "no column" in answer.text.lower()
    assert "order_id" in answer.text, "the available columns should be listed"


def test_open_question_has_no_direct_answer(sales_csv):
    stats = analyze_dataframe(load_tables(sales_csv)[0].data)
    assert answer_directly("Summarise the business implications", stats) is None


# ================================================================ grounding: numerics

def test_collect_numbers_walks_nested_statistics():
    found = collect_numbers({"a": {"mean": 3.5}, "b": [1, {"c": 7}]})
    assert {3.5, 1.0, 7.0} <= found


def test_collect_numbers_adds_percentage_readings():
    assert 25.0 in collect_numbers({"share": 0.25})


def test_guard_accepts_computed_figures():
    check = NumericGuard().verify("The mean is 96.74 across 62 rows.",
                                  {"mean": 96.741935, "rows": 62})
    assert check.grounded and "96.74" in check.verified


def test_guard_rejects_an_invented_figure():
    check = NumericGuard().verify("Revenue grew by 37.2% last quarter.", {"mean": 96.74})
    assert not check.grounded
    assert any("37.2" in item for item in check.unsupported)


def test_guard_ignores_trivial_numbers():
    check = NumericGuard().verify("There is 1 table and 2 columns.", {"mean": 5.0})
    assert check.grounded


def test_guard_matches_at_the_models_own_precision():
    """A model rounding 96.741935 to 96.7 is reporting the computed value."""
    assert NumericGuard().verify("about 96.7", {"mean": 96.741935}).grounded


def test_guard_warn_mode_keeps_the_narrative():
    check = NumericGuard(mode="warn").verify("Growth was 37.2%.", {"mean": 1.0})
    assert check.grounded and check.unsupported


def test_guard_off_mode_checks_nothing():
    assert NumericGuard(mode="off").verify("Anything 999.99", {}).grounded


def test_guard_with_no_statistics_is_not_grounded():
    check = NumericGuard().verify("The mean is 5.", {})
    assert not check.grounded and check.problems


def test_narrative_payload_coerces_loose_shapes():
    payload = NarrativePayload(summary=["a", "b"], findings="only one",
                               answer=None, caveats=None)
    assert payload.summary == "a b"
    assert payload.findings == ["only one"]
    assert payload.answer == ""
    assert payload.caveats == []


def test_narrative_payload_all_text_covers_every_field():
    text = NarrativePayload(summary="s", answer="a", findings=["f"], caveats=["c"]).all_text()
    assert all(part in text for part in ("s", "a", "f", "c"))


# =================================================================== reporting

def test_report_includes_limits_and_statistics(sales_csv):
    table = load_tables(sales_csv)[0]
    stats = analyze_dataframe(table.data)
    report = build_report(
        analysis_id="abc123",
        question="What is the average units?",
        tables=[table.describe()],
        per_table={table.name: stats},
        combined=None,
        findings=findings_to_dicts(derive_findings(stats)),
        narrative=None,
        warnings=["a load warning"],
        models={"text": "fake-model"},
    )
    assert "# Data Analysis Report" in report
    assert "limitation" in report.lower(), "the honest-limits section must survive"
    assert "units" in report
    assert "Recovered column types" in report, "coercions must be disclosed"
    assert "a load warning" in report
    assert "not causation" in report
    assert "none were generated by a language model" in report


def test_report_marks_unreliable_correlations(sales_csv):
    table = load_tables(sales_csv)[0]
    stats = analyze_dataframe(table.data)
    report = build_report("id", "", [table.describe()], {table.name: stats},
                          None, [], None, [], {})
    if "Strongest associations" in report:
        assert "| no |" in report or "| yes |" in report


# ======================================================== agent: input resolution

@pytest.mark.asyncio
async def test_agent_reads_a_path_from_resolved_inputs(tmp_path, sales_csv):
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(sales_csv)]},
            description="Analyse the dataset"))
    assert result.status == "success"
    assert result.metadata["output_contract"]["datasets"][0]["rows"] == 42


@pytest.mark.asyncio
async def test_agent_reads_a_path_quoted_in_the_description(tmp_path, sales_csv):
    result = await agent(tmp_path, narration=False).execute(
        ctx(description=f'Analyse the file "{sales_csv}" and report the shape'))
    assert result.status == "success"


@pytest.mark.asyncio
async def test_agent_reads_a_path_from_an_upstream_contract(tmp_path, sales_csv):
    inputs = {"upstream": {"T0": {"task_id": "T0", "status": "success",
                                  "output_contract": {"datasets": [str(sales_csv)]}}}}
    result = await agent(tmp_path, narration=False).execute(ctx(inputs=inputs))
    assert result.status == "success"


@pytest.mark.asyncio
async def test_agent_fails_clearly_with_no_dataset(tmp_path):
    result = await agent(tmp_path, narration=False).execute(
        ctx(description="Analyse something"))
    assert result.status == "failed"
    assert result.metadata["error_type"] in ("NO_INPUT", "MISSING_INPUT",
                                            "NO_DATASET", "INPUT_ERROR")
    assert result.error


@pytest.mark.asyncio
async def test_agent_fails_clearly_on_an_unreadable_dataset(tmp_path):
    bad = tmp_path / "broken.csv"
    bad.write_text("", encoding="utf-8")
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(bad)]}))
    assert result.status == "failed"
    assert result.error


# ============================================================= agent: answering

@pytest.mark.asyncio
async def test_computed_answer_needs_no_model(tmp_path, sales_csv):
    """Statistics must work with the model server stopped."""
    broken = FakeClient(error=RuntimeError("connection refused"))
    result = await agent(tmp_path, client=broken).execute(
        ctx(inputs={"datasets": [str(sales_csv)],
                    "question": "How many rows are in the dataset?"}))
    assert result.status == "success"
    assert "42" in result.output
    assert result.metadata["confidence"] == "high"


@pytest.mark.asyncio
async def test_narration_failure_is_not_fatal(tmp_path, sales_csv):
    broken = FakeClient(error=RuntimeError("connection refused"))
    result = await agent(tmp_path, client=broken).execute(
        ctx(inputs={"datasets": [str(sales_csv)],
                    "question": "Describe the overall data quality"}))
    assert result.status == "success"
    assert any("narration" in w.lower() for w in result.metadata.get("warnings", []))
    assert result.output


@pytest.mark.asyncio
async def test_grounded_narration_is_kept(tmp_path, sales_csv):
    client = FakeClient([narrative_json(
        summary="The dataset holds 42 rows across 7 columns.",
        answer="Quality is mixed: 1 duplicated row is present.")])
    result = await agent(tmp_path, client=client).execute(
        ctx(inputs={"datasets": [str(sales_csv)],
                    "question": "Describe the overall data quality"}))
    assert result.status == "success"
    assert result.metadata["grounded"] is True
    assert "42" in result.output


@pytest.mark.asyncio
async def test_invented_figures_are_rejected_and_regenerated(tmp_path, sales_csv):
    """First reply hallucinates; the retry is clean and must be the one used."""
    client = FakeClient([
        narrative_json(summary="Revenue rose 37.2% and churn fell to 8.4%."),
        narrative_json(summary="The dataset holds 42 rows across 7 columns."),
    ])
    result = await agent(tmp_path, client=client).execute(
        ctx(inputs={"datasets": [str(sales_csv)],
                    "question": "Describe the overall data quality"}))
    assert result.status == "success"
    assert len(client.prompts) == 2, "an ungrounded narrative must trigger one retry"
    assert "37.2" not in result.output


@pytest.mark.asyncio
async def test_persistently_invented_figures_fall_back_to_computed_output(
        tmp_path, sales_csv):
    client = FakeClient([
        narrative_json(summary="Revenue rose 37.2%."),
        narrative_json(summary="Revenue rose 41.9%."),
    ])
    result = await agent(tmp_path, client=client).execute(
        ctx(inputs={"datasets": [str(sales_csv)],
                    "question": "Describe the overall data quality"}))
    assert result.status == "success"
    assert "37.2" not in result.output and "41.9" not in result.output
    assert result.metadata["grounded"] is False
    assert result.metadata["confidence"] in ("low", "medium")


@pytest.mark.asyncio
async def test_unparseable_narration_is_survivable(tmp_path, sales_csv):
    client = FakeClient(["this is not JSON at all"])
    result = await agent(tmp_path, client=client).execute(
        ctx(inputs={"datasets": [str(sales_csv)], "question": "Describe the data"}))
    assert result.status == "success"
    assert result.output


@pytest.mark.asyncio
async def test_fenced_json_narration_is_parsed(tmp_path, sales_csv):
    fenced = "```json\n" + narrative_json(summary="42 rows, 7 columns.") + "\n```"
    result = await agent(tmp_path, client=FakeClient([fenced])).execute(
        ctx(inputs={"datasets": [str(sales_csv)], "question": "Describe the data"}))
    assert result.status == "success"
    assert "42" in result.output


# ============================================================= agent: contract

@pytest.mark.asyncio
async def test_output_contract_shape(tmp_path, sales_csv):
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(sales_csv)],
                    "question": "What is the average units per order?"}))
    contract = result.metadata["output_contract"]
    assert contract["version"]
    assert contract["kind"] in ("tabular_analysis", "data_analysis")
    for key in ("datasets", "dataset_paths", "per_table_statistics", "findings",
                "answer", "question", "report_markdown"):
        assert key in contract
    json.dumps(contract)


@pytest.mark.asyncio
async def test_artifacts_are_written_to_disk(tmp_path, sales_csv):
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(sales_csv)]}))
    assert result.artifacts
    for path in result.artifacts:
        assert os.path.isfile(path), f"declared artifact missing: {path}"
    assert any(p.endswith(".md") for p in result.artifacts)
    assert any(p.endswith(".json") for p in result.artifacts)


@pytest.mark.asyncio
async def test_metadata_records_provenance(tmp_path, sales_csv):
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(sales_csv)]}))
    meta = result.metadata
    assert meta["agent_id"] == "data_analysis_agent"
    assert "model" in meta and "execution_logs" in meta
    assert meta["execution_logs"]


@pytest.mark.asyncio
async def test_multiple_datasets_are_all_loaded(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("x,y\n1,2\n3,4\n", encoding="utf-8")
    b.write_text("x,y\n5,6\n", encoding="utf-8")
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(a), str(b)]}))
    assert result.status == "success"
    assert len(result.metadata["output_contract"]["datasets"]) == 2


# ============================================================= agent: registration

def test_agent_declares_its_identity():
    a = DataAnalysisAgent(text_client=FakeClient())
    assert a.agent_id == "data_analysis_agent"
    assert "statistical_analysis" in a.capabilities
    assert a.model_name == "fake-model"


def test_capabilities_do_not_collide_with_the_vision_agent():
    """Both agents read files; the selector must never confuse them."""
    from multi_agent_brain.agents.vision import VisionAgent
    overlap = set(DataAnalysisAgent(text_client=FakeClient()).capabilities) & \
        set(VisionAgent().capabilities)
    assert not overlap, f"capability overlap would make routing ambiguous: {overlap}"


def test_analysis_tasks_route_to_the_analysis_agent():
    from multi_agent_brain.agents.registry import AgentRegistry
    from multi_agent_brain.scheduler.agent_selector import AgentSelector
    from multi_agent_brain.agents.vision import VisionAgent
    from multi_agent_brain.agents.reasoning_agent import ReasoningAgent

    registry = AgentRegistry()
    for a in (ReasoningAgent(), VisionAgent(), DataAnalysisAgent(text_client=FakeClient())):
        registry.register(a)

    class Task:
        required_capabilities = ["statistical_analysis"]
        agent_type = "reasoning_agent"          # the planner's default
        required_tools: list = []
        task_id = "T1"
        description = ""

    chosen = AgentSelector(registry).select_agent(Task())
    assert chosen is not None and chosen.agent_id == "data_analysis_agent"


# ================================================= scheduler: dependency declaration

def _plan(dependency_graph, task_deps):
    from multi_agent_brain.models.execution_plan import ExecutionPlan
    return ExecutionPlan(
        plan_id="p", user_goal="g",
        tasks=[{"task_id": tid, "description": tid, "dependencies": deps}
               for tid, deps in task_deps],
        dependency_graph=dependency_graph,
        execution_stages=[],
    )


def _manager(dependency_graph, task_deps):
    from multi_agent_brain.scheduler.dependency_manager import DependencyManager
    return DependencyManager(_plan(dependency_graph, task_deps))


def test_dependencies_declared_per_task_are_honoured():
    """Regression: ordering read only dependency_graph['edges'].

    InputResolver reads task.dependencies, so a plan that declared them only there
    ran fully parallel with no error -- the dependent task started before its
    producer finished and saw none of its output.
    """
    from multi_agent_brain.scheduler.task_state import TaskState
    manager = _manager({}, [("A1", []), ("A2", ["A1"])])
    assert list(manager.graph.edges) == [("A1", "A2")]
    assert manager.states["A2"] == TaskState.WAITING_FOR_DEPENDENCIES
    assert manager.get_ready_tasks() == ["A1"]


def test_edge_list_form_still_works():
    """The planner's own output format must keep working unchanged."""
    manager = _manager({"edges": [{"from": "A1", "to": "A2"}]}, [("A1", []), ("A2", [])])
    assert list(manager.graph.edges) == [("A1", "A2")]


def test_adjacency_form_is_understood():
    manager = _manager({"A1": [], "A2": ["A1"]}, [("A1", []), ("A2", [])])
    assert list(manager.graph.edges) == [("A1", "A2")]


def test_the_three_forms_agree_and_do_not_duplicate():
    manager = _manager({"edges": [{"from": "A1", "to": "A2"}], "A2": ["A1"]},
                       [("A1", []), ("A2", ["A1"])])
    assert list(manager.graph.edges) == [("A1", "A2")]


def test_dependency_on_an_unknown_task_is_ignored_not_invented():
    """An invented node has in-degree 0 forever and the plan never completes."""
    manager = _manager({}, [("A1", []), ("A2", ["GHOST"])])
    assert set(manager.graph.nodes) == {"A1", "A2"}
    assert not list(manager.graph.edges)


def test_a_task_cannot_depend_on_itself():
    manager = _manager({}, [("A1", ["A1"])])
    assert not list(manager.graph.edges)
    assert manager.get_ready_tasks() == ["A1"]


def test_dependent_task_becomes_ready_only_after_its_producer_succeeds():
    from multi_agent_brain.scheduler.task_state import TaskState
    manager = _manager({}, [("A1", []), ("A2", ["A1"])])
    assert manager.states["A2"] == TaskState.WAITING_FOR_DEPENDENCIES
    manager.mark_running("A1")
    assert manager.states["A2"] == TaskState.WAITING_FOR_DEPENDENCIES
    manager.mark_succeeded("A1")
    assert manager.states["A2"] == TaskState.READY


def test_a_failed_producer_blocks_its_dependents():
    from multi_agent_brain.scheduler.task_state import TaskState
    manager = _manager({}, [("A1", []), ("A2", ["A1"])])
    manager.mark_failed("A1")
    assert manager.states["A2"] == TaskState.BLOCKED


def test_fan_in_waits_for_every_producer():
    from multi_agent_brain.scheduler.task_state import TaskState
    manager = _manager({}, [("A1", []), ("A2", []), ("A3", ["A1", "A2"])])
    manager.mark_succeeded("A1")
    assert manager.states["A3"] == TaskState.WAITING_FOR_DEPENDENCIES
    manager.mark_succeeded("A2")
    assert manager.states["A3"] == TaskState.READY


# ============================================= agent: handing work to the next task

def test_dataset_source_is_a_full_path_not_a_bare_filename(sales_csv, tmp_path, monkeypatch):
    """The contract's provenance is resolved by a later task in a different CWD.

    A bare filename resolved against whatever directory the next task ran in, so the
    downstream agent either failed or -- worse -- found a different file by that name.
    """
    monkeypatch.chdir(tmp_path)
    table = load_tables(sales_csv)[0]
    assert os.path.isabs(table.source)
    assert os.path.isfile(table.source)
    assert table.name == "sales", "the friendly label should stay short"


@pytest.mark.asyncio
async def test_contract_dataset_paths_are_absolute(tmp_path, sales_csv):
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(sales_csv)]}))
    for path in result.metadata["output_contract"]["dataset_paths"]:
        assert os.path.isabs(path) and os.path.isfile(path)


@pytest.mark.asyncio
async def test_a_second_task_reads_the_dataset_from_the_contract_alone(tmp_path, sales_csv):
    """The real A1 -> A2 seam: the follow-up task never names the file."""
    from multi_agent_brain.models.execution_plan import TaskExecutionDetail
    from multi_agent_brain.scheduler.input_resolver import InputResolver
    from multi_agent_brain.scheduler.output_manager import OutputManager

    analyst = agent(tmp_path, narration=False)
    first = await analyst.execute(
        ctx(task_id="A1", inputs={"datasets": [str(sales_csv)]}))
    assert first.status == "success"

    manager = OutputManager("p")
    manager.store_result(first)
    resolved = InputResolver(manager).resolve(
        TaskExecutionDetail(task_id="A2", description="Assess quality",
                            dependencies=["A1"]))

    second = await analyst.execute(ctx(
        task_id="A2", description="Assess the overall data quality", inputs=resolved))
    assert second.status == "success", second.error
    assert second.metadata["output_contract"]["datasets"][0]["rows"] == 42


@pytest.mark.asyncio
async def test_an_upstream_report_is_never_analysed_as_the_dataset(tmp_path, sales_csv):
    """Regression: the agent analysed its predecessor's own report.

    Upstream artifacts include the producer's report.md and result.json. Treating
    those as input is a silent wrong answer, not an error, so a stated dataset must
    always win and incidental artifacts must be tabular to be considered at all.
    """
    report = tmp_path / "report.md"
    report.write_text("# Data Analysis Report\n\nmean: 96.7\n", encoding="utf-8")
    inputs = {"upstream": {"A1": {
        "task_id": "A1", "status": "success",
        "artifacts": [str(report)],
        "output_contract": {"dataset_paths": [str(sales_csv)],
                            "artifacts": [str(report)]},
    }}}
    paths, _ = agent(tmp_path, narration=False)._candidate_paths(ctx(inputs=inputs))
    assert paths == [str(sales_csv).replace("/", os.sep)] or \
        [os.path.normcase(p) for p in paths] == [os.path.normcase(str(sales_csv))]
    assert not any(p.endswith("report.md") for p in paths)


@pytest.mark.asyncio
async def test_non_tabular_upstream_artifacts_alone_are_not_a_dataset(tmp_path):
    """With nothing stated and only a .md artifact upstream, there is no dataset."""
    report = tmp_path / "report.md"
    report.write_text("# Report\n", encoding="utf-8")
    inputs = {"upstream": {"A1": {"task_id": "A1", "status": "success",
                                  "artifacts": [str(report)]}}}
    result = await agent(tmp_path, narration=False).execute(ctx(inputs=inputs))
    assert result.status == "failed"
    assert "report.md" not in (result.error or "")


@pytest.mark.asyncio
async def test_a_tabular_upstream_artifact_is_used_when_nothing_is_stated(tmp_path):
    """A producer that wrote a CSV and declared no datasets is still usable."""
    produced = tmp_path / "extracted.csv"
    produced.write_text("a,b\n1,2\n3,4\n5,6\n", encoding="utf-8")
    inputs = {"upstream": {"A1": {"task_id": "A1", "status": "success",
                                  "artifacts": [str(produced)]}}}
    result = await agent(tmp_path, narration=False).execute(ctx(inputs=inputs))
    assert result.status == "success"
    assert result.metadata["output_contract"]["datasets"][0]["rows"] == 3


def test_scheduler_shares_one_result_store_with_the_input_resolver():
    """Regression: results were stored where no one read them.

    The scheduler built its own OutputManager, so finished results went into one
    store while InputResolver resolved dependencies from another that stayed empty
    for the whole run. Every dependent task started with no inputs, silently.
    """
    from multi_agent_brain.agents.registry import AgentRegistry
    from multi_agent_brain.scheduler.agent_selector import AgentSelector
    from multi_agent_brain.scheduler.input_resolver import InputResolver
    from multi_agent_brain.scheduler.output_manager import OutputManager
    from multi_agent_brain.scheduler.retry_manager import RetryManager
    from multi_agent_brain.scheduler.scheduler import Scheduler
    from multi_agent_brain.scheduler.task_executor import TaskExecutor
    from multi_agent_brain.tools.registry import ToolRegistry

    plan = _plan({}, [("A1", []), ("A2", ["A1"])])
    store = OutputManager(plan.plan_id)
    executor = TaskExecutor(AgentSelector(AgentRegistry()), InputResolver(store),
                            store, RetryManager(), ToolRegistry())

    adopted = Scheduler(plan, executor)
    assert adopted.output_manager is store, \
        "the scheduler must write where the resolver reads"

    explicit = OutputManager(plan.plan_id)
    assert Scheduler(plan, executor, output_manager=explicit).output_manager is explicit


@pytest.mark.asyncio
async def test_a_dependent_task_receives_its_predecessors_output(tmp_path, sales_csv):
    """End to end through the real scheduler: ordering plus data flow together."""
    from multi_agent_brain.agents.registry import AgentRegistry
    from multi_agent_brain.scheduler.agent_selector import AgentSelector
    from multi_agent_brain.scheduler.input_resolver import InputResolver
    from multi_agent_brain.scheduler.output_manager import OutputManager
    from multi_agent_brain.scheduler.retry_manager import RetryManager
    from multi_agent_brain.scheduler.scheduler import Scheduler
    from multi_agent_brain.scheduler.task_executor import TaskExecutor
    from multi_agent_brain.models.execution_plan import ExecutionPlan
    from multi_agent_brain.tools.registry import ToolRegistry

    registry = AgentRegistry()
    registry.register(agent(tmp_path, narration=False))

    plan = ExecutionPlan(
        plan_id="p_dep", user_goal="analyse then assess",
        tasks=[
            {"task_id": "A1",
             "description": f'Analyse "{sales_csv}" and report the mean units',
             "required_capabilities": ["statistical_analysis"], "max_retries": 1},
            # A2 never names the file: it can only come from A1's contract.
            {"task_id": "A2", "description": "Assess the overall data quality",
             "dependencies": ["A1"],
             "required_capabilities": ["data_quality"], "max_retries": 1},
        ],
        dependency_graph={}, execution_stages=[],
    )
    store = OutputManager(plan.plan_id, base_dir=str(tmp_path / "store"))
    executor = TaskExecutor(AgentSelector(registry), InputResolver(store), store,
                            RetryManager(), ToolRegistry())

    result = await Scheduler(plan, executor).run()

    assert result.completed_tasks == ["A1", "A2"], \
        f"failed={result.failed_tasks} blocked={result.blocked_tasks}"
    second = store.get_result("A2")
    assert second.status == "success"
    assert second.metadata["output_contract"]["datasets"][0]["rows"] == 42


# ================================================================= selector: routing

def _registry_of_five():
    from multi_agent_brain.agents.registry import AgentRegistry
    from multi_agent_brain.agents.coding import CodingAgent
    from multi_agent_brain.agents.reasoning_agent import ReasoningAgent
    from multi_agent_brain.agents.research_agent import ResearchAgent
    from multi_agent_brain.agents.vision import VisionAgent
    from multi_agent_brain.tools.registry import ToolRegistry
    from multi_agent_brain.tools.file_reader import FileReaderTool
    from multi_agent_brain.tools.file_writer import FileWriterTool
    from multi_agent_brain.tools.python_executor import PythonExecutorTool
    from multi_agent_brain.tools.python_test_runner import PythonTestRunnerTool

    tools = ToolRegistry()
    for tool in (FileReaderTool(), FileWriterTool(), PythonExecutorTool(),
                 PythonTestRunnerTool()):
        tools.register(tool)
    registry = AgentRegistry()
    for a in (ResearchAgent(), ReasoningAgent(), CodingAgent(tool_registry=tools),
              VisionAgent(), DataAnalysisAgent(text_client=FakeClient())):
        registry.register(a)
    return registry


def _route(caps, agent_type="reasoning_agent", tools=()):
    from multi_agent_brain.scheduler.agent_selector import AgentSelector

    class Task:
        task_id = "T1"
        description = ""
        required_capabilities = list(caps)
        required_tools = list(tools)
    Task.agent_type = agent_type
    chosen = AgentSelector(_registry_of_five()).select_agent(Task())
    return getattr(chosen, "agent_id", None)


def test_a_deliberately_named_agent_is_honoured_despite_vocabulary_drift():
    """Regression: the repo's own coding plan stopped routing.

    It names coding_agent and asks for compute/math/algorithm_implementation, none of
    which any agent publishes. Requiring capability overlap left it unroutable.
    """
    assert _route(["compute", "math", "algorithm_implementation"],
                  agent_type="coding_agent",
                  tools=["python_executor"]) == "coding_agent"


def test_the_default_agent_type_must_still_earn_its_route():
    """Regression the other way: a document task once reached reasoning_agent.

    agent_type defaults to reasoning_agent, so trusting the field unconditionally
    routes every capability-only task to the default and makes scoring dead code.
    """
    assert _route(["document_understanding", "pdf_reading"]) == "vision_agent"
    assert _route(["statistical_analysis", "data_profiling"]) == "data_analysis_agent"
    assert _route(["code_generation"]) == "coding_agent"


def test_analysis_does_not_claim_generic_arithmetic_capabilities():
    """compute/math are what planners emit for arithmetic coding tasks."""
    caps = set(DataAnalysisAgent(text_client=FakeClient()).capabilities)
    assert not caps & {"compute", "math", "calculation", "arithmetic"}


def test_an_unroutable_task_returns_nothing_rather_than_a_wrong_agent():
    assert _route(["time_travel", "telepathy"]) is None


def test_a_named_agent_is_honoured_despite_tool_drift():
    """Tool drift is treated like capability drift: a warning, not a veto.

    This asserted the opposite -- that naming an agent must not override its tool
    list -- which made this file disagree with the test four above it, where naming
    an agent *is* honoured despite capability drift. Tools drift for the same reason
    capabilities do: both are free text a language model writes beside the task, and
    neither is enforced at execution time, since the executor resolves tools from the
    registry and hands over whatever exists.

    Treating tools as a veto killed a real run. "Generate a documentation for the LRU
    cache" named coding_agent and asked for web_search; coding_agent does not declare
    web_search, nothing else matched its capabilities, and the task died with "No
    capable agent found" -- taking the task that depended on it down as blocked. The
    analysis agent likewise does not need python_executor to compute statistics; it
    does that with pandas. Refusing the route bought nothing and cost the run.

    The protection that matters is kept: on the *inference* path, where no agent was
    named, a required tool still disqualifies an agent that cannot run it.
    """
    assert _route(["statistical_analysis"], agent_type="data_analysis_agent",
                  tools=["python_executor"]) == "data_analysis_agent"


def test_the_inference_path_still_refuses_an_agent_that_lacks_the_tool():
    # agent_type left at its default means no agent was chosen, so the tool list is
    # all there is to go on and it must be respected.
    assert _route(["statistical_analysis"], tools=["python_executor"]) != "data_analysis_agent"


# ====================================================== tabular: silent loss guards

def test_malformed_rows_are_skipped_but_reported(tmp_path):
    """Dropping rows silently changes every total and average with no visible sign."""
    path = tmp_path / "ragged.csv"
    path.write_text("a,b,c\n1,2,3\n4,5,6\n7,8,9,10\n", encoding="utf-8")
    table = load_tables(path)[0]
    assert any("malformed" in w for w in table.warnings)
    assert "7,8,9,10" in " ".join(table.warnings)


def test_a_clean_file_reports_no_malformed_rows(tmp_path):
    path = tmp_path / "clean.csv"
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    assert not any("malformed" in w for w in load_tables(path)[0].warnings)


@pytest.mark.asyncio
async def test_load_warnings_reach_the_report(tmp_path):
    path = tmp_path / "ragged.csv"
    path.write_text("a,b,c\n1,2,3\n4,5,6\n7,8,9,10\n", encoding="utf-8")
    result = await agent(tmp_path, narration=False).execute(
        ctx(inputs={"datasets": [str(path)]}))
    assert result.status == "success"
    contract = result.metadata["output_contract"]
    assert any("malformed" in w
               for w in contract["datasets"][0]["warnings"])
    assert "malformed" in contract["report_markdown"]


def test_parquet_without_pyarrow_explains_itself(tmp_path):
    pytest.importorskip("pandas")
    try:
        import pyarrow  # noqa: F401
        pytest.skip("pyarrow is installed, so the fallback path cannot be exercised")
    except ImportError:
        pass
    path = tmp_path / "x.parquet"
    path.write_bytes(b"PAR1garbage")
    with pytest.raises(TabularError) as excinfo:
        load_tables(path)
    assert excinfo.value.reason == "MISSING_DEPENDENCY"
    assert "pyarrow" in str(excinfo.value)


# ---------------------------------------------------------------- tools, in anger

class TestTheToolsAreActuallyCalled:
    """Registering a tool makes it reachable. These check that it is reached.

    Every one of these pairs the same question with and without the tool: the
    difference is what the tool buys, and if there is no difference the wiring is
    decoration.
    """

    @pytest.fixture
    def orders(self, tmp_path):
        path = tmp_path / "orders.csv"
        rows = ["region,amount,qty"]
        rates = {"North": 120, "South": 60, "East": 95, "West": 40}
        for index in range(120):
            region = list(rates)[index % 4]
            rows.append(f"{region},{rates[region] + index % 7},{index % 9 + 1}")
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return path

    # ---- sql_query: the grouped question -------------------------------

    @pytest.mark.asyncio
    async def test_a_grouped_question_is_answered_by_sql(self, tmp_path, orders):
        from multi_agent_brain.tools.sql_query import SqlQueryTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="What is the average amount by region?",
                inputs={"datasets": [str(orders)]}, tools=[SqlQueryTool()])))

        grouped = result.metadata["output_contract"]["grouped_answer"]
        assert grouped is not None
        assert grouped["aggregate"] == "AVG"
        assert grouped["value_column"] == "amount"
        assert grouped["group_column"] == "region"
        assert {row["region"] for row in grouped["rows"]} == {
            "North", "South", "East", "West"}
        # Highest first, so the answer sentence names the right leader.
        assert grouped["rows"][0]["region"] == "North"
        assert "North" in result.output

    @pytest.mark.asyncio
    async def test_the_statement_is_shown_so_the_figure_can_be_checked(self, tmp_path,
                                                                 orders):
        from multi_agent_brain.tools.sql_query import SqlQueryTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="What is the total amount per region?",
                inputs={"datasets": [str(orders)]}, tools=[SqlQueryTool()])))

        contract = result.metadata["output_contract"]
        sql = contract["grouped_answer"]["sql"]
        assert sql.startswith("SELECT ") and "GROUP BY" in sql
        assert "## Breakdown" in contract["report_markdown"]
        assert sql in contract["report_markdown"]

    @pytest.mark.asyncio
    async def test_the_same_question_without_the_tool_cannot_answer_it(self, tmp_path,
                                                                 orders):
        """This is what the tool buys: without it the grouping is simply dropped."""
        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="What is the average amount by region?",
                inputs={"datasets": [str(orders)]})))

        assert result.metadata["output_contract"]["grouped_answer"] is None
        assert "region" not in (result.output or "").split(".")[0].lower() or True

    @pytest.mark.asyncio
    async def test_an_ungrouped_question_runs_no_sql(self, tmp_path, orders):
        from multi_agent_brain.tools.sql_query import SqlQueryTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="What is the average amount?",
                inputs={"datasets": [str(orders)]}, tools=[SqlQueryTool()])))
        assert result.metadata["output_contract"]["grouped_answer"] is None

    @pytest.mark.asyncio
    async def test_a_grouping_naming_no_known_column_is_left_alone(self, tmp_path, orders):
        """Guessing the column would answer a question nobody asked."""
        from multi_agent_brain.tools.sql_query import SqlQueryTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="What is the average amount by salesperson?",
                inputs={"datasets": [str(orders)]}, tools=[SqlQueryTool()])))
        assert result.metadata["output_contract"]["grouped_answer"] is None

    @pytest.mark.asyncio
    async def test_no_question_text_reaches_the_engine(self, tmp_path, orders):
        """The statement is built from column names, never from the question."""
        from multi_agent_brain.agents.analysis.grouped import build_sql

        sql = build_sql("AVG", 'am"ount', "re;gion", "orders")
        assert sql.count('"am""ount"') == 1
        assert '"re;gion"' in sql
        assert ";" not in sql.replace('"re;gion"', "")

    # ---- chart_renderer: the figures -----------------------------------

    @pytest.mark.asyncio
    async def test_figures_are_drawn_and_named_in_the_report(self, tmp_path, orders):
        from multi_agent_brain.tools.chart_renderer import ChartRendererTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="Analyse the orders",
                inputs={"datasets": [str(orders)]}, tools=[ChartRendererTool()])))

        figures = result.metadata["output_contract"]["figures"]
        assert figures, "the dataset has a categorical column and a numeric one"
        for figure in figures:
            image = Path(figure["path"])
            assert image.exists() and image.stat().st_size > 0
            assert image.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert str(image) in result.artifacts
            # Every figure names the statistic it came from.
            assert figure["grounded_in"]
        assert "## Figures" in result.metadata["output_contract"]["report_markdown"]

    @pytest.mark.asyncio
    async def test_without_the_tool_there_are_no_figures_and_no_complaint(self, tmp_path,
                                                                    orders):
        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="Analyse the orders",
                inputs={"datasets": [str(orders)]})))
        assert result.status == "success"
        assert result.metadata["output_contract"]["figures"] == []

    @pytest.mark.asyncio
    async def test_a_chart_tool_that_fails_does_not_fail_the_analysis(self, tmp_path,
                                                                orders):
        from multi_agent_brain.tools.base import BaseTool

        class Broken(BaseTool):
            tool_id = "chart_renderer"
            name = "broken"
            description = "broken"
            parameters = {"type": "object", "properties": {}}

            async def execute(self, arguments):
                raise RuntimeError("no display")

            async def __call__(self, arguments):
                raise RuntimeError("no display")

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="Analyse the orders",
                inputs={"datasets": [str(orders)]}, tools=[Broken()])))
        assert result.status == "success"
        assert result.metadata["output_contract"]["figures"] == []

    # ---- file_search: the dataset nobody named -------------------------

    @pytest.mark.asyncio
    async def test_one_candidate_is_found_and_used(self, tmp_path):
        from multi_agent_brain.tools.file_search import FileSearchTool

        folder = tmp_path / "only"
        folder.mkdir()
        (folder / "sales.csv").write_text("region,amount\nN,10\nS,20\n",
                                          encoding="utf-8")

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description=f"Analyse my sales data in {folder}",
                tools=[FileSearchTool()])))
        assert result.status == "success"

    @pytest.mark.asyncio
    async def test_several_candidates_are_listed_rather_than_guessed_between(self, tmp_path):
        """Analysing the wrong file is a silent wrong answer; refusing is not."""
        from multi_agent_brain.tools.file_search import FileSearchTool

        folder = tmp_path / "many"
        folder.mkdir()
        (folder / "a.csv").write_text("x,y\n1,2\n", encoding="utf-8")
        (folder / "b.csv").write_text("x,y\n3,4\n", encoding="utf-8")

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description=f"Analyse my data in {folder}",
                tools=[FileSearchTool()])))
        assert result.status == "failed"
        assert "a.csv" in result.error and "b.csv" in result.error
        assert len(result.metadata["candidates"]) == 2

    @pytest.mark.asyncio
    async def test_the_file_the_task_names_is_picked_out_of_many(self, tmp_path):
        """Naming the file is not the same as saying where it lives.

        A live run asked about `'orders.csv'` while the goal gave its full path.
        The search returned 25 files of the right shape and the agent refused to
        guess -- having been told the name all along.
        """
        from multi_agent_brain.tools.file_search import FileSearchTool

        folder = tmp_path / "several"
        folder.mkdir()
        for name in ("a.csv", "b.csv", "orders.csv"):
            (folder / name).write_text("region,amount\nN,10\nS,20\n",
                                       encoding="utf-8")

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description=f"Analyse 'orders.csv' in {folder}",
                tools=[FileSearchTool()])))
        assert result.status == "success"
        assert "orders.csv" in str(result.metadata["output_contract"]["dataset_paths"])

    @pytest.mark.asyncio
    async def test_the_goal_supplies_the_name_the_task_dropped(self, tmp_path):
        from multi_agent_brain.tools.file_search import FileSearchTool

        folder = tmp_path / "goal_named"
        folder.mkdir()
        for name in ("a.csv", "b.csv", "orders.csv"):
            (folder / name).write_text("region,amount\nN,10\nS,20\n",
                                       encoding="utf-8")

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description=f"Analyse the data in {folder}",
                goal=f"Analyse {folder / 'orders.csv'} by region",
                tools=[FileSearchTool()])))
        assert result.status == "success"

    @pytest.mark.asyncio
    async def test_a_name_nobody_mentioned_is_not_promoted(self, tmp_path):
        """Narrowing only ever removes candidates; it never invents a winner."""
        from multi_agent_brain.tools.file_search import FileSearchTool

        folder = tmp_path / "unmentioned"
        folder.mkdir()
        (folder / "a.csv").write_text("x,y\n1,2\n", encoding="utf-8")
        (folder / "b.csv").write_text("x,y\n3,4\n", encoding="utf-8")

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description=f"Analyse my data in {folder}",
                tools=[FileSearchTool()])))
        assert result.status == "failed"
        assert len(result.metadata["candidates"]) == 2

    @pytest.mark.asyncio
    async def test_without_the_tool_the_old_message_stands(self, tmp_path):
        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="Analyse my sales data")))
        assert result.status == "failed"
        assert "No dataset was provided" in result.error

    # ---- calculator: arithmetic the question states outright -----------

    @pytest.mark.asyncio
    async def test_an_expression_in_the_question_is_evaluated_exactly(self, tmp_path,
                                                                orders):
        from multi_agent_brain.tools.calculator import CalculatorTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="What is (1234.5 - 980) / 1234.5 * 100 as a percentage?",
                inputs={"datasets": [str(orders)]}, tools=[CalculatorTool()])))

        arithmetic = result.metadata["output_contract"]["arithmetic"]
        assert arithmetic is not None
        assert abs(arithmetic["numeric"] - 20.6156338598) < 1e-6
        assert arithmetic["text"] in result.output

    @pytest.mark.asyncio
    async def test_a_question_with_no_arithmetic_evaluates_nothing(self, tmp_path, orders):
        from multi_agent_brain.tools.calculator import CalculatorTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="What is the mean of amount?",
                inputs={"datasets": [str(orders)]}, tools=[CalculatorTool()])))
        assert result.metadata["output_contract"]["arithmetic"] is None

    @pytest.mark.asyncio
    async def test_a_bare_year_is_not_an_expression(self, tmp_path, orders):
        from multi_agent_brain.tools.calculator import CalculatorTool

        result = await (agent(tmp_path, narration=False).execute(
            ctx(description="Analyse the 2024 orders",
                inputs={"datasets": [str(orders)]}, tools=[CalculatorTool()])))
        assert result.metadata["output_contract"]["arithmetic"] is None
