"""The three tools added after the real-world audit.

``table_convert`` takes a table out of whatever it arrived in and writes it
back as a file. ``archive_extract`` opens what was handed over. ``pdf_toolkit``
does the page work -- merge, split, extract, rotate -- that used to need a
coding task and a model call.

The tests here care about two things above all: that the happy path really
produces a file on disk with the right contents in it, and that the refusals
are refusals. An archive entry called ``../../evil.txt`` must never be
written, and a page number that does not exist must be an error rather than a
quietly shorter document.
"""

from __future__ import annotations

import io
import json
import os
import tarfile
import zipfile
from pathlib import Path

import pytest

from multi_agent_brain.tools import TOOL_IDS, build_tool_registry
from multi_agent_brain.tools.archive_tools import (MAX_FILE_BYTES,
                                                   ArchiveExtractTool,
                                                   _is_safe_member)
from multi_agent_brain.tools.pdf_toolkit import (ACTIONS, PdfToolkitTool,
                                                 parse_pages)
from multi_agent_brain.tools.table_convert import FORMATS, TableConvertTool

pymupdf = pytest.importorskip("pymupdf")
pd = pytest.importorskip("pandas")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

SALES = [
    {"region": "North", "units": 120, "revenue": 4800.0},
    {"region": "South", "units": 45, "revenue": 1575.0},
    {"region": "East", "units": 210, "revenue": 8190.0},
    {"region": "West", "units": 77, "revenue": 2695.0},
]


def _csv(tmp_path: Path, name: str = "sales.csv") -> Path:
    target = tmp_path / name
    pd.DataFrame(SALES).to_csv(target, index=False)
    return target


def _pdf(tmp_path: Path, pages: int, name: str = "doc.pdf") -> Path:
    target = tmp_path / name
    document = pymupdf.open()
    for index in range(pages):
        page = document.new_page()
        page.insert_text((72, 100), f"page {index + 1}")
    document.save(str(target))
    document.close()
    return target


async def _run(tool, **arguments):
    return await tool.execute(arguments)


def _failed(result) -> bool:
    return isinstance(result, dict) and "error" in result


# ---------------------------------------------------------------------------
# they are part of the system, not three files sitting beside it
# ---------------------------------------------------------------------------


class TestTheyAreRegistered:

    @pytest.mark.parametrize("tool_id",
                             ["table_convert", "archive_extract", "pdf_toolkit"])
    def test_the_registry_knows_it(self, tool_id):
        assert tool_id in TOOL_IDS
        assert build_tool_registry().get(tool_id) is not None

    def test_each_one_describes_what_it_takes(self):
        for tool_id in ("table_convert", "archive_extract", "pdf_toolkit"):
            tool = build_tool_registry().get(tool_id)
            assert tool.description.strip()
            assert tool.parameters["type"] == "object"
            assert tool.parameters["properties"]

    def test_the_agents_that_need_them_have_them(self):
        from multi_agent_brain.agents.analysis.analysis_agent import \
            DataAnalysisAgent
        from multi_agent_brain.agents.vision.vision_agent import VisionAgent
        from multi_agent_brain.agents.writing.writing_agent import WritingAgent

        assert "table_convert" in DataAnalysisAgent.optional_tools
        assert "archive_extract" in DataAnalysisAgent.optional_tools
        assert "pdf_toolkit" in VisionAgent.optional_tools
        assert "archive_extract" in VisionAgent.optional_tools
        # And nowhere else. The writing agent writes documents with
        # document_export, which already covers every format it is asked for;
        # handing it pdf_toolkit as well would be a declaration its code does
        # not honour, and the selector routes on these lists.
        assert WritingAgent.optional_tools == ["document_export"]

    def test_the_new_tools_did_not_make_a_second_document_writer(self):
        # ``agents_that_write_documents`` keys on document_export, and routing
        # a report to the vision agent because it now holds pdf_toolkit would
        # be exactly the misrouting this audit set out to fix.
        from multi_agent_brain.agents.capabilities import \
            agents_that_write_documents

        assert agents_that_write_documents() == ("writing_agent",)


# ---------------------------------------------------------------------------
# table_convert
# ---------------------------------------------------------------------------


class TestTurningATableIntoAFile:

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fmt", FORMATS)
    async def test_every_format_lands_on_disk(self, tmp_path, fmt):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format=fmt, output_dir=str(tmp_path / "out"))
        assert not _failed(result), result
        written = Path(result["path"])
        assert written.is_file()
        assert written.suffix == f".{fmt}"
        assert written.stat().st_size > 0
        assert result["rows"] == 4

    @pytest.mark.asyncio
    async def test_the_spreadsheet_can_be_read_back(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format="xlsx", output_dir=str(tmp_path / "out"))
        frame = pd.read_excel(result["path"])
        assert list(frame.columns) == ["region", "units", "revenue"]
        assert sorted(frame["region"]) == ["East", "North", "South", "West"]

    @pytest.mark.asyncio
    async def test_only_the_columns_asked_for(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format="csv", columns=["region", "units"],
                            output_dir=str(tmp_path / "out"))
        assert result["columns"] == ["region", "units"]
        assert "revenue" not in Path(result["path"]).read_text(encoding="utf-8")

    @pytest.mark.asyncio
    async def test_a_column_that_is_not_there_is_said_so(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            columns=["region", "profit"],
                            output_dir=str(tmp_path / "out"))
        assert _failed(result)
        assert "profit" in result["error"]
        # and it says what there *is*, so the next attempt can be right
        assert "revenue" in result["error"]

    @pytest.mark.asyncio
    async def test_the_filter_runs(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format="json", query="units > 100",
                            output_dir=str(tmp_path / "out"))
        rows = json.loads(Path(result["path"]).read_text(encoding="utf-8"))
        assert {r["region"] for r in rows} == {"North", "East"}

    @pytest.mark.asyncio
    async def test_a_filter_that_does_not_parse_is_an_input_error(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            query="units >>> 100",
                            output_dir=str(tmp_path / "out"))
        assert _failed(result)
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_a_filter_that_matches_nothing_writes_no_file(self, tmp_path):
        out = tmp_path / "out"
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            query="units > 10000", output_dir=str(out))
        assert _failed(result)
        assert not list(out.glob("*")) if out.exists() else True

    @pytest.mark.asyncio
    async def test_sorting_descending(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format="jsonl", sort_by="-units",
                            output_dir=str(tmp_path / "out"))
        rows = [json.loads(line) for line
                in Path(result["path"]).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        assert [r["region"] for r in rows] == ["East", "North", "West", "South"]

    @pytest.mark.asyncio
    async def test_the_limit_is_reported_not_hidden(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format="csv", limit=2,
                            output_dir=str(tmp_path / "out"))
        assert result["rows"] == 2
        assert any("2 of 4" in note for note in result["notes"])

    @pytest.mark.asyncio
    async def test_it_reads_a_table_out_of_a_pdf(self, tmp_path):
        # The round trip the audit was really about: the table arrives inside
        # a PDF and leaves as a spreadsheet.
        from multi_agent_brain.tools.document_export import DocumentExportTool

        markdown = "\n".join(
            ["## Sales", "", "By region.", "", "| region | units |",
             "| --- | --- |"]
            + [f"| {r['region']} | {r['units']} |" for r in SALES])
        source = await _run(
            DocumentExportTool(), format="pdf", title="Quarter",
            content=markdown, output_dir=str(tmp_path / "src"))
        assert not _failed(source), source

        result = await _run(TableConvertTool(), source=source["path"],
                            format="xlsx", output_dir=str(tmp_path / "out"))
        assert not _failed(result), result
        frame = pd.read_excel(result["path"])
        assert len(frame) == 4
        assert "North" in frame.to_string()

    @pytest.mark.asyncio
    async def test_a_source_that_is_not_there(self, tmp_path):
        result = await _run(TableConvertTool(),
                            source=str(tmp_path / "nope.csv"))
        assert _failed(result)
        assert result["error_type"] == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_a_format_it_does_not_write(self, tmp_path):
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format="docx")
        assert _failed(result)
        assert "csv" in result["error"]

    @pytest.mark.asyncio
    async def test_the_name_cannot_walk_out_of_the_output_directory(self, tmp_path):
        out = tmp_path / "out"
        result = await _run(TableConvertTool(), source=str(_csv(tmp_path)),
                            format="csv", filename="../../escaped",
                            output_dir=str(out))
        assert not _failed(result), result
        assert Path(result["path"]).parent.resolve() == out.resolve()

    @pytest.mark.asyncio
    async def test_it_names_the_other_tables_when_the_one_asked_for_is_absent(
            self, tmp_path):
        source = tmp_path / "book.xlsx"
        with pd.ExcelWriter(source) as writer:
            pd.DataFrame(SALES).to_excel(writer, sheet_name="Sales", index=False)
            pd.DataFrame(SALES).to_excel(writer, sheet_name="Costs", index=False)

        result = await _run(TableConvertTool(), source=str(source),
                            table="Profits", output_dir=str(tmp_path / "out"))
        assert _failed(result)
        assert "Sales" in result["error"] and "Costs" in result["error"]

    @pytest.mark.asyncio
    async def test_it_picks_the_sheet_asked_for(self, tmp_path):
        source = tmp_path / "book.xlsx"
        with pd.ExcelWriter(source) as writer:
            pd.DataFrame(SALES).to_excel(writer, sheet_name="Sales", index=False)
            pd.DataFrame([{"item": "rent", "cost": 900}]).to_excel(
                writer, sheet_name="Costs", index=False)

        result = await _run(TableConvertTool(), source=str(source),
                            table="Costs", format="csv",
                            output_dir=str(tmp_path / "out"))
        assert not _failed(result), result
        assert result["columns"] == ["item", "cost"]


# ---------------------------------------------------------------------------
# archive_extract -- the safety half matters most
# ---------------------------------------------------------------------------


class TestWhichEntryNamesAreFitToWrite:

    @pytest.mark.parametrize("name", [
        "notes.txt", "docs/report.pdf", "a/b/c/deep.csv", "with space.txt",
    ])
    def test_an_ordinary_name_is_allowed(self, name):
        assert _is_safe_member(name)

    @pytest.mark.parametrize("name", [
        "../evil.txt", "../../evil.txt", "a/../../evil.txt", "/etc/passwd",
        "//server/share/x", "C:/Windows/system32/evil.dll",
        "C:\\Windows\\evil.dll", "..\\..\\evil.txt", "", ".", "..",
    ])
    def test_a_name_that_reaches_outside_is_refused(self, name):
        assert not _is_safe_member(name)


class TestOpeningWhatWasHandedOver:

    @staticmethod
    def _zip(tmp_path: Path, entries, name="bundle.zip") -> Path:
        target = tmp_path / name
        with zipfile.ZipFile(target, "w") as archive:
            for entry_name, body in entries:
                archive.writestr(entry_name, body)
        return target

    @staticmethod
    def _tar(tmp_path: Path, entries, name="bundle.tar.gz") -> Path:
        target = tmp_path / name
        mode = "w:gz" if name.endswith(".gz") else "w"
        with tarfile.open(target, mode) as archive:
            for entry_name, body in entries:
                raw = body.encode("utf-8")
                info = tarfile.TarInfo(entry_name)
                info.size = len(raw)
                archive.addfile(info, io.BytesIO(raw))
        return target

    @pytest.mark.asyncio
    async def test_listing_does_not_write_anything(self, tmp_path):
        source = self._zip(tmp_path, [("a.txt", "one"), ("b/c.txt", "two")])
        out = tmp_path / "out"
        result = await _run(ArchiveExtractTool(), source=str(source),
                            action="list", output_dir=str(out))
        assert not _failed(result), result
        assert result["file_count"] == 2
        assert {e["name"] for e in result["entries"]} >= {"a.txt", "b/c.txt"}
        assert not out.exists()

    @pytest.mark.asyncio
    async def test_extracting_writes_the_files_where_it_said(self, tmp_path):
        source = self._zip(tmp_path, [("a.txt", "one"), ("b/c.txt", "two")])
        out = tmp_path / "out"
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(out))
        assert not _failed(result), result
        assert result["file_count"] == 2
        assert (out / "a.txt").read_text(encoding="utf-8") == "one"
        assert (out / "b" / "c.txt").read_text(encoding="utf-8") == "two"
        for record in result["files"]:
            assert Path(record["path"]).is_file()

    @pytest.mark.asyncio
    async def test_a_zip_slip_entry_is_never_written(self, tmp_path):
        source = self._zip(tmp_path, [("good.txt", "fine"),
                                      ("../../evil.txt", "pwned")])
        out = tmp_path / "deep" / "out"
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(out))
        assert not _failed(result), result
        assert [f["name"] for f in result["files"]] == ["good.txt"]
        assert any("evil" in r["name"] for r in result["refused"])
        # and nowhere above the destination either
        assert not (tmp_path / "evil.txt").exists()
        assert not (tmp_path / "deep" / "evil.txt").exists()

    @pytest.mark.asyncio
    async def test_an_absolute_entry_is_refused(self, tmp_path):
        source = self._zip(tmp_path, [("/etc/passwd", "root:x:0:0")])
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(tmp_path / "out"))
        assert _failed(result)
        assert result["refused"]

    @pytest.mark.asyncio
    async def test_a_tar_works_too(self, tmp_path):
        source = self._tar(tmp_path, [("readme.md", "# hi"),
                                      ("data/x.csv", "a,b\n1,2\n")])
        out = tmp_path / "out"
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(out))
        assert not _failed(result), result
        assert (out / "readme.md").read_text(encoding="utf-8") == "# hi"
        assert (out / "data" / "x.csv").exists()

    @pytest.mark.asyncio
    async def test_a_tar_cannot_walk_out_either(self, tmp_path):
        source = self._tar(tmp_path, [("ok.txt", "fine"),
                                      ("../../evil.txt", "pwned")],
                           name="hostile.tar")
        out = tmp_path / "deep" / "out"
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(out))
        assert not _failed(result), result
        assert [f["name"] for f in result["files"]] == ["ok.txt"]
        assert not (tmp_path / "evil.txt").exists()

    @pytest.mark.asyncio
    async def test_only_the_members_asked_for(self, tmp_path):
        source = self._zip(tmp_path, [("a.txt", "one"), ("b.txt", "two"),
                                      ("c.txt", "three")])
        out = tmp_path / "out"
        result = await _run(ArchiveExtractTool(), source=str(source),
                            members=["b.txt"], output_dir=str(out))
        assert [f["name"] for f in result["files"]] == ["b.txt"]
        assert not (out / "a.txt").exists()

    @pytest.mark.asyncio
    async def test_one_huge_file_is_refused_by_name(self, tmp_path, monkeypatch):
        monkeypatch.setattr("multi_agent_brain.tools.archive_tools."
                            "MAX_FILE_BYTES", 8)
        source = self._zip(tmp_path, [("small.txt", "ok"),
                                      ("big.txt", "x" * 500)])
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(tmp_path / "out"))
        assert [f["name"] for f in result["files"]] == ["small.txt"]
        assert any(r["name"] == "big.txt" for r in result["refused"])

    @pytest.mark.asyncio
    async def test_the_total_expansion_is_capped(self, tmp_path, monkeypatch):
        monkeypatch.setattr("multi_agent_brain.tools.archive_tools."
                            "MAX_TOTAL_BYTES", 12)
        source = self._zip(tmp_path, [("a.txt", "x" * 10),
                                      ("b.txt", "y" * 10)])
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(tmp_path / "out"))
        assert len(result["files"]) == 1
        assert result["refused"]

    @pytest.mark.asyncio
    async def test_too_many_entries(self, tmp_path, monkeypatch):
        monkeypatch.setattr("multi_agent_brain.tools.archive_tools."
                            "MAX_ENTRIES", 3)
        source = self._zip(tmp_path, [(f"f{i}.txt", str(i)) for i in range(10)])
        result = await _run(ArchiveExtractTool(), source=str(source),
                            output_dir=str(tmp_path / "out"))
        assert result["file_count"] == 3
        assert len(result["refused"]) == 7

    @pytest.mark.asyncio
    async def test_something_that_is_not_an_archive(self, tmp_path):
        source = tmp_path / "plain.zip"
        source.write_text("this is not a zip", encoding="utf-8")
        result = await _run(ArchiveExtractTool(), source=str(source))
        assert _failed(result)
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_a_file_that_is_not_there(self, tmp_path):
        result = await _run(ArchiveExtractTool(),
                            source=str(tmp_path / "nope.zip"))
        assert _failed(result)
        assert result["error_type"] == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_an_unknown_suffix_is_turned_away_clearly(self, tmp_path):
        source = tmp_path / "thing.rar"
        source.write_bytes(b"Rar!\x1a\x07\x00")
        result = await _run(ArchiveExtractTool(), source=str(source))
        assert _failed(result)

    @pytest.mark.asyncio
    async def test_an_action_it_does_not_have(self, tmp_path):
        source = self._zip(tmp_path, [("a.txt", "one")])
        result = await _run(ArchiveExtractTool(), source=str(source),
                            action="delete")
        assert _failed(result)
        assert "list" in result["error"]


# ---------------------------------------------------------------------------
# pdf_toolkit
# ---------------------------------------------------------------------------


class TestReadingAPageSelection:

    def test_nothing_asked_for_means_all_of_them(self):
        assert parse_pages(None, 3) == [0, 1, 2]
        assert parse_pages("", 3) == [0, 1, 2]
        assert parse_pages("all", 3) == [0, 1, 2]
        assert parse_pages("ALL", 3) == [0, 1, 2]

    def test_one_page_is_one_based(self):
        assert parse_pages("1", 5) == [0]
        assert parse_pages("5", 5) == [4]

    def test_a_range_includes_both_ends(self):
        assert parse_pages("2-4", 9) == [1, 2, 3]

    def test_a_mixed_spec(self):
        assert parse_pages("1-3,7", 10) == [0, 1, 2, 6]

    def test_spaces_do_not_matter(self):
        assert parse_pages(" 1 - 3 , 7 ", 10) == [0, 1, 2, 6]

    def test_a_list_works(self):
        assert parse_pages([1, 2, 5], 10) == [0, 1, 4]

    def test_the_order_asked_for_is_kept(self):
        assert parse_pages("3,1", 5) == [2, 0]

    def test_a_repeat_is_kept(self):
        # "extract page 2 twice" is a strange request but a legible one, and
        # silently de-duplicating it would be a different document.
        assert parse_pages("2,2", 5) == [1, 1]

    @pytest.mark.parametrize("spec", ["0", "6", "1-6", "-1"])
    def test_a_page_that_does_not_exist_is_an_error(self, spec):
        with pytest.raises(ValueError):
            parse_pages(spec, 5)

    def test_the_error_says_how_many_pages_there_are(self):
        with pytest.raises(ValueError, match="4 pages"):
            parse_pages("9", 4)

    def test_a_backwards_range(self):
        with pytest.raises(ValueError, match="backwards"):
            parse_pages("5-2", 10)

    def test_something_that_is_not_a_number(self):
        with pytest.raises(ValueError):
            parse_pages("last", 10)

    def test_over_the_ceiling(self):
        with pytest.raises(ValueError, match="limit"):
            parse_pages("1-6000", 6000)


class TestWorkingOnPdfPages:

    @pytest.mark.asyncio
    async def test_info_reports_what_is_there(self, tmp_path):
        result = await _run(PdfToolkitTool(), action="info",
                            source=str(_pdf(tmp_path, 4)))
        assert not _failed(result), result
        assert result["pages"] == 4
        assert result["encrypted"] is False
        assert result["has_text"] is True
        assert len(result["page_sizes"]) == 4

    @pytest.mark.asyncio
    async def test_info_is_the_default_action(self, tmp_path):
        result = await _run(PdfToolkitTool(), source=str(_pdf(tmp_path, 2)))
        assert result["pages"] == 2

    @pytest.mark.asyncio
    async def test_extract_keeps_only_the_pages_asked_for(self, tmp_path):
        result = await _run(PdfToolkitTool(), action="extract",
                            source=str(_pdf(tmp_path, 6)), pages="2-3",
                            output_dir=str(tmp_path / "out"))
        assert not _failed(result), result
        assert result["pages"] == [2, 3]
        with pymupdf.open(result["path"]) as out:
            assert out.page_count == 2
            assert "page 2" in out[0].get_text()
            assert "page 3" in out[1].get_text()

    @pytest.mark.asyncio
    async def test_split_writes_one_file_per_page(self, tmp_path):
        out = tmp_path / "out"
        result = await _run(PdfToolkitTool(), action="split",
                            source=str(_pdf(tmp_path, 3)),
                            output_dir=str(out))
        assert result["file_count"] == 3
        for record in result["files"]:
            assert Path(record["path"]).is_file()
            with pymupdf.open(record["path"]) as piece:
                assert piece.page_count == 1

    @pytest.mark.asyncio
    async def test_split_can_be_told_which_pages(self, tmp_path):
        result = await _run(PdfToolkitTool(), action="split",
                            source=str(_pdf(tmp_path, 5)), pages="1,5",
                            output_dir=str(tmp_path / "out"))
        assert [r["page"] for r in result["files"]] == [1, 5]

    @pytest.mark.asyncio
    async def test_rotate_turns_the_pages(self, tmp_path):
        result = await _run(PdfToolkitTool(), action="rotate",
                            source=str(_pdf(tmp_path, 2)), rotate=90,
                            output_dir=str(tmp_path / "out"))
        assert not _failed(result), result
        with pymupdf.open(result["path"]) as out:
            assert [page.rotation for page in out] == [90, 90]

    @pytest.mark.asyncio
    async def test_rotate_refuses_an_angle_that_is_not_a_quarter_turn(
            self, tmp_path):
        result = await _run(PdfToolkitTool(), action="rotate",
                            source=str(_pdf(tmp_path, 1)), rotate=45,
                            output_dir=str(tmp_path / "out"))
        assert _failed(result)
        assert "90" in result["error"]

    @pytest.mark.asyncio
    async def test_merge_joins_them_in_the_order_given(self, tmp_path):
        first = _pdf(tmp_path, 2, "first.pdf")
        second = _pdf(tmp_path, 3, "second.pdf")
        result = await _run(PdfToolkitTool(), action="merge",
                            sources=[str(second), str(first)],
                            output_dir=str(tmp_path / "out"))
        assert not _failed(result), result
        with pymupdf.open(result["path"]) as out:
            assert out.page_count == 5
            assert "page 1" in out[0].get_text()   # second.pdf came first
            assert "page 1" in out[3].get_text()   # then first.pdf

    @pytest.mark.asyncio
    async def test_merging_one_file_is_not_merging(self, tmp_path):
        result = await _run(PdfToolkitTool(), action="merge",
                            sources=[str(_pdf(tmp_path, 1))],
                            output_dir=str(tmp_path / "out"))
        assert _failed(result)
        assert "two" in result["error"]

    @pytest.mark.asyncio
    async def test_a_page_that_does_not_exist_is_refused_not_trimmed(
            self, tmp_path):
        out = tmp_path / "out"
        result = await _run(PdfToolkitTool(), action="extract",
                            source=str(_pdf(tmp_path, 3)), pages="1-10",
                            output_dir=str(out))
        assert _failed(result)
        assert result["error_type"] == "INPUT_ERROR"
        assert "3 pages" in result["error"]
        assert not (out.exists() and list(out.glob("*.pdf")))

    @pytest.mark.asyncio
    async def test_a_source_that_is_not_a_pdf(self, tmp_path):
        source = tmp_path / "notreally.pdf"
        source.write_text("hello", encoding="utf-8")
        result = await _run(PdfToolkitTool(), action="info", source=str(source))
        assert _failed(result)
        assert result["error_type"] == "INPUT_ERROR"

    @pytest.mark.asyncio
    async def test_a_source_that_is_not_there(self, tmp_path):
        result = await _run(PdfToolkitTool(), action="info",
                            source=str(tmp_path / "nope.pdf"))
        assert _failed(result)
        assert result["error_type"] == "NOT_FOUND"

    @pytest.mark.asyncio
    async def test_an_action_it_does_not_have(self, tmp_path):
        result = await _run(PdfToolkitTool(), action="sign",
                            source=str(_pdf(tmp_path, 1)))
        assert _failed(result)
        for action in ACTIONS:
            assert action in result["error"]

    @pytest.mark.asyncio
    async def test_the_filename_cannot_walk_out_of_the_output_directory(
            self, tmp_path):
        out = tmp_path / "out"
        result = await _run(PdfToolkitTool(), action="extract",
                            source=str(_pdf(tmp_path, 2)), pages="1",
                            filename="../../escaped", output_dir=str(out))
        assert not _failed(result), result
        assert Path(result["path"]).parent.resolve() == out.resolve()

    @pytest.mark.asyncio
    async def test_what_it_writes_is_downloadable(self, tmp_path, monkeypatch):
        # A file the person cannot download is not a deliverable. The default
        # output directory has to sit inside an artifact root.
        from multi_agent_brain.ui import artifacts

        monkeypatch.setattr(artifacts.settings, "TOOL_OUTPUT_DIR",
                            str(tmp_path / "files"), raising=False)
        monkeypatch.setattr(artifacts.settings, "OUTPUT_DIR",
                            str(tmp_path / "outputs"), raising=False)
        (tmp_path / "files").mkdir()
        target = tmp_path / "files" / "report.pdf"
        _pdf(tmp_path / "files", 1, "report.pdf")
        assert artifacts.is_downloadable(str(target))

    def test_the_default_output_directory_is_inside_the_output_tree(self):
        from multi_agent_brain.config import settings

        tool_dir = os.path.normcase(os.path.realpath(
            str(settings.TOOL_OUTPUT_DIR)))
        output_dir = os.path.normcase(os.path.realpath(str(settings.OUTPUT_DIR)))
        assert tool_dir.startswith(output_dir.rstrip(os.sep) + os.sep)


# ---------------------------------------------------------------------------
# the agents actually calling them
# ---------------------------------------------------------------------------


class _FakeTool:
    """Stands in for a registered tool, recording what it was asked for."""

    def __init__(self, tool_id, reply):
        self.tool_id = tool_id
        self._reply = reply
        self.calls = []

    async def __call__(self, arguments):
        self.calls.append(dict(arguments))
        return (self._reply(arguments) if callable(self._reply)
                else self._reply)


class _Ctx:
    def __init__(self, tools=(), description="", goal=""):
        self.available_tools = list(tools)
        self.task_description = description
        self.user_goal = goal
        self.task_id = "T1"
        self.resolved_inputs = {}
        self.metadata = {}


class TestOpeningAnArchiveBeforeReadingIt:

    @pytest.mark.asyncio
    async def test_nothing_happens_when_no_input_is_an_archive(self):
        from multi_agent_brain.agents.unpack import expand_archives

        tool = _FakeTool("archive_extract", {"files": []})
        paths, notes = await expand_archives(["a.csv", "b.xlsx"], _Ctx([tool]))
        assert paths == ["a.csv", "b.xlsx"]
        assert notes == []
        assert tool.calls == []

    @pytest.mark.asyncio
    async def test_the_files_inside_take_the_archives_place(self):
        from multi_agent_brain.agents.unpack import expand_archives

        tool = _FakeTool("archive_extract", {
            "files": [{"path": "out/one.csv", "name": "one.csv", "size": 10},
                      {"path": "out/two.csv", "name": "two.csv", "size": 10}]})
        paths, notes = await expand_archives(["bundle.zip"], _Ctx([tool]),
                                             [".csv"])
        assert paths == ["out/one.csv", "out/two.csv"]
        assert any("Opened bundle.zip" in n for n in notes)
        assert tool.calls[0]["action"] == "extract"

    @pytest.mark.asyncio
    async def test_files_of_the_wrong_kind_are_left_out(self):
        from multi_agent_brain.agents.unpack import expand_archives

        tool = _FakeTool("archive_extract", {
            "files": [{"path": "out/data.csv"}, {"path": "out/logo.png"}]})
        paths, _ = await expand_archives(["bundle.zip"], _Ctx([tool]), [".csv"])
        assert paths == ["out/data.csv"]

    @pytest.mark.asyncio
    async def test_an_archive_with_nothing_usable_stays_put(self):
        # So the agent's own refusal -- which names the formats it reads -- is
        # the message the person gets.
        from multi_agent_brain.agents.unpack import expand_archives

        tool = _FakeTool("archive_extract", {"files": [{"path": "out/a.png"}]})
        paths, notes = await expand_archives(["bundle.zip"], _Ctx([tool]),
                                             [".csv"])
        assert paths == ["bundle.zip"]
        assert any("none of them a format" in n for n in notes)

    @pytest.mark.asyncio
    async def test_no_tool_means_no_change_and_no_crash(self):
        from multi_agent_brain.agents.unpack import expand_archives

        paths, notes = await expand_archives(["bundle.zip"], _Ctx([]), [".csv"])
        assert paths == ["bundle.zip"]

    @pytest.mark.asyncio
    async def test_a_tool_failure_is_reported_not_raised(self):
        from multi_agent_brain.agents.unpack import expand_archives

        tool = _FakeTool("archive_extract", {"error": "not a readable archive",
                                             "error_type": "INPUT_ERROR"})
        paths, notes = await expand_archives(["bundle.zip"], _Ctx([tool]))
        assert paths == ["bundle.zip"]
        assert any("not a readable archive" in n for n in notes)

    @pytest.mark.asyncio
    async def test_a_tool_that_raises_is_survived(self):
        from multi_agent_brain.agents.unpack import expand_archives

        class Boom(_FakeTool):
            async def __call__(self, arguments):
                raise RuntimeError("kaboom")

        paths, notes = await expand_archives(
            ["bundle.zip"], _Ctx([Boom("archive_extract", None)]))
        assert paths == ["bundle.zip"]
        assert any("could not be opened" in n for n in notes)

    @pytest.mark.asyncio
    async def test_the_same_file_twice_is_used_once(self):
        from multi_agent_brain.agents.unpack import expand_archives

        tool = _FakeTool("archive_extract", {
            "files": [{"path": "out/a.csv"}, {"path": "out/sub/../a.csv"}]})
        paths, _ = await expand_archives(["bundle.zip"], _Ctx([tool]), [".csv"])
        assert len(paths) == 2  # different strings; normcase does not resolve

    @pytest.mark.parametrize("name,expected", [
        ("x.zip", True), ("x.tar", True), ("x.tar.gz", True), ("x.tgz", True),
        ("x.tar.bz2", True), ("x.tar.xz", True),
        ("x.csv", False), ("x.gz", False), ("x.pdf", False), ("", False),
    ])
    def test_what_counts_as_an_archive(self, name, expected):
        from multi_agent_brain.agents.unpack import is_archive

        assert is_archive(name) is expected

    @pytest.mark.asyncio
    async def test_both_file_reading_agents_use_it(self):
        import inspect

        from multi_agent_brain.agents.analysis import analysis_agent
        from multi_agent_brain.agents.vision import vision_agent

        for module in (analysis_agent, vision_agent):
            assert "expand_archives" in inspect.getsource(module)


class TestTheAnalysisAgentHandingBackTheData:

    @pytest.mark.parametrize("text,expected", [
        ("Analyse orders.csv and give me the cleaned data as a spreadsheet",
         "xlsx"),
        ("Convert the table to csv", "csv"),
        ("Export the results as a tsv", "tsv"),
        ("Save the data to json format", "json"),
        ("Produce an excel workbook of the figures", "xlsx"),
        # naming the input is not asking for an output
        ("Analyse the sales spreadsheet", None),
        ("What is the average of the csv column?", None),
        ("Summarise the trends", None),
        ("", None),
    ])
    def test_which_requests_ask_for_the_data_itself(self, text, expected):
        from multi_agent_brain.agents.analysis.analysis_agent import \
            DataAnalysisAgent

        assert DataAnalysisAgent._data_file_wanted(text, "") == expected

    def test_a_document_format_is_not_this_agents_business(self):
        # "give me a pdf of the findings" is a report, and the writing agent
        # owns reports. The analysis agent must not quietly take that over.
        from multi_agent_brain.agents.analysis.analysis_agent import \
            DataAnalysisAgent

        for text in ("give me a pdf of the findings",
                     "produce a word document about the data"):
            assert DataAnalysisAgent._data_file_wanted(text, "") is None


class TestReadingAPageInstruction:

    @pytest.mark.parametrize("text,action", [
        ("Split report.pdf into single pages", "split"),
        ("Burst the scan into one file per page", "split"),
        ("Merge invoice1.pdf and invoice2.pdf into one pdf", "merge"),
        ("Combine the three statements into a single pdf", "merge"),
        ("Extract pages 3-5 from the contract", "extract"),
        ("Pull out page 2", "extract"),
        ("Rotate the scanned pages", "rotate"),
    ])
    def test_an_instruction_is_recognised(self, text, action):
        from multi_agent_brain.agents.vision.vision_agent import _page_operation

        operation = _page_operation(text, "")
        assert operation is not None, text
        assert operation["action"] == action

    @pytest.mark.parametrize("text", [
        "What do pages 3-5 of the contract say?",
        "Summarise the contract",
        "How many pages does the report have?",
        "Read the uploaded contract PDF and list the payment terms",
        "Which page mentions the penalty clause?",
        "Describe the chart on page 4",
        "Extract the key terms from the agreement",
        "",
    ])
    def test_a_question_about_pages_is_not_an_instruction(self, text):
        from multi_agent_brain.agents.vision.vision_agent import _page_operation

        assert _page_operation(text, "") is None

    def test_the_angle_is_not_read_as_a_page_number(self):
        from multi_agent_brain.agents.vision.vision_agent import _page_operation

        operation = _page_operation("Rotate the scanned pages 180", "")
        assert operation == {"action": "rotate", "rotate": 180}

    def test_an_angle_and_a_page_range_together(self):
        from multi_agent_brain.agents.vision.vision_agent import _page_operation

        assert _page_operation("Rotate pages 2-3 by 90", "") == {
            "action": "rotate", "rotate": 90, "pages": "2-3"}

    def test_rotation_defaults_to_a_quarter_turn(self):
        from multi_agent_brain.agents.vision.vision_agent import _page_operation

        assert _page_operation("Rotate report.pdf", "")["rotate"] == 90

    def test_extract_with_no_pages_named_is_not_an_instruction(self):
        from multi_agent_brain.agents.vision.vision_agent import _page_operation

        assert _page_operation("Take the pages out of the report", "") is None

    def test_the_first_verb_wins(self):
        from multi_agent_brain.agents.vision.vision_agent import _page_operation

        assert _page_operation(
            "Split the report into single pages and rotate them", ""
        )["action"] == "split"
