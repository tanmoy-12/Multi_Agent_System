"""The files a run produced, and getting them out of the dashboard.

Two things are being held to account here. That the right files are offered:
an agent's ``artifacts`` list mixes what it wrote with what it read, and only
the first kind is this system's to hand over. And that nothing else can be
pulled through the download endpoint, whatever the browser puts in the query
string -- the path is checked on arrival, not trusted because the page was the
one that displayed it.
"""

import json
import os
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from multi_agent_brain.ui import artifacts as mod
from multi_agent_brain.ui.artifacts import (ArtifactError, artifact_roots,
                                            describe, describe_all,
                                            is_downloadable, is_viewable,
                                            media_type, resolve)


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """An output tree of its own, so a test never reads the project's."""
    root = tmp_path / "outputs"
    (root / "documents").mkdir(parents=True)
    monkeypatch.setattr(mod.settings, "OUTPUT_DIR", str(root))
    for name in ("ANALYSIS_OUTPUT_DIR", "REASONING_OUTPUT_DIR",
                 "RESEARCH_OUTPUT_DIR", "WRITING_OUTPUT_DIR",
                 "CODING_WORKSPACE_DIR"):
        monkeypatch.setattr(mod.settings, name, str(root / name.lower()))
    return root


@pytest.fixture
def report(outputs):
    path = outputs / "documents" / "report.pdf"
    path.write_bytes(b"%PDF-1.4 pretend")
    return path


# ------------------------------------------------------------------ the roots

class TestTheRoots:
    def test_every_output_setting_becomes_a_root(self, outputs):
        roots = {str(r) for r in artifact_roots()}
        assert str(outputs) in roots
        assert str(outputs / "writing_output_dir") in roots

    def test_an_agent_pointed_elsewhere_is_still_served(self, tmp_path,
                                                        monkeypatch, outputs):
        """The roots are read from settings, not hard-coded to ``outputs``."""
        far = tmp_path / "somewhere_else"
        far.mkdir()
        monkeypatch.setattr(mod.settings, "WRITING_OUTPUT_DIR", str(far))
        wrote = far / "doc.docx"
        wrote.write_bytes(b"PK\x03\x04")
        assert is_downloadable(str(wrote))

    def test_a_blank_setting_is_not_a_root(self, monkeypatch, outputs):
        """An empty string resolves to the working directory, which would make

        every file in the project downloadable."""
        monkeypatch.setattr(mod.settings, "RESEARCH_OUTPUT_DIR", "")
        assert all(str(r) != os.getcwd() for r in artifact_roots())


# ------------------------------------------------------------- the containment

class TestWhatMayBeSent:
    def test_a_file_in_the_output_tree_is_downloadable(self, report):
        assert is_downloadable(str(report))

    def test_a_file_outside_it_is_not(self, tmp_path, outputs):
        elsewhere = tmp_path / "private.txt"
        elsewhere.write_text("secrets")
        assert not is_downloadable(str(elsewhere))

    def test_a_dataset_the_run_read_is_listed_but_not_sent(self, tmp_path,
                                                           outputs):
        """The vision agent reports the documents it read as artifacts. Those

        are the user's own files, in the user's own places; the dashboard names
        them and stops there."""
        read = tmp_path / "contract.pdf"
        read.write_bytes(b"%PDF")
        described = describe(str(read))
        assert described["name"] == "contract.pdf"
        assert described["downloadable"] is False

    @pytest.mark.parametrize("escape", [
        "{root}/../escape.txt",
        "{root}/documents/../../escape.txt",
        "{root}/documents/./../../escape.txt",
    ])
    def test_traversal_out_of_the_tree_is_refused(self, outputs, tmp_path,
                                                  escape):
        (tmp_path / "escape.txt").write_text("no")
        with pytest.raises(ArtifactError):
            resolve(escape.format(root=outputs))

    def test_a_sibling_directory_with_the_same_prefix_is_not_inside(
            self, tmp_path, outputs):
        """``outputs_old`` must not be read as being under ``outputs``."""
        sibling = tmp_path / "outputs_old"
        sibling.mkdir()
        stale = sibling / "report.pdf"
        stale.write_bytes(b"%PDF")
        assert not is_downloadable(str(stale))

    def test_a_directory_is_not_a_file(self, outputs):
        with pytest.raises(ArtifactError):
            resolve(str(outputs / "documents"))

    def test_a_file_that_was_never_written_is_refused(self, outputs):
        with pytest.raises(ArtifactError):
            resolve(str(outputs / "documents" / "ghost.pdf"))

    def test_nothing_named_says_so(self):
        with pytest.raises(ArtifactError, match="no file was named"):
            resolve("")

    def test_the_refusal_does_not_say_which_kind_it_was(self, outputs,
                                                        tmp_path):
        """A missing file and a forbidden one read the same. The difference

        only matters to someone mapping the disk through this endpoint."""
        outside = tmp_path / "private.txt"
        outside.write_text("secrets")
        missing = str(outputs / "ghost.pdf")
        with pytest.raises(ArtifactError) as forbidden:
            resolve(str(outside))
        with pytest.raises(ArtifactError) as absent:
            resolve(missing)
        assert str(forbidden.value) == str(absent.value)

    def test_a_symlink_is_judged_on_where_it_lands(self, outputs, tmp_path):
        """A link planted in the output tree does not make its target ours."""
        target = tmp_path / "private.txt"
        target.write_text("secrets")
        link = outputs / "documents" / "link.txt"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            pytest.skip("this account cannot create symlinks")
        assert not is_downloadable(str(link))
        with pytest.raises(ArtifactError):
            resolve(str(link))

    def test_resolution_follows_the_link_inside_the_tree(self, outputs,
                                                         report):
        """A link is not refused for being a link -- only for where it goes."""
        link = outputs / "documents" / "latest.pdf"
        try:
            link.symlink_to(report)
        except (OSError, NotImplementedError):
            pytest.skip("this account cannot create symlinks")
        assert is_downloadable(str(link))


# ---------------------------------------------------------------- the describing

class TestDescribing:
    def test_the_size_is_the_file_on_disk(self, report):
        assert describe(str(report))["size"] == len(b"%PDF-1.4 pretend")

    def test_a_file_that_is_not_ours_has_no_size(self, tmp_path, outputs):
        other = tmp_path / "theirs.csv"
        other.write_text("a,b\n1,2\n")
        assert describe(str(other))["size"] is None

    @pytest.mark.parametrize("name,kind", [
        ("a.pdf", "PDF"), ("a.docx", "Word"), ("a.xlsx", "Excel"),
        ("a.md", "Markdown"), ("a.txt", "Text"), ("a.png", "Image"),
        ("a.csv", "CSV"), ("a.html", "HTML"),
    ])
    def test_each_kind_has_a_name_a_person_reads(self, name, kind):
        assert describe(name)["kind"] == kind

    def test_an_unknown_extension_still_gets_a_label(self):
        assert describe("a.parquet")["kind"] == "PARQUET"

    def test_a_file_with_no_extension_is_just_a_file(self):
        assert describe("LICENSE")["kind"] == "File"

    def test_the_path_is_kept_whatever_the_verdict(self, tmp_path, outputs):
        """The path is what tells the user where the file actually is."""
        far = str(tmp_path / "deep" / "nested" / "thing.csv")
        assert describe(far)["path"] == far

    def test_produced_files_are_listed_before_the_ones_read(self, outputs,
                                                            report, tmp_path):
        read = tmp_path / "aaa_source.pdf"
        read.write_bytes(b"%PDF")
        order = describe_all([str(read), str(report)])
        assert [item["downloadable"] for item in order] == [True, False]

    def test_describing_nothing_is_an_empty_list(self):
        assert describe_all([]) == []


# -------------------------------------------------------------- what may render

class TestWhatTheBrowserMayRender:
    @pytest.mark.parametrize("name", ["a.pdf", "a.png", "a.md", "a.txt",
                                      "a.csv", "a.json"])
    def test_safe_types_may_be_viewed(self, name):
        assert is_viewable(name)

    def test_an_exported_html_document_is_never_viewed_inline(self):
        """It is built from model output. Rendered in this origin its script

        would run against the dashboard; downloaded, it opens from the disk,
        where it cannot reach anything here."""
        assert not is_viewable("report.html")

    @pytest.mark.parametrize("name", ["a.docx", "a.xlsx", "a.pptx"])
    def test_office_formats_are_downloads(self, name):
        assert not is_viewable(name)

    def test_markdown_is_served_as_plain_text(self):
        """Not text/markdown: a browser that does not know the type may fall

        back to sniffing, and the document's own HTML would render."""
        assert media_type("a.md").startswith("text/plain")

    def test_the_five_formats_all_have_a_type(self):
        for name in ("a.pdf", "a.docx", "a.xlsx", "a.md", "a.txt"):
            assert media_type(name) != "application/octet-stream"

    def test_an_unknown_type_is_not_guessed(self):
        assert media_type("a.bin") == "application/octet-stream"


# ------------------------------------------------------------- the HTTP surface

@pytest.fixture
def client(outputs):
    from multi_agent_brain.ui import server
    with TestClient(server.app) as test_client:
        yield test_client


class TestTheDownloadEndpoint:
    def test_a_produced_file_comes_back(self, client, report):
        response = client.get("/api/artifact", params={"path": str(report)})
        assert response.status_code == 200
        assert response.content == b"%PDF-1.4 pretend"

    def test_it_is_sent_with_its_own_name(self, client, report):
        response = client.get("/api/artifact", params={"path": str(report)})
        assert 'filename="report.pdf"' in response.headers["content-disposition"]

    def test_saving_is_the_default(self, client, report):
        response = client.get("/api/artifact", params={"path": str(report)})
        assert response.headers["content-disposition"].startswith("attachment")

    def test_viewing_is_offered_for_a_pdf(self, client, report):
        response = client.get("/api/artifact",
                              params={"path": str(report), "view": "1"})
        assert response.headers["content-disposition"].startswith("inline")

    def test_an_html_export_downloads_even_when_viewing_is_asked(self, client,
                                                                 outputs):
        page = outputs / "documents" / "report.html"
        page.write_text("<script>alert(1)</script>", encoding="utf-8")
        response = client.get("/api/artifact",
                              params={"path": str(page), "view": "1"})
        assert response.headers["content-disposition"].startswith("attachment")

    def test_the_stated_type_may_not_be_second_guessed(self, client, report):
        response = client.get("/api/artifact", params={"path": str(report)})
        assert response.headers["x-content-type-options"] == "nosniff"

    @pytest.mark.parametrize("bad", ["", "..", "/etc/passwd",
                                     "C:/Windows/win.ini"])
    def test_a_path_outside_the_tree_is_a_404(self, client, bad, outputs):
        response = client.get("/api/artifact", params={"path": bad})
        assert response.status_code == 404
        assert "error" in response.json()

    def test_traversal_through_the_query_string_is_a_404(self, client, outputs,
                                                         tmp_path):
        (tmp_path / "private.txt").write_text("secrets")
        response = client.get(
            "/api/artifact",
            params={"path": f"{outputs}/documents/../../private.txt"})
        assert response.status_code == 404

    def test_the_output_directory_is_not_mounted(self, client, report):
        """Only the endpoint serves files, and it checks each one. A mount

        would serve whatever anything later decides to write under there."""
        assert client.get("/outputs/documents/report.pdf").status_code == 404


# ------------------------------------------------------------------- the run

class TestTheRunReportsItsFiles:
    def test_the_summary_describes_each_artifact(self, outputs, report,
                                                 tmp_path):
        """What the runner puts in the summary is what the page renders."""
        read = tmp_path / "source.csv"
        read.write_text("a,b\n1,2\n")
        summary = describe_all({str(report), str(read)})
        produced = [item for item in summary if item["downloadable"]]
        assert [item["name"] for item in produced] == ["report.pdf"]
        assert produced[0]["kind"] == "PDF"
        assert produced[0]["size"] > 0

    def test_the_summary_survives_json(self, outputs, report):
        """It travels to the browser over the websocket as JSON."""
        round_tripped = json.loads(json.dumps(describe_all([str(report)])))
        assert round_tripped[0]["name"] == "report.pdf"
