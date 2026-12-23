"""Files handed to a run from the dashboard: stored, used, and then deleted.

Three things have to hold, and the third is a promise made to a person rather
than a feature:

1. the bytes a browser sends become a file an agent reads, with no path typed
   anywhere;
2. a browser can never name a path, only an id, and cannot reach outside the
   store by any route;
3. an upload is gone after its TTL, even if the server was switched off for the
   whole of it.
"""
import asyncio
import json
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from multi_agent_brain.agents.base import uploaded_files
from multi_agent_brain.scheduler.execution_context import ExecutionContext
from multi_agent_brain.uploads import (META_NAME, UploadError, UploadStore,
                                       allowed_extensions, safe_filename)

CSV = b"region,amount\nNorth,120\nSouth,60\nNorth,180\nEast,90\nSouth,40\nEast,110\n"


@pytest.fixture
def store(tmp_path):
    return UploadStore(base_dir=str(tmp_path / "uploads"), ttl_hours=24,
                       max_mb=1, max_files=4)


def _age_out(store, upload, seconds_ago=60):
    """Rewrite an upload's own expiry, as the passing of a day would."""
    meta = Path(upload.path).parent / META_NAME
    raw = json.loads(meta.read_text(encoding="utf-8"))
    raw["expires_at"] = time.time() - seconds_ago
    meta.write_text(json.dumps(raw), encoding="utf-8")


# ------------------------------------------------------------------ the names

class TestSafeFilename:
    @pytest.mark.parametrize("given,expected", [
        ("orders.csv", "orders.csv"),
        ("../../../../etc/passwd", "passwd"),
        ("C:\\Windows\\System32\\config.sys", "config.sys"),
        ("data/sales/q3.csv", "q3.csv"),
        ("REPORT.PDF", "REPORT.pdf"),
        ("my report (final).docx", "my report (final).docx"),
    ])
    def test_a_name_is_reduced_to_one_harmless_component(self, given, expected):
        assert safe_filename(given) == expected

    @pytest.mark.parametrize("given", ["", "   ", ".", "..", "....", "/", "\\"])
    def test_a_name_with_nothing_left_is_rejected_not_defaulted(self, given):
        """A default like upload.bin would walk straight past the allowlist."""
        assert safe_filename(given) == ""

    def test_the_stem_is_capped_but_the_extension_survives(self):
        safe = safe_filename("x" * 400 + ".csv")
        assert safe.endswith(".csv") and len(safe) <= 110

    def test_control_characters_are_dropped(self):
        assert safe_filename("ord\x00ers\n.csv") == "orders.csv"


# ----------------------------------------------------------------- the storage

class TestStoring:
    def test_a_file_is_stored_and_listed(self, store):
        upload = store.save("orders.csv", CSV)
        assert Path(upload.path).read_bytes() == CSV
        assert [u.filename for u in store.list()] == ["orders.csv"]

    def test_the_allowlist_is_read_from_the_agents(self):
        """An allowlist maintained apart from the readers drifts from them."""
        from multi_agent_brain.agents.analysis.tabular import TABULAR_EXTENSIONS
        from multi_agent_brain.agents.vision.extractors import SUPPORTED_EXTENSIONS
        assert allowed_extensions() == (frozenset(SUPPORTED_EXTENSIONS)
                                        | frozenset(TABULAR_EXTENSIONS))

    @pytest.mark.parametrize("name", ["virus.exe", "script.bat", "archive.zip",
                                      "noextension"])
    def test_a_type_no_agent_reads_is_refused(self, store, name):
        with pytest.raises(UploadError) as caught:
            store.save(name, b"anything")
        assert "not a file type" in str(caught.value)

    def test_an_empty_file_is_refused(self, store):
        with pytest.raises(UploadError, match="empty"):
            store.save("orders.csv", b"")

    def test_a_file_over_the_cap_is_refused(self, store):
        with pytest.raises(UploadError, match="the limit is"):
            store.save("big.csv", b"x" * (2 * 1024 * 1024))

    def test_the_shelf_is_full_rather_than_evicting_silently(self, store):
        """Deleting a file somebody is about to analyse is the worse failure."""
        for index in range(store.max_files):
            store.save(f"file{index}.csv", CSV)
        with pytest.raises(UploadError, match="already held"):
            store.save("one-too-many.csv", CSV)
        assert len(store.list()) == store.max_files

    def test_two_files_of_the_same_name_do_not_collide(self, store):
        first = store.save("orders.csv", b"a,b\n1,2\n")
        second = store.save("orders.csv", b"a,b\n3,4\n")
        assert first.upload_id != second.upload_id
        assert Path(first.path).read_bytes() != Path(second.path).read_bytes()
        assert len(store.list()) == 2

    def test_what_the_dashboard_is_told_holds_no_filesystem_path(self, store):
        """A path here is a path the browser could send back."""
        described = store.save("orders.csv", CSV).as_dict()
        assert "path" not in described
        assert not any(isinstance(v, str) and ("/" in v or "\\" in v)
                       for v in described.values())


# ------------------------------------------------------------------ resolution

class TestResolving:
    def test_an_id_becomes_a_path(self, store):
        upload = store.save("orders.csv", CSV)
        assert store.resolve([upload.upload_id]) == [str(Path(upload.path).resolve())]

    def test_an_unknown_id_is_skipped_not_raised(self, store):
        assert store.resolve(["nope", ""]) == []

    def test_an_expired_id_no_longer_resolves(self, store):
        upload = store.save("orders.csv", CSV)
        _age_out(store, upload)
        assert store.resolve([upload.upload_id]) == []

    def test_every_resolved_path_sits_inside_the_store(self, store):
        ids = [store.save(f"f{i}.csv", CSV).upload_id for i in range(3)]
        for path in store.resolve(ids):
            assert Path(path).resolve().is_relative_to(store.base_dir)


# ------------------------------------------------------------------- retention

class TestRetention:
    def test_an_expired_upload_and_its_directory_are_deleted(self, store):
        keep = store.save("keep.csv", CSV)
        old = store.save("old.csv", CSV)
        _age_out(store, old)

        removed = store.purge_expired()

        assert removed == [old.upload_id]
        assert not Path(old.path).parent.exists()
        assert Path(keep.path).is_file()

    def test_a_server_that_was_off_sweeps_before_anything_is_listed(self, store):
        """The promise is 24 hours, not 24 hours of uptime."""
        upload = store.save("orders.csv", CSV)
        _age_out(store, upload, seconds_ago=3600)

        restarted = UploadStore(base_dir=str(store.base_dir), ttl_hours=24)

        assert restarted.list() == []
        assert not Path(upload.path).parent.exists()

    def test_the_expiry_is_recorded_not_derived_from_the_file(self, store):
        """mtime changes if anything touches the file; a promise must not."""
        upload = store.save("orders.csv", CSV)
        meta = json.loads((Path(upload.path).parent / META_NAME)
                          .read_text(encoding="utf-8"))
        assert meta["expires_at"] == pytest.approx(upload.uploaded_at + 24 * 3600)

        Path(upload.path).touch()
        assert store.get(upload.upload_id).expires_at == pytest.approx(
            meta["expires_at"])

    def test_listing_never_offers_an_expired_file(self, store):
        upload = store.save("orders.csv", CSV)
        _age_out(store, upload)
        assert store.list() == []
        assert store.get(upload.upload_id) is None

    def test_a_file_can_be_removed_before_its_day_is_up(self, store):
        upload = store.save("orders.csv", CSV)
        assert store.delete(upload.upload_id) is True
        assert not Path(upload.path).parent.exists()
        assert store.delete(upload.upload_id) is False

    @pytest.mark.parametrize("bad_id", ["../outputs", "..", "a/b", "", "  "])
    def test_delete_cannot_be_aimed_outside_the_store(self, store, bad_id):
        store.save("orders.csv", CSV)
        assert store.delete(bad_id) is False
        assert len(store.list()) == 1

    def test_debris_without_metadata_is_cleaned_up(self, store):
        """An interrupted write must not sit in the directory forever."""
        debris = store.base_dir / "halfwritten"
        debris.mkdir()
        (debris / "x.csv").write_bytes(CSV)
        import os
        old = time.time() - 7200
        os.utime(debris, (old, old))

        store.purge_expired()

        assert not debris.exists()


# ------------------------------------------------------------- the HTTP surface

@pytest.fixture
def client(tmp_path, monkeypatch):
    from multi_agent_brain.ui import server
    monkeypatch.setattr(server, "UPLOADS",
                        UploadStore(base_dir=str(tmp_path / "uploads"),
                                    ttl_hours=24, max_mb=1, max_files=4))
    with TestClient(server.app) as test_client:
        yield test_client, server


class TestTheEndpoints:
    def test_an_empty_store_describes_its_own_rules(self, client):
        test_client, _ = client
        body = test_client.get("/api/uploads").json()
        assert body["count"] == 0
        assert body["ttl_hours"] == 24
        assert ".csv" in body["extensions"]

    def test_a_file_is_accepted(self, client):
        test_client, _ = client
        response = test_client.post(
            "/api/uploads", files=[("files", ("orders.csv", CSV, "text/csv"))])
        assert response.status_code == 201
        body = response.json()
        assert [s["filename"] for s in body["stored"]] == ["orders.csv"]
        assert body["count"] == 1

    def test_one_bad_file_does_not_throw_away_the_good_ones(self, client):
        """A partial refusal names what was taken and why the rest was not."""
        test_client, _ = client
        response = test_client.post("/api/uploads", files=[
            ("files", ("orders.csv", CSV, "text/csv")),
            ("files", ("notes.md", b"# hi", "text/markdown")),
            ("files", ("virus.exe", b"MZ", "application/octet-stream")),
        ])
        body = response.json()
        assert sorted(s["filename"] for s in body["stored"]) == ["notes.md",
                                                                 "orders.csv"]
        assert [r["filename"] for r in body["rejected"]] == ["virus.exe"]
        assert "not a file type" in body["rejected"][0]["reason"]

    def test_a_traversing_name_is_stored_as_a_leaf_or_refused(self, client):
        test_client, server = client
        test_client.post("/api/uploads", files=[
            ("files", ("../../../../etc/passwd.csv", CSV, "text/csv"))])
        stored = server.UPLOADS.list()
        assert [u.filename for u in stored] == ["passwd.csv"]
        assert Path(stored[0].path).resolve().is_relative_to(
            server.UPLOADS.base_dir)

    def test_sending_nothing_is_a_bad_request(self, client):
        test_client, _ = client
        assert test_client.post("/api/uploads", data={"x": "1"}).status_code == 400

    def test_a_file_can_be_deleted_over_http(self, client):
        test_client, _ = client
        upload_id = test_client.post(
            "/api/uploads",
            files=[("files", ("orders.csv", CSV, "text/csv"))]
        ).json()["stored"][0]["upload_id"]

        response = test_client.delete(f"/api/uploads/{upload_id}")
        assert response.status_code == 200
        assert response.json()["count"] == 0

    @pytest.mark.parametrize("bad", ["unknown", "..", "..%2F..%2Foutputs"])
    def test_deleting_something_that_is_not_an_upload_is_a_404(self, client, bad):
        test_client, _ = client
        assert test_client.delete(f"/api/uploads/{bad}").status_code == 404

    def test_the_upload_directory_is_not_served(self, client):
        """Uploads are inputs for agents, not content to hand back out."""
        test_client, _ = client
        test_client.post("/api/uploads",
                         files=[("files", ("orders.csv", CSV, "text/csv"))])
        assert test_client.get("/uploads/orders.csv").status_code == 404


# -------------------------------------------------- the agents read an upload

class TestAgentsReceiveUploads:
    def _context(self, paths, description="Summarise the uploaded spreadsheet",
                 goal="Summarise the spreadsheet I uploaded", tools=()):
        return ExecutionContext(
            task_id="T1", user_goal=goal, task_description=description,
            resolved_inputs={}, available_tools=list(tools),
            metadata={"uploads": [str(p) for p in paths]})

    def test_the_helper_finds_what_the_run_was_given(self, store):
        upload = store.save("orders.csv", CSV)
        context = self._context([upload.path])
        assert uploaded_files(context) == [upload.path]

    def test_the_helper_filters_to_the_kinds_this_agent_reads(self, store):
        sheet = store.save("orders.csv", CSV)
        note = store.save("notes.md", b"# hi")
        context = self._context([sheet.path, note.path])
        assert uploaded_files(context, {".csv"}) == [sheet.path]

    def test_a_file_deleted_mid_run_is_not_offered(self, store):
        """An upload's day can run out while the run is still going."""
        upload = store.save("orders.csv", CSV)
        context = self._context([upload.path])
        store.delete(upload.upload_id)
        assert uploaded_files(context) == []

    def test_a_run_with_no_uploads_is_unaffected(self):
        context = ExecutionContext(
            task_id="T1", user_goal="g", task_description="d",
            resolved_inputs={}, available_tools=[], metadata={})
        assert uploaded_files(context) == []

    @pytest.mark.asyncio
    async def test_the_analysis_agent_reads_an_uploaded_csv(self, store, tmp_path):
        """No path is typed anywhere: this is the whole point of uploading."""
        from multi_agent_brain.agents.analysis.analysis_agent import DataAnalysisAgent

        upload = store.save("sales.csv", CSV)
        agent = DataAnalysisAgent(narration=False,
                                  output_dir=str(tmp_path / "analysis_out"))
        result = await agent.execute(self._context([upload.path]))

        assert result.status == "success"
        contract = result.metadata["output_contract"]
        assert [Path(p).name for p in contract["dataset_paths"]] == ["sales.csv"]
        assert contract["datasets"][0]["rows"] == 6

    @pytest.mark.asyncio
    async def test_the_named_upload_is_the_one_analysed(self, store, tmp_path):
        from multi_agent_brain.agents.analysis.analysis_agent import DataAnalysisAgent

        store.save("other.csv", b"x,y\n1,2\n")
        wanted = store.save("sales.csv", CSV)
        paths = [u.path for u in store.list()]

        agent = DataAnalysisAgent(narration=False,
                                  output_dir=str(tmp_path / "analysis_out"))
        result = await agent.execute(self._context(
            paths, description="Summarise sales.csv", goal="Summarise sales.csv"))

        assert result.status == "success"
        assert [Path(p).name
                for p in result.metadata["output_contract"]["dataset_paths"]] == [
            "sales.csv"]
        assert Path(wanted.path).is_file()

    @pytest.mark.asyncio
    async def test_several_uploaded_documents_are_refused_not_guessed_between(
            self, store, tmp_path):
        """Reading the wrong document is a silent wrong answer; refusing is not."""
        from multi_agent_brain.agents.vision.vision_agent import VisionAgent

        store.save("one.md", b"# one\n\nalpha\n")
        store.save("two.md", b"# two\n\nbeta\n")
        paths = [u.path for u in store.list()]

        agent = VisionAgent()
        result = await agent.execute(self._context(
            paths, description="Read the uploaded document",
            goal="Read the uploaded document"))

        assert result.status == "failed"
        assert "2 documents were uploaded" in (result.error or "")
        assert len(result.metadata["candidates"]) == 2


# --------------------------------------------------------- the run carries them

class TestTheRunCarriesUploads:
    def test_build_system_puts_the_paths_in_the_run_metadata(self, tmp_path):
        from multi_agent_brain.models.execution_plan import (ExecutionPlan,
                                                             TaskExecutionDetail)
        from multi_agent_brain.runtime import build_system

        plan = ExecutionPlan(
            plan_id="uploads-probe", user_goal="g",
            tasks=[TaskExecutionDetail(task_id="T1", description="d")],
            dependency_graph={}, execution_stages=[])
        scheduler, _ = build_system(
            plan, output_base_dir=str(tmp_path / "out"),
            uploaded_files=["C:/tmp/orders.csv"])

        assert scheduler.executor.run_metadata["uploads"] == ["C:/tmp/orders.csv"]

    def test_a_run_without_uploads_has_no_uploads_key(self, tmp_path):
        from multi_agent_brain.models.execution_plan import (ExecutionPlan,
                                                             TaskExecutionDetail)
        from multi_agent_brain.runtime import build_system

        plan = ExecutionPlan(
            plan_id="uploads-probe-2", user_goal="g",
            tasks=[TaskExecutionDetail(task_id="T1", description="d")],
            dependency_graph={}, execution_stages=[])
        scheduler, _ = build_system(plan, output_base_dir=str(tmp_path / "out"))

        assert "uploads" not in scheduler.executor.run_metadata
