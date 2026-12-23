"""Tests for the Vision / Document Agent.

Runs fully offline: the Ollama clients and the embedding provider are substituted, so the
suite exercises extraction, chunking, retrieval, grounding and the agent's control flow
without a model server.
"""
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest

from multi_agent_brain.agents.vision import VisionAgent
from multi_agent_brain.agents.vision.chunker import (
    ChunkConfig, chunk_document, estimate_tokens,
)
from multi_agent_brain.agents.vision.document import (
    Block, BlockKind, Document, ExtractionError, Page,
)
from multi_agent_brain.agents.vision.extractors import (
    ExtractionLimits, SUPPORTED_EXTENSIONS, extract_document,
)
from multi_agent_brain.agents.vision.grounding import (
    AnswerPayload, GroundingVerifier, build_context, clean_answer_text,
    normalize_for_match, parse_answer,
)
from multi_agent_brain.agents.vision.retriever import (
    HybridRetriever, RetrievalConfig, RetrievedChunk,
)
from multi_agent_brain.agents.vision.vision_backend import (
    VisionBackendError, VisionCapability, is_degenerate, normalize_image,
)
from multi_agent_brain.scheduler.execution_context import ExecutionContext


# --------------------------------------------------------------------------- doubles

class FakeEmbedder:
    """Deterministic hashing embedder: real cosine behaviour, no model download."""

    DIM = 64

    def embed(self, text):
        return self.embed_batch([text])[0]

    def embed_batch(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * self.DIM
            for token in text.lower().split():
                # crc32, not hash(): PYTHONHASHSEED randomises str hashing per process,
                # which would make these tests pass or fail depending on the run.
                vector[zlib.crc32(token.encode()) % self.DIM] += 1.0
            norm = sum(v * v for v in vector) ** 0.5 or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


class FakeClient:
    """Stands in for OllamaClient."""

    def __init__(self, model="fake-model", responses=None, supports_images=True,
                 available=True, raises=None):
        self.model = model
        self._responses = list(responses or [])
        self._supports_images = supports_images
        self._available = available
        self._raises = raises
        self.prompts = []

    async def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self._raises:
            raise self._raises
        if not self._responses:
            return ""
        value = self._responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    async def probe(self, expect_images):
        detail = "" if self._supports_images else "no vision support"
        return VisionCapability(self.model, self._available,
                                self._supports_images, detail)


def answer_json(answer, citations=(), quotes=(), insufficient=False, missing=""):
    return json.dumps({
        "answer": answer, "citations": list(citations), "quotes": list(quotes),
        "insufficient_evidence": insufficient, "missing": missing,
    })


def make_context(task_id, description, inputs=None, tools=None):
    return ExecutionContext(task_id=task_id, user_goal="demo",
                            task_description=description,
                            resolved_inputs=inputs or {},
                            available_tools=list(tools or []))


def make_agent(text_responses=None, vision=None, **kwargs):
    kwargs.setdefault("embedding_provider", FakeEmbedder())
    return VisionAgent(
        text_client=FakeClient(responses=text_responses or []),
        vision_client=vision or FakeClient(model="fake-vision"),
        **kwargs,
    )


# ------------------------------------------------------------------------- fixtures

REPORT_TEXT = (
    "# Quarterly Report\n\n"
    "Revenue for Q3 was 1,250,000 USD across all regions.\n\n"
    "## Risks\n\n"
    "Supply chain delays affected 14 shipments. Invoice 8842-B is still unpaid.\n"
)


@pytest.fixture
def md_file(tmp_path):
    path = tmp_path / "report.md"
    path.write_text(REPORT_TEXT, encoding="utf-8")
    return path


@pytest.fixture
def pdf_file(tmp_path):
    fitz = pytest.importorskip("pymupdf")
    path = tmp_path / "doc.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Document ID: DAT-2026-001", fontsize=14)
    page.insert_text((72, 140), "Permissions   8 tests   100% passed", fontsize=11)
    page2 = doc.new_page()
    page2.insert_text((72, 100), "Scheduler dependency ordering is correct.", fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


# ----------------------------------------------------------------------- extraction

def test_extract_markdown_keeps_structure(md_file):
    doc = extract_document(str(md_file))
    assert doc.doc_type == "text"
    kinds = [b.kind for b in doc.pages[0].blocks]
    assert BlockKind.HEADING in kinds
    headings = [b.text for b in doc.pages[0].blocks if b.kind == BlockKind.HEADING]
    assert "Quarterly Report" in headings and "Risks" in headings


def test_extract_pdf_pages_and_text(pdf_file):
    doc = extract_document(str(pdf_file))
    assert doc.doc_type == "pdf"
    assert doc.page_count == 2
    assert "DAT-2026-001" in doc.text
    assert doc.pages_needing_ocr == []


def test_extract_docx_tables_and_headings(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "r.docx"
    document = docx.Document()
    document.add_heading("Summary", level=1)
    document.add_paragraph("Total is 4,320.50 INR.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Region"
    table.cell(0, 1).text = "Units"
    table.cell(1, 0).text = "North"
    table.cell(1, 1).text = "500"
    document.save(str(path))

    doc = extract_document(str(path))
    assert doc.doc_type == "docx"
    text = doc.text
    assert "Total is 4,320.50 INR." in text
    # The pipe layout keeps a row's cells on one line with its header.
    assert "Region | Units" in text and "North | 500" in text


def test_extract_xlsx_sheets_become_pages(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "s.xlsx"
    wb = openpyxl.Workbook()
    wb.active.title = "Sales"
    wb.active.append(["Product", "Qty"])
    wb.active.append(["Widget", 120])
    wb.create_sheet("Notes").append(["ref", "AUD-7781"])
    wb.save(str(path))

    doc = extract_document(str(path))
    assert doc.page_count == 2
    assert "sheet 'Sales'" in doc.pages[0].label
    assert "AUD-7781" in doc.text


def test_extract_html_skips_script_and_style(tmp_path):
    path = tmp_path / "p.html"
    path.write_text("<html><head><style>p{color:red}</style></head><body>"
                    "<h1>Invoice</h1><p>Total due: 4,320.50 INR</p>"
                    "<script>alert(1)</script></body></html>", encoding="utf-8")
    doc = extract_document(str(path))
    assert "Total due: 4,320.50 INR" in doc.text
    assert "alert" not in doc.text and "color:red" not in doc.text


def test_extract_csv_repeats_header_per_block(tmp_path):
    path = tmp_path / "d.csv"
    rows = ["name,score,city"] + [f"p{i},{i},city{i}" for i in range(100)]
    path.write_text("\n".join(rows), encoding="utf-8")
    doc = extract_document(str(path))
    blocks = doc.pages[0].blocks
    assert len(blocks) > 1
    # Every slab must carry the header, or a retrieved row is uninterpretable.
    assert all(b.text.startswith("name | score | city") for b in blocks)


def test_extract_decodes_non_utf8_text(tmp_path):
    path = tmp_path / "latin.txt"
    path.write_bytes("Café résumé naïve".encode("cp1252"))
    doc = extract_document(str(path))
    assert doc.text.strip() == "Café résumé naïve"


def test_extract_image_is_marked_for_ocr(tmp_path):
    Image = pytest.importorskip("PIL.Image", reason="Pillow required")
    from PIL import Image as PILImage
    path = tmp_path / "pic.png"
    PILImage.new("RGB", (40, 20), "white").save(str(path))
    doc = extract_document(str(path))
    assert doc.doc_type == "image"
    assert doc.pages_needing_ocr == [1]
    assert doc.char_count == 0


# ------------------------------------------------------------- extraction failures

def test_missing_file_raises_not_found(tmp_path):
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(tmp_path / "nope.pdf"))
    assert exc.value.reason == "NOT_FOUND"


def test_directory_raises(tmp_path):
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(tmp_path))
    assert exc.value.reason == "NOT_A_FILE"


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(path))
    assert exc.value.reason == "EMPTY"


def test_oversized_file_raises(tmp_path):
    path = tmp_path / "big.txt"
    path.write_text("x" * 5000, encoding="utf-8")
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(path), ExtractionLimits(max_file_mb=0))
    assert exc.value.reason == "TOO_LARGE"


def test_corrupt_pdf_raises_corrupt(tmp_path):
    pytest.importorskip("pymupdf")
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nnot actually a pdf\n")
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(path))
    assert exc.value.reason == "CORRUPT"


def test_encrypted_pdf_reports_clearly(tmp_path):
    fitz = pytest.importorskip("pymupdf")
    path = tmp_path / "locked.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), "secret", fontsize=12)
    doc.save(str(path), encryption=fitz.PDF_ENCRYPT_AES_256,
             user_pw="pw", owner_pw="pw")
    doc.close()
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(path))
    assert exc.value.reason == "ENCRYPTED"
    assert "password" in str(exc.value).lower()


def test_legacy_doc_gives_actionable_message(tmp_path):
    path = tmp_path / "old.doc"
    path.write_bytes(b"\xd0\xcf\x11\xe0 fake")
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(path))
    assert exc.value.reason == "UNSUPPORTED_FORMAT"
    assert ".docx" in str(exc.value)


def test_unknown_extension_lists_supported(tmp_path):
    path = tmp_path / "thing.xyz"
    path.write_text("data", encoding="utf-8")
    with pytest.raises(ExtractionError) as exc:
        extract_document(str(path))
    assert exc.value.reason == "UNSUPPORTED_FORMAT"
    assert ".pdf" in str(exc.value)


def test_pdf_page_cap_is_reported(tmp_path):
    fitz = pytest.importorskip("pymupdf")
    path = tmp_path / "many.pdf"
    doc = fitz.open()
    for i in range(5):
        doc.new_page().insert_text((72, 100), f"page {i} content here", fontsize=11)
    doc.save(str(path))
    doc.close()
    extracted = extract_document(str(path), ExtractionLimits(max_pages=2))
    assert extracted.page_count == 2
    assert any("only the first 2" in w.lower() for w in extracted.warnings)


# ------------------------------------------------------------------------ chunking

def _doc_with(blocks, pages=1):
    document = Document(path="p", filename="f.txt", doc_type="text")
    for number in range(1, pages + 1):
        document.pages.append(Page(number=number, label=f"page {number}",
                                   blocks=list(blocks)))
    return document


def test_chunks_carry_page_provenance(pdf_file):
    doc = extract_document(str(pdf_file))
    chunks = chunk_document(doc)
    assert chunks
    assert all(c.pages for c in chunks)
    assert all(c.source_file == "doc.pdf" for c in chunks)
    assert chunks[0].citation().startswith("p.")


def test_chunker_does_not_duplicate_content(md_file):
    """A short chunk must not be reproduced whole inside its successor."""
    doc = extract_document(str(md_file))
    for chunk in chunk_document(doc):
        sentence = "Revenue for Q3 was 1,250,000 USD across all regions."
        assert chunk.text.count(sentence) <= 1


def test_oversized_table_splits_and_repeats_header():
    rows = ["Name | Qty"] + [f"item{i} | {i}" for i in range(400)]
    block = Block(kind=BlockKind.TABLE, text="\n".join(rows))
    chunks = chunk_document(_doc_with([block]), ChunkConfig(target_tokens=120))
    assert len(chunks) > 1
    # Every chunk must carry the header somewhere, so a retrieved row stays readable.
    # It is not always line 1: the overlap carry from the previous chunk precedes it.
    assert all("Name | Qty" in c.text for c in chunks)
    assert chunks[0].text.splitlines()[0] == "Name | Qty"


def test_headings_become_section_path():
    blocks = [
        Block(kind=BlockKind.HEADING, text="Methods", level=1),
        Block(kind=BlockKind.PARAGRAPH, text="We sampled 30 sites across the region."),
    ]
    chunks = chunk_document(_doc_with(blocks))
    assert any("Methods" in c.section_path for c in chunks)


def test_tiny_trailing_chunks_are_merged():
    blocks = [Block(kind=BlockKind.PARAGRAPH, text="word " * 200),
              Block(kind=BlockKind.PARAGRAPH, text="tail")]
    chunks = chunk_document(_doc_with(blocks), ChunkConfig(target_tokens=100))
    assert all(c.token_estimate >= 10 for c in chunks)


def test_token_estimate_is_conservative():
    assert estimate_tokens("") == 0
    assert estimate_tokens("one two three") >= 3


# ----------------------------------------------------------------------- retrieval

def _index(texts):
    blocks = [Block(kind=BlockKind.PARAGRAPH, text=t) for t in texts]
    chunks = chunk_document(_doc_with(blocks), ChunkConfig(target_tokens=40,
                                                          overlap_tokens=0,
                                                          min_tokens=1))
    retriever = HybridRetriever(FakeEmbedder(), RetrievalConfig(top_k=5))
    retriever.index(chunks)
    return retriever


def test_literal_identifier_is_retrieved():
    """Exact-ID lookup is the case dense-only retrieval loses."""
    retriever = _index([
        "General discussion of billing policy and invoice handling procedures.",
        "The outstanding item is invoice 8842-B which remains unpaid at this time.",
        "Shipping terms and delivery windows for the northern region are listed here.",
    ])
    report = retriever.search("invoice 8842-B")
    assert report.results
    assert "8842-b" in report.results[0].chunk.text.lower()


def test_unrelated_query_reports_no_evidence():
    retriever = _index([
        "Memory operations preserve data isolation across tenants in all cases.",
        "Permission checks block restricted file paths during request handling.",
    ])
    report = retriever.search("What is the capital of France?")
    assert not report.has_evidence(retriever.config)
    assert report.term_coverage == 0.0


def test_retrieval_degrades_to_lexical_without_embeddings():
    blocks = [Block(kind=BlockKind.PARAGRAPH,
                    text="The audit reference is AUD-7781 for this quarter.")]
    chunks = chunk_document(_doc_with(blocks), ChunkConfig(min_tokens=1))

    class Broken:
        def embed_batch(self, texts):
            raise RuntimeError("no model available")

        def embed(self, text):
            raise RuntimeError("no model available")

    retriever = HybridRetriever(Broken(), RetrievalConfig(top_k=3))
    retriever.index(chunks)
    assert retriever.dense_available is False
    report = retriever.search("AUD-7781")
    assert report.results
    assert any("keyword search only" in note for note in report.notes)


def test_empty_corpus_is_handled():
    retriever = HybridRetriever(FakeEmbedder())
    retriever.index([])
    report = retriever.search("anything")
    assert report.results == []
    assert not report.has_evidence(retriever.config)


# ----------------------------------------------------------------------- grounding

def _excerpt(text, pages=(1,), from_ocr=False):
    blocks = [Block(kind=BlockKind.PARAGRAPH, text=text)]
    chunk = chunk_document(_doc_with(blocks), ChunkConfig(min_tokens=1))[0]
    chunk.pages = list(pages)
    chunk.page_labels = [f"page {n}" for n in pages]
    chunk.from_ocr = from_ocr
    return RetrievedChunk(chunk=chunk, score=1.0)


def test_verified_quote_passes():
    excerpts = [_excerpt("Permissions   8 tests   100% passed")]
    payload = AnswerPayload(answer="8 [1]", citations=[1],
                            quotes=["Permissions   8 tests   100% passed"])
    result = GroundingVerifier().verify(payload, excerpts)
    assert result.grounded
    assert result.verified_quotes


def test_invented_quote_is_caught():
    excerpts = [_excerpt("Permissions   8 tests   100% passed")]
    payload = AnswerPayload(answer="12 [1]", citations=[1],
                            quotes=["Permissions 12 tests 100% passed"])
    result = GroundingVerifier().verify(payload, excerpts)
    assert not result.grounded
    assert result.unverified_quotes


def test_citation_to_nonexistent_excerpt_is_caught():
    excerpts = [_excerpt("Some document text that is long enough to quote.")]
    payload = AnswerPayload(answer="See [7]", citations=[7])
    result = GroundingVerifier().verify(payload, excerpts)
    assert not result.grounded
    assert 7 in result.invalid_citations


def test_unquoted_figure_is_rejected_in_strict_numeric_mode():
    """The field failure: a figure present elsewhere in the page is not evidence for it.

    The real coverage table lists both "Permissions 8 tests" and "Vision 4 tests". Asked
    how many permission tests passed, the model answered "4" with no quote; because "4"
    genuinely appears in the evidence (on the Vision row) a presence-anywhere check
    accepted it. Tying the figure to a verified quote is what rejects it.
    """
    excerpts = [_excerpt("Permissions   8 tests   100% passed. "
                         "Vision   4 tests   100% passed.")]
    payload = AnswerPayload(answer="4", citations=[1], quotes=[])
    strict = GroundingVerifier(strict_numeric=True).verify(payload, excerpts)
    assert not strict.grounded
    assert "4" in strict.unsupported_numbers

    lenient = GroundingVerifier(strict_numeric=False).verify(payload, excerpts)
    assert lenient.grounded  # presence-anywhere lets it through, which is why it is off


def test_citation_markers_are_not_treated_as_figures():
    excerpts = [_excerpt("The scheduler orders dependencies correctly in all runs.")]
    payload = AnswerPayload(
        answer="Dependencies are ordered correctly [1], [2].", citations=[1],
        quotes=["The scheduler orders dependencies correctly"])
    result = GroundingVerifier(strict_numeric=True).verify(payload, excerpts)
    assert result.unsupported_numbers == []


def test_quote_matching_tolerates_typography():
    """Curly quotes, non-breaking spaces and soft hyphens are extraction artefacts."""
    excerpts = [_excerpt("The “final” report was – approved today.")]
    payload = AnswerPayload(answer="It was approved [1]", citations=[1],
                            quotes=['The "final" report was - approved today.'])
    result = GroundingVerifier().verify(payload, excerpts)
    assert result.grounded
    assert result.verified_quotes


def test_normalize_for_match_collapses_whitespace():
    assert normalize_for_match("A   B\n\tC") == "a b c"


def test_grounding_off_skips_checks():
    excerpts = [_excerpt("Anything at all here for the test to use.")]
    payload = AnswerPayload(answer="999", citations=[42], quotes=["not present"])
    assert GroundingVerifier(mode="off").verify(payload, excerpts).grounded


def test_build_context_marks_ocr_and_pages():
    excerpts = [_excerpt("Scanned text from an image page.", pages=(3,), from_ocr=True)]
    context = build_context(excerpts)
    assert "[1]" in context and "[OCR]" in context and "page 3" in context


# ------------------------------------------------------------------ answer parsing

def test_parse_answer_coerces_loose_types():
    payload = parse_answer('{"answer": "ok", "citations": ["2", "[3]"], '
                           '"quotes": "one quote", "insufficient_evidence": "false"}')
    assert payload.citations == [2, 3]
    assert payload.quotes == ["one quote"]
    assert payload.insufficient_evidence is False


def test_parse_answer_strips_fences():
    assert parse_answer('```json\n{"answer": "hi"}\n```').answer == "hi"


def test_truncated_json_salvages_answer_field():
    """A cut-off response must never be shown to the user as raw JSON."""
    raw = '{"answer": "8 permission tests passed", "citations": [2], "quotes": ["Permis'
    payload = parse_answer(raw)
    assert payload.answer == "8 permission tests passed"
    assert not payload.answer.startswith("{")


def test_truncated_json_without_answer_raises():
    with pytest.raises(ValueError):
        parse_answer('{"citations": [2], "quotes": ["Permis')


def test_plain_prose_response_is_kept():
    payload = parse_answer("The total is 42 according to the table.")
    assert "42" in payload.answer
    assert payload.citations == []


def test_placeholder_answers_become_a_sentence():
    for value in ("insufficient_evidence", "missing", "N/A", "true"):
        assert clean_answer_text(value, True) == \
            "The document does not contain this information."
    assert clean_answer_text("8 tests passed", False) == "8 tests passed"


# -------------------------------------------------------------- vision backend bits

def test_degenerate_repetition_detected():
    assert is_degenerate("Invoice number: " * 40)
    assert not is_degenerate(
        "The image shows a receipt with the amount due and the due date printed on it.")
    assert not is_degenerate("short text")


def test_normalize_image_downscales(tmp_path):
    from PIL import Image
    import io as _io
    path = tmp_path / "big.png"
    Image.new("RGB", (3000, 1500), "white").save(str(path))
    out = normalize_image(path.read_bytes(), max_dimension=512)
    with Image.open(_io.BytesIO(out)) as image:
        assert max(image.size) <= 512
        assert image.format == "JPEG"


def test_normalize_image_rejects_garbage():
    with pytest.raises(VisionBackendError):
        normalize_image(b"not an image at all")


# ----------------------------------------------------------------- agent behaviour

@pytest.mark.asyncio
async def test_agent_answers_with_citations(md_file):
    agent = make_agent([answer_json(
        "Revenue was 1,250,000 USD [1].", citations=[1],
        quotes=["Revenue for Q3 was 1,250,000 USD across all regions."])])
    result = await agent.execute(make_context(
        "V1", "What was the revenue?", {"documents": [str(md_file)]}))

    assert result.status == "success", result.error
    assert "1,250,000" in result.output
    assert result.metadata["grounded"] is True
    assert result.metadata["citations"]
    contract = result.metadata["output_contract"]
    assert contract["kind"] == "document_answer"
    assert contract["evidence"]


@pytest.mark.asyncio
async def test_agent_reports_missing_document():
    agent = make_agent([answer_json("never used")])
    result = await agent.execute(make_context("V2", "Summarise the report"))
    assert result.status == "failed"
    assert result.metadata["error_type"] == "INPUT_ERROR"
    assert ".pdf" in result.error


@pytest.mark.asyncio
async def test_agent_finds_path_in_task_description(md_file):
    agent = make_agent([answer_json("Found it [1].", citations=[1],
                                    quotes=["Supply chain delays affected 14 shipments."])])
    result = await agent.execute(make_context(
        "V3", f"Read {md_file} and tell me about supply chain delays"))
    assert result.status == "success", result.error
    assert result.metadata["documents"][0]["filename"] == "report.md"


@pytest.mark.asyncio
async def test_agent_returns_not_found_for_absent_topic(md_file):
    agent = make_agent([answer_json("never reached")])
    result = await agent.execute(make_context(
        "V4", "What is the capital of France?", {"documents": [str(md_file)]}))
    # Answering 'not found' is a success: the document genuinely lacks the information.
    assert result.status == "success"
    assert result.metadata["confidence"] == "none"
    assert result.metadata["insufficient_evidence"] is True
    assert "does not appear to contain" in result.output


@pytest.mark.asyncio
async def test_transcribe_intent_returns_verbatim_text(md_file):
    agent = make_agent([])  # the model must not be called at all
    result = await agent.execute(make_context(
        "V5", "Transcribe all the text from this file", {"documents": [str(md_file)]}))
    assert result.status == "success"
    assert "Revenue for Q3 was 1,250,000 USD across all regions." in result.output
    assert result.metadata["grounded"] is True
    assert agent.text_client.prompts == []


@pytest.mark.asyncio
async def test_unverifiable_answer_is_flagged_in_strict_mode(md_file):
    invented = answer_json("Revenue was 9,999,999 USD [1].", citations=[1],
                           quotes=["Revenue for Q3 was 9,999,999 USD"])
    agent = make_agent([invented, invented], grounding="strict")
    result = await agent.execute(make_context(
        "V6", "What was the revenue?", {"documents": [str(md_file)]}))

    assert result.status == "success"
    assert result.metadata["grounded"] is False
    assert result.metadata["confidence"] == "low"
    assert "[Unverified]" in result.output
    assert result.metadata["unverified_quotes"]
    # Strict mode re-asks once before giving up.
    assert len(agent.text_client.prompts) == 2


@pytest.mark.asyncio
async def test_regrounding_accepts_a_corrected_answer(md_file):
    bad = answer_json("Revenue was 9,999,999 USD [1].", citations=[1],
                      quotes=["Revenue for Q3 was 9,999,999 USD"])
    good = answer_json("Revenue was 1,250,000 USD [1].", citations=[1],
                       quotes=["Revenue for Q3 was 1,250,000 USD across all regions."])
    agent = make_agent([bad, good], grounding="strict")
    result = await agent.execute(make_context(
        "V7", "What was the revenue?", {"documents": [str(md_file)]}))
    assert result.metadata["grounded"] is True
    assert "1,250,000" in result.output


@pytest.mark.asyncio
async def test_false_not_found_is_rechecked(md_file):
    """A model that denies present information is corrected, not trusted."""
    denial = answer_json("", insufficient=True, missing="no revenue figure")
    corrected = answer_json(
        "Revenue was 1,250,000 USD [1].", citations=[1],
        quotes=["Revenue for Q3 was 1,250,000 USD across all regions."])
    agent = make_agent([denial, corrected])
    result = await agent.execute(make_context(
        "V8", "What was the revenue?", {"documents": [str(md_file)]}))

    assert "1,250,000" in result.output
    assert result.metadata["grounded"] is True
    assert any("rechecking" in line for line in result.metadata["execution_logs"])


@pytest.mark.asyncio
async def test_recheck_does_not_accept_an_unverifiable_reversal(md_file):
    denial = answer_json("", insufficient=True, missing="no revenue figure")
    invented = answer_json("Revenue was 5,000,000 USD [1].", citations=[1],
                           quotes=["Revenue for Q3 was 5,000,000 USD"])
    agent = make_agent([denial, invented, invented])
    result = await agent.execute(make_context(
        "V9", "What was the revenue?", {"documents": [str(md_file)]}))
    assert "5,000,000" not in result.output


@pytest.mark.asyncio
async def test_image_without_vision_model_fails_clearly(tmp_path):
    from PIL import Image
    path = tmp_path / "pic.png"
    Image.new("RGB", (60, 40), "white").save(str(path))

    agent = make_agent([], vision=FakeClient(model="text-only",
                                             supports_images=False))
    result = await agent.execute(make_context(
        "V10", "What does this show?", {"documents": [str(path)]}))

    assert result.status == "failed"
    assert result.metadata["error_type"] == "NO_CONTENT"
    assert result.metadata["ocr"]["available"] is False
    assert "vision" in result.error.lower() or "no selectable text" in result.error.lower()


@pytest.mark.asyncio
async def test_model_outage_is_reported_as_system_error(md_file):
    agent = VisionAgent(
        text_client=FakeClient(raises=VisionBackendError("Ollama unreachable")),
        vision_client=FakeClient(model="fake-vision"),
        embedding_provider=FakeEmbedder(),
    )
    result = await agent.execute(make_context(
        "V11", "What was the revenue?", {"documents": [str(md_file)]}))
    assert result.status == "failed"
    assert result.metadata["error_type"] == "SYSTEM_ERROR"


@pytest.mark.asyncio
async def test_unreadable_document_fails_with_reason(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nbroken\n")
    agent = make_agent([])
    result = await agent.execute(make_context(
        "V12", "Summarise it", {"documents": [str(path)]}))
    assert result.status == "failed"
    assert result.metadata["error_type"] == "CORRUPT"
    assert result.metadata["extraction_failures"]


@pytest.mark.asyncio
async def test_multiple_documents_are_read_together(md_file, tmp_path):
    second = tmp_path / "extra.txt"
    second.write_text("The audit reference is AUD-7781.", encoding="utf-8")
    agent = make_agent([answer_json("Both read [1].", citations=[1],
                                    quotes=["The audit reference is AUD-7781."])])
    result = await agent.execute(make_context(
        "V13", "What is the audit reference?",
        {"documents": [str(md_file), str(second)]}))
    assert result.status == "success", result.error
    assert len(result.metadata["documents"]) == 2


@pytest.mark.asyncio
async def test_question_key_overrides_task_description(md_file):
    agent = make_agent([answer_json("Found [1].", citations=[1],
                                    quotes=["Supply chain delays affected 14 shipments."])])
    result = await agent.execute(make_context(
        "V14", "do whatever", {"documents": [str(md_file)],
                               "question": "How many shipments were affected?"}))
    assert result.status == "success", result.error
    assert result.metadata["output_contract"]["question"] == \
        "How many shipments were affected?"


@pytest.mark.asyncio
async def test_agent_reads_documents_from_upstream_contract(md_file):
    """A document produced upstream must reach this agent through the contract."""
    agent = make_agent([answer_json("From upstream [1].", citations=[1],
                                    quotes=["Supply chain delays affected 14 shipments."])])
    result = await agent.execute(make_context("V15", "What delayed shipments?", {
        "upstream": {"T1": {"task_id": "T1", "status": "success",
                            "agent_id": "research_agent", "output": "see attached",
                            "artifacts": [], "workspace": None,
                            "output_contract": {"document_paths": [str(md_file)]}}},
    }))
    assert result.status == "success", result.error
    assert result.metadata["documents"][0]["filename"] == "report.md"


@pytest.mark.asyncio
async def test_summary_intent_samples_the_whole_document(pdf_file):
    agent = make_agent([answer_json("Overview [1][2].", citations=[1, 2])])
    result = await agent.execute(make_context(
        "V16", "Summarise this document", {"documents": [str(pdf_file)]}))
    assert result.status == "success", result.error
    assert result.metadata["output_contract"]["intent"] == "summarize"
    assert any("Overview mode" in line for line in result.metadata["execution_logs"])


def test_agent_declares_capabilities_for_routing():
    agent = VisionAgent(text_client=FakeClient(), vision_client=FakeClient())
    assert agent.agent_id == "vision_agent"
    for capability in ("document_understanding", "pdf_reading", "ocr", "document_qa"):
        assert capability in agent.capabilities


class TestFindingTheDocumentNobodyNamed:
    """"Read the invoice" names no path, and failing on that is a failure to look.

    Choosing between several, though, is not looking -- it is guessing, and
    reading the wrong document is a wrong answer that looks exactly like a right
    one.
    """

    @pytest.mark.asyncio
    async def test_one_candidate_is_found_and_read(self, tmp_path):
        from multi_agent_brain.tools.file_search import FileSearchTool

        folder = tmp_path / "only"
        folder.mkdir()
        (folder / "notes.txt").write_text("The invoice total is 240 GBP.",
                                          encoding="utf-8")

        agent = make_agent(text_responses=[json.dumps(
            {"answer": "The invoice total is 240 GBP.", "quotes": [],
             "confidence": "medium"})])
        result = await agent.execute(make_context(
            "V1", f"Read the document in {folder}", tools=[FileSearchTool()]))
        assert result.status == "success"

    @pytest.mark.asyncio
    async def test_several_candidates_are_listed_rather_than_guessed_between(
            self, tmp_path):
        from multi_agent_brain.tools.file_search import FileSearchTool

        folder = tmp_path / "many"
        folder.mkdir()
        (folder / "a.txt").write_text("First document.", encoding="utf-8")
        (folder / "b.txt").write_text("Second document.", encoding="utf-8")

        agent = make_agent()
        result = await agent.execute(make_context(
            "V1", f"Read the document in {folder}", tools=[FileSearchTool()]))
        assert result.status == "failed"
        assert "a.txt" in result.error and "b.txt" in result.error

    @pytest.mark.asyncio
    async def test_without_the_tool_the_old_message_stands(self, tmp_path):
        agent = make_agent()
        result = await agent.execute(make_context("V1", "Read the invoice"))
        assert result.status == "failed"
        assert "No readable document was provided" in result.error
