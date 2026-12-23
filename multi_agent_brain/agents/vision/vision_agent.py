"""Vision / Document Agent.

Reads a document or image and answers questions about it, grounded in what the file
actually says. The pipeline is deliberately ordered so the language model is given the
smallest, best-evidenced job possible:

    extract (deterministic) -> OCR only where unavoidable -> chunk -> retrieve
        -> answer from excerpts -> verify the answer against those excerpts

Two models are used for different work. A text model reads extracted text; a vision model
is touched only for pixels (image files, scanned pages). A text layer is always preferred
over OCR, because a local vision model transcribing a page is the least reliable link in
the chain.
"""
from __future__ import annotations

import asyncio

import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...config import settings
from ...models.execution_plan import TaskResult
from ..base import (BaseAgent, directory_in as _directory_in,
                    named_among as _named_among,
                    uploaded_files as _uploaded_files)
from ...scheduler.execution_context import ExecutionContext
from .chunker import Chunk, ChunkConfig, chunk_document
from .document import Block, BlockKind, Document, ExtractionError
from .extractors import (
    ExtractionLimits, SUPPORTED_EXTENSIONS, extract_document, render_pdf_page_png,
)
from .grounding import (
    AnswerPayload, GroundingVerifier, build_context, citation_labels,
    clean_answer_text, parse_answer,
)
from .prompts import (
    ANSWER_PROMPT, ANSWER_SYSTEM_PROMPT, RECHECK_PROMPT, REGROUND_PROMPT, SUMMARY_PROMPT,
)
from .retriever import HybridRetriever, RetrievalConfig, RetrievalReport, RetrievedChunk
from ..unpack import expand_archives
from .vision_backend import OllamaClient, VisionBackendError, VisionReader

logger = logging.getLogger(__name__)

OUTPUT_CONTRACT_VERSION = "1.0"

_SUMMARY_RE = re.compile(
    r"\b(summar\w*|overview|gist|tl;?dr|what is this (?:document|file|pdf) about|"
    r"main points|key points|abstract)\b", re.IGNORECASE)
_TRANSCRIBE_RE = re.compile(
    r"\b(transcribe|extract all (?:the )?text|full text|ocr|read out the text|"
    r"raw text|verbatim text)\b", re.IGNORECASE)

_PATH_RE = re.compile(
    r"""(?P<quoted>"[^"]+"|'[^']+')|(?P<bare>(?:[A-Za-z]:)?[\w./\\~-]*[\w)-]\.(?:"""
    + "|".join(sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS))
    + r"))", re.IGNORECASE)


#: A page operation and the words that ask for it. Order matters: "split into
#: single pages and rotate them" is read as a split, because the first verb is
#: the one the sentence is about.
_PAGE_VERBS = (
    ("merge", ("merge", "combine", "join", "concatenate", "stitch together",
               "into one pdf", "into a single pdf")),
    ("split", ("split", "separate into pages", "one file per page",
               "burst", "break up")),
    ("rotate", ("rotate", "turn the pages", "sideways", "upside down",
                "wrong way up")),
    ("extract", ("extract page", "extract pages", "pull out page",
                 "pull out pages", "just page", "only page", "only pages",
                 "take page", "take pages", "pages ")),
)

#: A page range somewhere in the sentence: "pages 3-7", "page 2", "pages 1,4".
_PAGE_SPEC_RE = re.compile(r"pages?\s+((?:\d+\s*(?:-\s*\d+)?)(?:\s*,\s*\d+\s*(?:-\s*\d+)?)*)",
                           re.IGNORECASE)

#: Which way to turn, when the request says.
_TURN_RE = re.compile(r"\b(90|180|270)\b")


def _page_operation(*texts: str) -> Optional[Dict[str, Any]]:
    """The page operation the request is asking for, if it is asking for one.

    Returns ``None`` for everything else, which is nearly everything: reading
    a document is this agent's actual job and must not be hijacked by the word
    "pages" appearing in a question about page numbers.
    """
    blob = " ".join(t for t in texts if t).lower()
    if not blob:
        return None
    found: Optional[str] = None
    position = len(blob) + 1
    for action, words in _PAGE_VERBS:
        for word in words:
            at = blob.find(word)
            if at != -1 and at < position:
                found, position = action, at
    if found is None:
        return None

    # "What do pages 3-5 say?" is a question, not an instruction to cut the
    # document up. A question word anywhere in front of the verb settles it.
    head = blob[:position]
    if any(head.rstrip().endswith(q) or f"{q} " in head
           for q in ("what", "which", "who", "when", "why", "how", "summarise",
                     "summarize", "describe", "explain", "tell me", "does",
                     "is there", "are there")):
        return None

    operation: Dict[str, Any] = {"action": found}
    turn = _TURN_RE.search(blob)
    if found == "rotate":
        operation["rotate"] = int(turn.group(1)) if turn else 90
        # "rotate the pages 180" names an angle, not page 180. The angle is
        # taken out before looking for a page selection, or every rotation
        # would try to rotate a page that is not there.
        blob = _TURN_RE.sub(" ", blob, count=1) if turn else blob

    match = _PAGE_SPEC_RE.search(blob)
    if match:
        operation["pages"] = match.group(1).replace(" ", "")
    elif found == "extract":
        # "Extract the pages" with no pages named is not an instruction this
        # can carry out; reading the document is the better reading of it.
        return None
    return operation


class VisionAgent(BaseAgent):
    agent_id = "vision_agent"
    agent_name = "Vision / Document Agent"
    capabilities = [
        "document_understanding", "document_qa", "pdf_reading", "word_reading",
        "spreadsheet_reading", "text_extraction", "ocr", "image_understanding",
        "vision", "information_retrieval", "document_summarization", "reading",
        # Not plain "summarization": that is the writing agent's, which
        # summarises a whole run. This one summarises one document it read.
    ]
    # file_reader is accepted when a plan grants it (documents inside a sandbox
    # workspace); user documents elsewhere on disk are read directly by this agent.
    supported_tools = ["file_reader"]
    #: Finding the document when the task names it loosely rather than by path.
    optional_tools = ["file_search", "pdf_toolkit", "archive_extract"]
    max_concurrency = 1

    def __init__(self,
                 text_client: Optional[OllamaClient] = None,
                 vision_client: Optional[OllamaClient] = None,
                 embedding_provider=None,
                 chunk_config: Optional[ChunkConfig] = None,
                 retrieval_config: Optional[RetrievalConfig] = None,
                 extraction_limits: Optional[ExtractionLimits] = None,
                 grounding: Optional[str] = None,
                 max_ocr_pages: Optional[int] = None,
                 enable_ocr: bool = True):
        self.text_client = text_client or OllamaClient(
            model=settings.VISION_TEXT_MODEL,
            timeout=settings.VISION_LLM_TIMEOUT,
            temperature=settings.VISION_LLM_TEMPERATURE,
        )
        self.vision_client = vision_client or OllamaClient(
            model=settings.VISION_IMAGE_MODEL,
            timeout=settings.VISION_LLM_TIMEOUT,
            temperature=settings.VISION_LLM_TEMPERATURE,
        )
        self.vision_reader = VisionReader(
            self.vision_client, max_dimension=settings.VISION_IMAGE_MAX_DIMENSION)
        self.embedding_provider = embedding_provider
        self.chunk_config = chunk_config or ChunkConfig(
            target_tokens=settings.VISION_CHUNK_TOKENS,
            overlap_tokens=settings.VISION_CHUNK_OVERLAP,
        )
        self.retrieval_config = retrieval_config or RetrievalConfig(
            top_k=settings.VISION_TOP_K)
        self.extraction_limits = extraction_limits or ExtractionLimits(
            max_file_mb=settings.VISION_MAX_FILE_MB,
            max_pages=settings.VISION_MAX_PAGES,
        )
        mode = (grounding or settings.VISION_GROUNDING or "strict").lower()
        self.grounding_mode = mode if mode in ("strict", "warn", "off") else "strict"
        self.verifier = GroundingVerifier(mode=self.grounding_mode, strict_numeric=True)
        # A summary restates many values across a document without quoting each one, so
        # figures there are checked against the evidence as a whole instead.
        self.summary_verifier = GroundingVerifier(mode=self.grounding_mode,
                                                  strict_numeric=False)
        self.max_ocr_pages = (settings.VISION_MAX_OCR_PAGES if max_ocr_pages is None
                              else max_ocr_pages)
        self.enable_ocr = enable_ocr

    # ------------------------------------------------------------------ helpers
    @property
    def model_name(self) -> str:
        return getattr(self.text_client, "model", "unknown")

    def _log(self, logs: List[str], task_id: str, message: str) -> None:
        logs.append(message)
        logger.info("[VISION_AGENT:%s] %s", task_id, message)

    def _fail(self, context: ExecutionContext, start: float, logs: List[str],
              message: str, error_type: str,
              extra: Optional[Dict[str, Any]] = None) -> TaskResult:
        logger.error("[VISION_AGENT:%s] FAILED (%s): %s",
                     context.task_id, error_type, message)
        metadata: Dict[str, Any] = {
            "agent_id": self.agent_id,
            "model": self.model_name,
            "error_type": error_type,
            "execution_logs": logs,
            "output_contract": None,
        }
        metadata.update(extra or {})
        return TaskResult(
            task_id=context.task_id,
            status="failed",
            output=None,
            artifacts=[],
            metadata=metadata,
            execution_time=time.time() - start,
            agent_id=self.agent_id,
            error=message,
        )

    # ------------------------------------------------------- input resolution
    def _uploaded_documents(self, context: ExecutionContext,
                            logs: List[str]) -> List[str]:
        """Readable documents uploaded for this run, narrowed by name when named.

        Unlike a dataset, several documents are not merged into one answer, so the
        list is returned whole and the caller refuses when it holds more than one:
        reading the wrong document is the same silent wrong answer as analysing
        the wrong spreadsheet.
        """
        found = _uploaded_files(context, SUPPORTED_EXTENSIONS)
        if not found:
            return []
        named = _named_among(found, context.task_description or "",
                             getattr(context, "user_goal", "") or "")
        if len(named) == 1:
            self._log(logs, context.task_id,
                      f"Using the uploaded document named in the task: {named[0]}")
            return named
        chosen = named or found
        self._log(logs, context.task_id,
                  f"{len(chosen)} uploaded document(s) available: "
                  f"{[Path(p).name for p in chosen]}")
        return chosen

    async def _do_page_work(self, context: ExecutionContext, start: float,
                            logs: List[str], paths: List[str],
                            operation: Dict[str, Any]) -> Optional[TaskResult]:
        """Carry out a merge, split, page extraction or rotation.

        Returns ``None`` when it cannot -- no tool, or the tool declined --
        and the caller falls through to reading the document, which is the
        right thing to do: the person gets an answer about their file instead
        of an error about a tool they never named.
        """
        action = operation["action"]
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "pdf_toolkit"), None)
        if tool is None:
            self._log(logs, context.task_id,
                      f"The task asks to {action} pages, but pdf_toolkit is not "
                      f"available; reading the document instead")
            return None

        arguments: Dict[str, Any] = {"action": action}
        if action == "merge":
            if len(paths) < 2:
                self._log(logs, context.task_id,
                          "A merge was asked for but only one file was given; "
                          "reading it instead")
                return None
            arguments["sources"] = list(paths)
        else:
            arguments["source"] = paths[0]
            if operation.get("pages"):
                arguments["pages"] = operation["pages"]
            if operation.get("rotate"):
                arguments["rotate"] = operation["rotate"]

        try:
            result = await tool(arguments)
        except Exception as exc:  # noqa: BLE001
            self._log(logs, context.task_id,
                      f"pdf_toolkit raised: {type(exc).__name__}: {exc}")
            return None
        if not isinstance(result, dict) or result.get("error"):
            # A refusal here is worth showing rather than swallowing: "page 9
            # does not exist; the document has 4 pages" is the answer.
            return self._fail(context, start, logs,
                              str((result or {}).get("error", "the page work "
                                                     "did not run")),
                              "INPUT_ERROR", extra={"operation": operation})

        written = ([f["path"] for f in result.get("files", [])]
                   if result.get("files") else [result["path"]])
        if action == "split":
            summary = (f"Split {Path(paths[0]).name} into {len(written)} "
                       f"single-page files.")
        elif action == "merge":
            summary = (f"Merged {len(paths)} documents into one of "
                       f"{result.get('pages', '?')} pages.")
        elif action == "rotate":
            summary = (f"Rotated {Path(paths[0]).name} by "
                       f"{operation.get('rotate', 90)} degrees.")
        else:
            summary = (f"Took page(s) {operation.get('pages')} out of "
                       f"{Path(paths[0]).name}.")
        summary += "\n\n" + "\n".join(f"- {p}" for p in written)

        self._log(logs, context.task_id,
                  f"{action}: wrote {len(written)} file(s)")
        contract = {
            "version": OUTPUT_CONTRACT_VERSION,
            "kind": "document_answer",
            "producer": self.agent_id,
            "answer": summary,
            "operation": operation,
            "sources": list(paths),
            # The dashboard leads with whatever is listed here, which is the
            # point: the person asked for files, so files are the result.
            "exported_paths": written,
            "citations": [],
            "grounded": True,
            "confidence": "high",
            "warnings": [],
            "models": {"text": "none"},
        }
        return TaskResult(
            task_id=context.task_id,
            status="success",
            output=summary,
            artifacts=written,
            metadata={
                "agent_id": self.agent_id,
                "model": "none",
                "execution_logs": logs,
                "operation": operation,
                "grounded": True,
                "confidence": "high",
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start,
            agent_id=self.agent_id,
        )

    async def _search_for_documents(self, context: ExecutionContext,
                                    logs: List[str]) -> List[str]:
        """Readable documents that could be the one nobody named."""
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "file_search"), None)
        if tool is None:
            return []

        arguments: Dict[str, Any] = {
            "extensions": sorted(SUPPORTED_EXTENSIONS), "limit": 25}
        root = (_directory_in(context.task_description or "")
                or _directory_in(getattr(context, "user_goal", "") or ""))
        if root:
            arguments["root"] = root

        try:
            result = await tool(arguments)
        except Exception as exc:  # noqa: BLE001 - searching must not fail the task
            self._log(logs, context.task_id,
                      f"file_search raised: {type(exc).__name__}: {exc}")
            return []
        if not isinstance(result, dict) or result.get("error"):
            return []

        found = [str(entry.get("path")) for entry in (result.get("results") or [])
                 if isinstance(entry, dict) and entry.get("path")]
        if found:
            self._log(logs, context.task_id,
                      f"file_search found {len(found)} candidate document(s)")
        # The task usually names the file even when it does not say where it lives.
        named = _named_among(found, context.task_description or "",
                             getattr(context, "user_goal", "") or "")
        if named and len(named) < len(found):
            self._log(logs, context.task_id,
                      f"{len(named)} of them are named in the task or the goal: "
                      f"{named}")
            return named
        return found

    def _candidate_paths(self, context: ExecutionContext
                         ) -> Tuple[List[str], Optional[str]]:
        """Collect document paths and an explicit question from the resolved inputs.

        Paths arrive in several shapes depending on who produced them, so each is handled
        rather than assumed: canonical keys, a scheduler 'upstream' record from another
        agent, or a path the user wrote into the task description.
        """
        raw = context.resolved_inputs or {}
        paths: List[str] = []
        question: Optional[str] = None

        def add(value: Any) -> None:
            if isinstance(value, str):
                if value.strip():
                    paths.append(value.strip())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    add(item)
            elif isinstance(value, dict):
                for key in ("path", "file_path", "filename", "source_file"):
                    if isinstance(value.get(key), str):
                        add(value[key])

        for key in ("documents", "document", "source_files", "file_path", "files", "paths"):
            if key in raw:
                add(raw[key])

        for key in ("question", "query"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                question = value.strip()
                break

        upstream = raw.get("upstream")
        if isinstance(upstream, dict):
            for record in upstream.values():
                if not isinstance(record, dict):
                    continue
                contract = record.get("output_contract")
                if isinstance(contract, dict):
                    add(contract.get("documents"))
                    add(contract.get("document_paths"))
                    add(contract.get("artifacts"))
                add(record.get("artifacts"))

        for match in _PATH_RE.finditer(context.task_description or ""):
            token = (match.group("quoted") or match.group("bare") or "").strip("\"'").strip()
            if token:
                paths.append(token)

        resolved: List[str] = []
        for candidate in paths:
            expanded = Path(candidate).expanduser()
            if not expanded.is_absolute():
                # Relative paths resolve against the process working directory, which is
                # the project root when launched through scheduler_main.
                expanded = Path.cwd() / expanded
            key = str(expanded)
            if expanded.is_file() and key not in resolved:
                resolved.append(key)
        return resolved, question

    @staticmethod
    def _intent(question: str) -> str:
        if _TRANSCRIBE_RE.search(question):
            return "transcribe"
        if _SUMMARY_RE.search(question):
            return "summarize"
        return "question"

    # --------------------------------------------------------------------- OCR
    async def _ocr_documents(self, documents: List[Document], logs: List[str],
                             task_id: str) -> Dict[str, Any]:
        """Fill in pages that have no text layer, using the local vision model."""
        pending: List[Tuple[Document, Any]] = [
            (doc, page) for doc in documents for page in doc.pages if page.needs_ocr
        ]
        report: Dict[str, Any] = {
            "attempted": 0, "succeeded": 0, "failed": 0, "skipped": 0,
            "available": False, "detail": "", "model": self.vision_client.model,
        }
        if not pending:
            return report

        if not self.enable_ocr:
            report["skipped"] = len(pending)
            report["detail"] = "OCR is disabled for this run."
            self._log(logs, task_id, f"{len(pending)} page(s) need OCR but OCR is disabled")
            return report

        capability = await self.vision_client.probe(expect_images=True)
        report["available"] = capability.available and capability.supports_images
        if not report["available"]:
            report["skipped"] = len(pending)
            report["detail"] = capability.detail or (
                f"Vision model '{self.vision_client.model}' is unavailable.")
            self._log(logs, task_id, f"OCR unavailable: {report['detail']}")
            return report

        if len(pending) > self.max_ocr_pages:
            report["skipped"] = len(pending) - self.max_ocr_pages
            note = (f"Only the first {self.max_ocr_pages} of {len(pending)} image pages "
                    f"were transcribed (VISION_MAX_OCR_PAGES).")
            for doc in {id(d): d for d, _ in pending}.values():
                doc.warnings.append(note)
            pending = pending[: self.max_ocr_pages]

        for doc, page in pending:
            report["attempted"] += 1
            try:
                if doc.doc_type == "image":
                    image_bytes = Path(doc.path).read_bytes()
                elif doc.doc_type == "pdf":
                    image_bytes = render_pdf_page_png(
                        doc.path, page.number, dpi=settings.VISION_PDF_RENDER_DPI)
                else:
                    report["skipped"] += 1
                    continue

                text = await self.vision_reader.transcribe(image_bytes)
                if text.strip():
                    page.blocks = [Block(kind=BlockKind.OCR, text=text.strip())]
                    page.has_text_layer = False
                    page.needs_ocr = False
                    report["succeeded"] += 1
                    self._log(logs, task_id,
                              f"OCR read {len(text)} chars from {doc.filename} "
                              f"{page.label or page.number}")
                else:
                    report["failed"] += 1
                    doc.warnings.append(
                        f"No text could be read from {page.label or f'page {page.number}'}.")
            except (VisionBackendError, ExtractionError) as exc:
                report["failed"] += 1
                doc.warnings.append(f"OCR failed on page {page.number}: {exc}")
                self._log(logs, task_id,
                          f"OCR failed on {doc.filename} p{page.number}: {exc}")
        return report

    async def _describe_images(self, documents: List[Document], question: str,
                               logs: List[str], task_id: str) -> List[str]:
        """Describe image files, for questions that are not purely about their text."""
        descriptions: List[str] = []
        for doc in documents:
            if doc.doc_type != "image":
                continue
            try:
                raw = Path(doc.path).read_bytes()
                description = await self.vision_reader.describe(raw, instruction=question)
            except VisionBackendError as exc:
                doc.warnings.append(f"Could not describe the image: {exc}")
                self._log(logs, task_id,
                          f"Image description failed for {doc.filename}: {exc}")
                continue
            if description.strip():
                descriptions.append(description.strip())
                doc.pages[0].blocks.append(Block(
                    kind=BlockKind.OCR,
                    text=f"[Visual description]\n{description.strip()}"))
                self._log(logs, task_id, f"Described image {doc.filename}")
        return descriptions

    # ----------------------------------------------------------------- answering
    def _select_overview_chunks(self, chunks: List[Chunk],
                                budget_tokens: int) -> List[Chunk]:
        """Spread chunks across the document for summary-style requests.

        Retrieval is the wrong tool for "summarise this": a query matching everything
        ranks arbitrarily. An even sample preserves the document's shape instead.
        """
        if not chunks:
            return []
        if sum(c.token_estimate for c in chunks) <= budget_tokens:
            return list(chunks)
        per_chunk = max(1, self.chunk_config.target_tokens)
        wanted = max(1, budget_tokens // per_chunk)
        step = max(1, round(len(chunks) / wanted))
        sampled: List[Chunk] = []
        used = 0
        for index in range(0, len(chunks), step):
            chunk = chunks[index]
            if used + chunk.token_estimate > budget_tokens:
                break
            sampled.append(chunk)
            used += chunk.token_estimate
        return sampled or chunks[:1]

    async def _ask(self, prompt: str) -> AnswerPayload:
        raw = await self.text_client.generate(
            prompt, system=ANSWER_SYSTEM_PROMPT, json_format=True,
            num_ctx=settings.VISION_CONTEXT_WINDOW,
            max_tokens=settings.VISION_ANSWER_MAX_TOKENS,
        )
        return parse_answer(raw)

    async def _answer(self, question: str, excerpts: Sequence[RetrievedChunk],
                      documents: List[Document], intent: str,
                      report: Optional[RetrievalReport], logs: List[str],
                      task_id: str) -> Tuple[AnswerPayload, Any, int]:
        context_text = build_context(excerpts)
        template = SUMMARY_PROMPT if intent == "summarize" else ANSWER_PROMPT
        verifier = self.summary_verifier if intent == "summarize" else self.verifier
        prompt = template.format(
            filename=", ".join(d.filename for d in documents),
            doc_type=documents[0].doc_type,
            page_count=sum(d.page_count for d in documents),
            question=question,
            context=context_text,
        )

        payload = await self._ask(prompt)
        grounding = verifier.verify(payload, excerpts)
        attempts = 1

        # False negative recovery: the model declared the answer absent while retrieval
        # found the question's own terms verbatim in an excerpt. Wrongly reporting
        # "not in the document" misleads the reader just as badly as inventing an answer.
        if (payload.insufficient_evidence and report is not None
                and self.grounding_mode != "off"):
            literal = [t for t in report.covered_terms if t in report.query_terms]
            if literal and report.term_coverage >= 0.6:
                self._log(logs, task_id,
                          f"Model reported 'not found' although these terms appear in the "
                          f"text: {literal}; rechecking")
                try:
                    retried = await self._ask(RECHECK_PROMPT.format(
                        terms=", ".join(sorted(literal)[:12]),
                        question=question, context=context_text))
                    attempts += 1
                    if not retried.insufficient_evidence:
                        recheck_grounding = verifier.verify(retried, excerpts)
                        # Only accept the reversal if it is itself verifiable.
                        if recheck_grounding.grounded:
                            payload, grounding = retried, recheck_grounding
                            self._log(logs, task_id,
                                      "Recheck produced a grounded answer")
                        else:
                            self._log(logs, task_id,
                                      "Recheck answer failed verification; keeping "
                                      "'not found'")
                except (VisionBackendError, ValueError) as exc:
                    self._log(logs, task_id, f"Recheck attempt failed: {exc}")

        if not grounding.grounded and self.grounding_mode == "strict":
            self._log(logs, task_id,
                      f"Answer failed grounding check ({grounding.problem_summary()}); "
                      "requesting a corrected answer")
            reground = REGROUND_PROMPT.format(
                problem=grounding.problem_summary(),
                question=question,
                context=context_text,
            )
            try:
                payload2 = await self._ask(reground)
                grounding2 = verifier.verify(payload2, excerpts)
                attempts += 1
                if _grounding_rank(grounding2) <= _grounding_rank(grounding):
                    payload, grounding = payload2, grounding2
            except (VisionBackendError, ValueError) as exc:
                self._log(logs, task_id, f"Regrounding attempt failed: {exc}")

        return payload, grounding, attempts

    # -------------------------------------------------------------------- main
    async def execute(self, context: ExecutionContext) -> TaskResult:
        start = time.time()
        logs: List[str] = []

        paths, explicit_question = self._candidate_paths(context)
        if not paths:
            # A document the person uploaded for this run comes before any search:
            # it is the one candidate they actually chose, and from a browser it
            # is the only one they can choose. Several uploads with nothing to
            # pick between them are refused here rather than falling through to a
            # disk search, which would ignore the files they just handed over.
            uploads = self._uploaded_documents(context, logs)
            if len(uploads) == 1:
                paths = uploads
            elif len(uploads) > 1:
                listing = "\n".join(f"  - {Path(p).name}" for p in uploads[:10])
                return self._fail(
                    context, start, logs,
                    f"{len(uploads)} documents were uploaded for this run and the "
                    f"task does not say which to read. Name one in the "
                    f"instruction:\n{listing}",
                    "INPUT_ERROR", extra={"candidates": uploads})
        if not paths:
            # "Read the invoice" names no path. Searching for it is what a person
            # would do; choosing between several without being asked is not, so
            # the agent lists them and stops rather than reading the wrong one.
            found = await self._search_for_documents(context, logs)
            if len(found) == 1:
                paths = found
                self._log(logs, context.task_id,
                          f"No document was named; found exactly one candidate "
                          f"and used it: {found[0]}")
            elif len(found) > 1:
                listing = "\n".join(f"  - {path}" for path in found[:10])
                return self._fail(
                    context, start, logs,
                    f"No document was named, and {len(found)} could be the one "
                    f"meant. Name one in resolved_inputs['documents']:\n{listing}",
                    "INPUT_ERROR", extra={"candidates": found})

        if not paths:
            return self._fail(
                context, start, logs,
                "No readable document was provided. Pass a file path in "
                "resolved_inputs['documents'] (or 'file_path'), or name an existing file "
                "in the task description. Supported types: "
                f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}",
                "INPUT_ERROR")

        paths, unpacked = await expand_archives(paths, context,
                                                sorted(SUPPORTED_EXTENSIONS))
        for note in unpacked:
            self._log(logs, context.task_id, note)

        self._log(logs, context.task_id, f"Documents to read: {paths}")

        # "Split this into single pages", "merge these two", "rotate the scan":
        # page work, not reading. It is deterministic, it needs no model, and
        # before pdf_toolkit existed the system had nowhere to send it -- the
        # planner routed it here and this agent dutifully described the
        # document instead of doing the thing.
        operation = _page_operation(context.task_description or "",
                                    getattr(context, "user_goal", "") or "")
        if operation and all(str(p).lower().endswith(".pdf") for p in paths):
            done = await self._do_page_work(context, start, logs, paths,
                                            operation)
            if done is not None:
                return done

        documents: List[Document] = []
        failures: List[Dict[str, str]] = []
        for path in paths:
            try:
                # Reading a PDF is a long stretch of C that never yields.
                # Left on the event loop it stops the dashboard's websocket
                # answering pings, and the browser decides the run has died.
                documents.append(await asyncio.to_thread(
                    extract_document, path, self.extraction_limits))
            except ExtractionError as exc:
                failures.append({"path": path, "reason": exc.reason, "error": str(exc)})
                self._log(logs, context.task_id, f"Extraction failed for {path}: {exc}")

        if not documents:
            detail = "; ".join(f"{f['path']}: {f['error']}" for f in failures)
            return self._fail(context, start, logs,
                              f"No document could be read. {detail}",
                              failures[0]["reason"] if failures else "UNREADABLE",
                              extra={"extraction_failures": failures})

        for doc in documents:
            self._log(logs, context.task_id,
                      f"Extracted {doc.filename}: {doc.page_count} page(s), "
                      f"{doc.char_count} chars, "
                      f"{len(doc.pages_needing_ocr)} page(s) needing OCR")

        question = (explicit_question or context.task_description or "").strip()
        intent = self._intent(question)
        self._log(logs, context.task_id, f"Intent: {intent}")

        ocr_report = await self._ocr_documents(documents, logs, context.task_id)

        image_descriptions: List[str] = []
        if intent != "transcribe" and any(d.doc_type == "image" for d in documents):
            image_descriptions = await self._describe_images(
                documents, question, logs, context.task_id)

        if sum(d.char_count for d in documents) == 0:
            hint = ocr_report.get("detail") or (
                "The file contains no selectable text and no text could be read from its "
                "images.")
            return self._fail(
                context, start, logs,
                "No readable content could be extracted from "
                f"{', '.join(d.filename for d in documents)}. {hint}",
                "NO_CONTENT",
                extra={"ocr": ocr_report,
                       "documents": [d.summary() for d in documents]})

        # Transcription is served from the extraction itself. Routing a faithful copy of
        # the text through a language model could only corrupt it.
        if intent == "transcribe":
            return self._transcription_result(context, start, logs, documents, ocr_report)

        chunks: List[Chunk] = []
        for doc in documents:
            chunks.extend(chunk_document(doc, self.chunk_config))
        self._log(logs, context.task_id, f"Chunked into {len(chunks)} chunk(s)")

        if not chunks:
            return self._fail(context, start, logs,
                              "The document produced no text chunks to search.",
                              "NO_CONTENT",
                              extra={"documents": [d.summary() for d in documents]})

        retriever = HybridRetriever(self.embedding_provider, self.retrieval_config)
        # Embedding a few hundred chunks is the longest synchronous block
        # in the system. Off the loop it goes.
        await asyncio.to_thread(retriever.index, chunks)

        if intent == "summarize":
            budget = max(self.chunk_config.target_tokens * 4,
                         settings.VISION_CONTEXT_WINDOW // 3)
            selected = self._select_overview_chunks(chunks, budget)
            excerpts: List[RetrievedChunk] = [
                RetrievedChunk(chunk=c, score=0.0) for c in selected]
            report = RetrievalReport([], retriever.dense_available, None, (), (),
                                     list(retriever.notes))
            self._log(logs, context.task_id,
                      f"Overview mode: sampled {len(excerpts)} of {len(chunks)} chunk(s)")
        else:
            report = await asyncio.to_thread(retriever.search, question)
            excerpts = list(report.results)
            dense = report.max_dense_score
            self._log(logs, context.task_id,
                      f"Retrieved {len(excerpts)} chunk(s); "
                      f"max_dense={round(dense, 3) if dense is not None else None}; "
                      f"term_coverage={report.term_coverage:.2f}")
            if not report.has_evidence(self.retrieval_config):
                # Saying 'not found' is the honest outcome, and far better than letting
                # the model answer from evidence this weak.
                return self._insufficient_result(context, start, logs, documents, question,
                                                 report, ocr_report, chunks)

        try:
            payload, grounding, attempts = await self._answer(
                question, excerpts, documents, intent,
                report if intent != "summarize" else None, logs, context.task_id)
        except VisionBackendError as exc:
            return self._fail(context, start, logs, str(exc), "SYSTEM_ERROR",
                              extra={"documents": [d.summary() for d in documents]})
        except ValueError as exc:
            return self._fail(context, start, logs,
                              f"The model returned an unusable answer: {exc}",
                              "INVALID_OUTPUT",
                              extra={"documents": [d.summary() for d in documents]})

        warnings: List[str] = [f"{d.filename}: {w}" for d in documents for w in d.warnings]
        warnings.extend(report.notes)
        if image_descriptions:
            warnings.append(
                "Image content was described by a vision model, not read from a text layer.")

        answer_text = clean_answer_text(payload.answer, payload.insufficient_evidence)
        if payload.insufficient_evidence:
            answer_text = answer_text or "The document does not contain this information."
            if payload.missing.strip():
                answer_text = (f"{answer_text}\n\nNot found in the document: "
                               f"{payload.missing.strip()}")

        if not grounding.grounded:
            note = f"grounding check failed: {grounding.problem_summary()}"
            warnings.append(note)
            self._log(logs, context.task_id, note)
            if self.grounding_mode == "strict":
                answer_text = (
                    f"{answer_text}\n\n[Unverified] Parts of this answer could not be "
                    f"matched to the document text: {grounding.problem_summary()}. "
                    "Treat the flagged values as unconfirmed.")

        citations = citation_labels(payload, excerpts)
        self._log(logs, context.task_id,
                  f"Answered in {time.time() - start:.1f}s "
                  f"(grounded={grounding.grounded}, attempts={attempts})")

        return self._success(context, start, logs, documents, question, intent,
                             answer_text, payload, grounding, citations, excerpts,
                             report, ocr_report, chunks, warnings, image_descriptions)

    # ------------------------------------------------------------------ results
    def _contract(self, documents: List[Document], question: str, intent: str,
                  answer: str, citations: List[Dict[str, Any]], chunks: List[Chunk],
                  excerpts: Sequence[RetrievedChunk], grounded: bool, confidence: str,
                  warnings: List[str], ocr_report: Dict[str, Any],
                  insufficient: bool, missing: str) -> Dict[str, Any]:
        return {
            "version": OUTPUT_CONTRACT_VERSION,
            "kind": "document_answer",
            "producer": self.agent_id,
            "documents": [d.summary() for d in documents],
            "document_paths": [d.path for d in documents],
            "question": question,
            "intent": intent,
            "answer": answer,
            "citations": citations,
            "grounded": grounded,
            "confidence": confidence,
            "insufficient_evidence": insufficient,
            "missing": missing,
            "evidence": [
                {
                    "excerpt": index,
                    "chunk_id": item.chunk.chunk_id,
                    "location": item.chunk.citation(),
                    "section": " > ".join(item.chunk.section_path),
                    "score": round(item.score, 5),
                    "from_ocr": item.chunk.from_ocr,
                    "text": item.chunk.text,
                }
                for index, item in enumerate(excerpts, start=1)
            ],
            "chunk_count": len(chunks),
            "ocr": ocr_report,
            "warnings": warnings,
            "models": {"text": self.text_client.model, "vision": self.vision_client.model},
        }

    def _success(self, context, start, logs, documents, question, intent, answer_text,
                 payload, grounding, citations, excerpts, report, ocr_report, chunks,
                 warnings, image_descriptions) -> TaskResult:
        confidence = _confidence(grounding, report, payload, self.retrieval_config)
        contract = self._contract(
            documents, question, intent, answer_text, citations, chunks, excerpts,
            grounding.grounded, confidence, warnings, ocr_report,
            payload.insufficient_evidence, payload.missing)
        return TaskResult(
            task_id=context.task_id,
            status="success",
            output=answer_text,
            artifacts=[d.path for d in documents],
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name,
                "execution_logs": logs,
                "documents": [d.summary() for d in documents],
                "citations": citations,
                "grounded": grounding.grounded,
                "grounding_mode": self.grounding_mode,
                "grounding_problems": grounding.problems,
                "unverified_quotes": grounding.unverified_quotes,
                "unsupported_numbers": grounding.unsupported_numbers,
                "verified_quotes": grounding.verified_quotes,
                "confidence": confidence,
                "retrieval": {
                    "chunk_count": len(chunks),
                    "excerpts_used": len(excerpts),
                    "dense_available": report.dense_available,
                    "max_dense_score": report.max_dense_score,
                    "term_coverage": report.term_coverage,
                },
                "ocr": ocr_report,
                "image_descriptions": image_descriptions,
                "warnings": warnings,
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start,
            agent_id=self.agent_id,
        )

    def _transcription_result(self, context, start, logs, documents,
                              ocr_report) -> TaskResult:
        parts: List[str] = []
        for doc in documents:
            for page in doc.pages:
                text = page.text.strip()
                if text:
                    label = page.label or f"page {page.number}"
                    parts.append(f"--- {doc.filename} / {label} ---\n{text}")
        transcript = "\n\n".join(parts)
        warnings = [f"{d.filename}: {w}" for d in documents for w in d.warnings]
        contract = self._contract(
            documents, "transcribe", "transcribe", transcript, [], [], [],
            grounded=True, confidence="high", warnings=warnings, ocr_report=ocr_report,
            insufficient=False, missing="")
        self._log(logs, context.task_id,
                  f"Returned verbatim transcript ({len(transcript)} chars)")
        return TaskResult(
            task_id=context.task_id,
            status="success",
            output=transcript,
            artifacts=[d.path for d in documents],
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name,
                "execution_logs": logs,
                "documents": [d.summary() for d in documents],
                # A transcript is a verbatim copy of extracted text: no model rewrote it,
                # so it is grounded by construction.
                "grounded": True,
                "confidence": "high",
                "citations": [],
                "grounding_mode": self.grounding_mode,
                "grounding_problems": [],
                "verified_quotes": [],
                "unverified_quotes": [],
                "unsupported_numbers": [],
                "ocr": ocr_report,
                "warnings": warnings,
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start,
            agent_id=self.agent_id,
        )

    def _insufficient_result(self, context, start, logs, documents, question, report,
                             ocr_report, chunks) -> TaskResult:
        missing_terms = [t for t in report.query_terms if t not in report.covered_terms]
        answer = ("The document does not appear to contain information answering this "
                  "question.")
        if missing_terms:
            answer += (" None of these terms were found in the text: "
                       f"{', '.join(missing_terms[:10])}.")
        warnings = [f"{d.filename}: {w}" for d in documents for w in d.warnings]
        warnings.extend(report.notes)
        self._log(logs, context.task_id,
                  "Returning 'not found': retrieval produced no sufficient evidence")
        contract = self._contract(
            documents, question, "question", answer, [], chunks, report.results,
            grounded=True, confidence="none", warnings=warnings, ocr_report=ocr_report,
            insufficient=True, missing=", ".join(missing_terms))
        return TaskResult(
            task_id=context.task_id,
            status="success",
            output=answer,
            artifacts=[d.path for d in documents],
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name,
                "execution_logs": logs,
                "documents": [d.summary() for d in documents],
                "grounded": True,
                "confidence": "none",
                "insufficient_evidence": True,
                "citations": [],
                "grounding_mode": self.grounding_mode,
                "grounding_problems": [],
                "verified_quotes": [],
                "unverified_quotes": [],
                "unsupported_numbers": [],
                "retrieval": {
                    "chunk_count": len(chunks),
                    "excerpts_used": len(report.results),
                    "dense_available": report.dense_available,
                    "max_dense_score": report.max_dense_score,
                    "term_coverage": report.term_coverage,
                },
                "ocr": ocr_report,
                "warnings": warnings,
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start,
            agent_id=self.agent_id,
        )


def _grounding_rank(result) -> int:
    """Lower is better; used to keep the better of two answer attempts."""
    return (len(result.unverified_quotes) * 3 + len(result.unsupported_numbers) * 2
            + len(result.invalid_citations))


def _confidence(grounding, report: RetrievalReport, payload: AnswerPayload,
                config: RetrievalConfig) -> str:
    if payload.insufficient_evidence:
        return "none"
    if not grounding.grounded:
        return "low"
    strong_dense = (report.max_dense_score is not None
                    and report.max_dense_score >= config.dense_evidence_threshold + 0.15)
    if grounding.verified_quotes and (strong_dense or report.term_coverage >= 0.75):
        return "high"
    if grounding.verified_quotes or strong_dense:
        return "medium"
    return "low"
