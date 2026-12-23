"""The writing agent.

The last task in a plan. Every other agent answers one question; this one answers the
question the user actually asked, which is "where does this leave me?" -- what was
established, what was not done, and what still needs doing.

Three things define it:

**The ledger is never written by a model.** What ran, what failed, what was blocked and
what could not be substantiated are facts about the run, read out of the scheduler's
records and the agents' output contracts. A model asked to summarise five tasks will
report six, or call a failure a partial success. The model writes connective prose and
nothing else.

**It reports failure.** Declared ``always_run`` in a plan, it runs even when the tasks
it depends on failed -- which is precisely when a report matters. An agent that can
only describe successful runs is a press release.

**It degrades instead of failing.** No Ollama: the whole document is assembled from the
contracts, which is what ``plain`` mode does by design. Unsupported prose: the prose is
rewritten, and dropped if the rewrite still does not check out. The deterministic
document is always complete; the model only ever makes it read better.
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...config import settings
from ...llm.ollama_client import OllamaClient, VisionBackendError
from ...models.execution_plan import TaskResult
from ...scheduler.execution_context import ExecutionContext
from ..base import BaseAgent, file_context, request_brief, uploaded_programs
from ..deliverables import (CONJOINED, EXPORT_CUES_AFTER, EXPORT_CUES_BEFORE,
                            EXPORT_WORDS, MAX_EXPORTS, formats_in_text)
from . import author as authoring
from .composer import build_evidence_block, build_outstanding_block, compose
from .findings import Bibliography, Finding, build_bibliography, findings_from_inputs
from .grounding import NarrativeGuard, collect_supported_values
from .ledger import Ledger, build_ledger, deduplicate_outstanding
from .prompts import (
    REGROUND_PROMPT, SECTION_PROMPT, SECTION_SYSTEM, SYNTHESIS_PROMPT,
    SYNTHESIS_SYSTEM,
)
from .style import (
    DEFAULT_FORMAT, DEFAULT_MODE, WritingStyle, normalize_format, normalize_mode,
    style_for,
)

logger = logging.getLogger(__name__)

OUTPUT_CONTRACT_VERSION = "1.0"

#: Where a plan may state how much writing to do.
_MODE_KEYS = ("writing_mode", "mode", "style", "effort", "detail")

#: Where a plan may state the document's shape.
_FORMAT_KEYS = ("format", "output_format", "document_format", "report_format",
                "shape")

#: "write a brief", "as a summary", "format: report"
_FORMAT_IN_TEXT = re.compile(
    r"\b(?:format|as|write|produce|give\s+me)\s+(?:an?\s+)?"
    r"(report|summary|brief|status\s+update|executive\s+summary)\b",
    re.IGNORECASE)

#: Where a plan may name what the document is about.
_GOAL_KEYS = ("goal", "title", "topic", "subject", "question", "request")

#: Where a plan may state which *file* to write. Distinct from ``_FORMAT_KEYS``,
#: which is the document's shape -- a report rather than a brief. Both are read,
#: because a plan writing ``{"format": "pdf"}`` plainly means the file.
_EXPORT_KEYS = ("export_format", "export", "file_format", "save_as",
                "save_format", "output_file_format", "deliverable_format")

#: The language that says a task wants a *file*, shared with both selectors so
#: that the agent routing a document task and the agent writing the document
#: cannot disagree about what counts as one. See ``agents/deliverables.py``.
_EXPORT_WORDS = EXPORT_WORDS
_EXPORT_CUES_BEFORE = EXPORT_CUES_BEFORE
_EXPORT_CUES_AFTER = EXPORT_CUES_AFTER
_CONJOINED = CONJOINED
_MAX_EXPORTS = MAX_EXPORTS
_formats_in_text = formats_in_text


class WritingAgent(BaseAgent):
    """Turns the other agents' verified output into one document."""

    agent_id = "writing_agent"
    agent_name = "Writing Agent"
    capabilities = [
        # The first six are the planner's own vocabulary (planning/agent_selector.py).
        # A runtime agent publishing different words for the same job is how a
        # correctly planned writing task fails to find an agent.
        "writing", "report_generation", "text_generation", "documentation",
        "summarization", "editing",
        "report_writing", "document_generation", "synthesis", "content_creation",
        "status_reporting", "executive_summary", "final_answer_composition",
        "formatting",
    ]
    # Declared so a plan granting file_writer still routes here. The document is
    # written through this agent's own output directory, not the tool, because the
    # report must exist even when no tool was granted.
    supported_tools: List[str] = ["file_writer"]
    #: document_export is how a report becomes a PDF or DOCX someone can open;
    #: without it the writing agent could only ever leave a .md behind.
    #: Not chart_renderer: this agent reports figures other agents computed, and
    #: one that drew its own would be charting numbers it never verified. Not
    #: file_search: it is handed its inputs by the scheduler.
    optional_tools: List[str] = ["document_export"]
    max_concurrency = 1

    def __init__(self,
                 text_client: Optional[OllamaClient] = None,
                 mode: Optional[str] = None,
                 output_format: Optional[str] = None,
                 grounding: Optional[str] = None,
                 output_dir: Optional[str] = None,
                 authoring: Optional[bool] = None):
        self.default_mode = normalize_mode(
            mode if mode is not None else settings.WRITING_MODE, DEFAULT_MODE)
        self.default_format = normalize_format(
            output_format if output_format is not None else settings.WRITING_FORMAT,
            DEFAULT_FORMAT)
        self.text_client = text_client or OllamaClient(
            model=settings.WRITING_TEXT_MODEL,
            timeout=settings.WRITING_LLM_TIMEOUT,
            temperature=settings.WRITING_LLM_TEMPERATURE,
        )
        grounding_mode = (grounding or settings.WRITING_GROUNDING or "strict").lower()
        self.grounding_mode = (grounding_mode
                               if grounding_mode in ("strict", "warn", "off")
                               else "strict")
        self.guard = NarrativeGuard(mode=self.grounding_mode)
        self.output_dir = Path(output_dir or settings.WRITING_OUTPUT_DIR)
        #: Whether a request for a document is written as that document (the
        #: default), or always answered with a report on the run. The reporter
        #: remains the fallback either way.
        self.authoring = (bool(getattr(settings, "WRITING_AUTHORING", True))
                          if authoring is None else bool(authoring))

    # ------------------------------------------------------------------- helpers
    @property
    def model_name(self) -> str:
        return getattr(self.text_client, "model", "unknown")

    def _log(self, logs: List[str], task_id: str, message: str) -> None:
        logs.append(message)
        logger.info("[WRITING_AGENT:%s] %s", task_id, message)

    def _resolve_style(self, context: ExecutionContext) -> WritingStyle:
        raw = context.resolved_inputs or {}
        meta = context.metadata or {}

        mode = self.default_mode
        for key in _MODE_KEYS:
            value = raw.get(key, meta.get(key))
            if value is not None:
                mode = normalize_mode(value, self.default_mode)
                break

        shape = self.default_format
        for key in _FORMAT_KEYS:
            value = raw.get(key, meta.get(key))
            if value is not None:
                shape = normalize_format(value, self.default_format)
                break
        else:
            match = _FORMAT_IN_TEXT.search(context.task_description or "")
            if match:
                shape = normalize_format(match.group(1), self.default_format)

        return style_for(mode, shape)

    @staticmethod
    def _goal(context: ExecutionContext) -> str:
        """What the document is about.

        The user's overall goal comes first: this agent writes the answer to the whole
        request, not to its own subtask, and a task described as "write up the results"
        would otherwise become the document's title.
        """
        raw = context.resolved_inputs or {}
        for key in _GOAL_KEYS:
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        if (context.user_goal or "").strip():
            return context.user_goal.strip()
        return (context.task_description or "").strip()

    @staticmethod
    def _requested_exports(context: ExecutionContext) -> List[str]:
        """Which file formats this task asked to be written, if any.

        Nothing is exported unless something asked for it. Returning ``[]`` is the
        normal answer: the markdown document is what most plans want.
        """
        raw = context.resolved_inputs or {}
        meta = context.metadata or {}
        wanted: List[str] = []

        def take(value: Any) -> None:
            if isinstance(value, str):
                candidates = [value]
            elif isinstance(value, (list, tuple)):
                candidates = [v for v in value if isinstance(v, str)]
            else:
                return
            for candidate in candidates:
                key = candidate.strip().lower().lstrip(".")
                fmt = _EXPORT_WORDS.get(key)
                if fmt and fmt not in wanted:
                    wanted.append(fmt)

        # A plan that states the format is believed without needing a cue word.
        for key in _EXPORT_KEYS + _FORMAT_KEYS:
            if key in raw:
                take(raw.get(key))
            if key in meta:
                take(meta.get(key))

        if not wanted:
            # The task's own wording is read before the overall goal: a goal that
            # mentions a PDF may be describing its input.
            for text in (context.task_description, context.user_goal):
                for fmt in _formats_in_text(text or ""):
                    if fmt not in wanted:
                        wanted.append(fmt)
                if wanted:
                    break

        # md is what the agent writes anyway; asking for it again is a no-op.
        return [fmt for fmt in wanted if fmt != "md"][:_MAX_EXPORTS]

    async def _export(self, context: ExecutionContext, document: str,
                      export_format: str, out_dir: Path,
                      goal: str) -> Optional[str]:
        """Write the document out through the document_export tool.

        Returns the path written, or ``None`` when the tool was not granted or
        could not write the file. Either way the markdown document survives, so a
        failed export costs the report nothing.
        """
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "document_export"), None)
        if tool is None:
            logger.info("[WRITING_AGENT] %s was asked for but document_export is "
                        "not available to this task", export_format)
            return None

        try:
            result = await tool({
                "content": document,
                "format": export_format,
                "filename": f"document.{export_format}",
                "title": (goal or "Report")[:120],
                "output_dir": str(out_dir),
            })
        except Exception as exc:                      # a tool must not kill a report
            logger.warning("[WRITING_AGENT] document_export raised: %s: %s",
                           type(exc).__name__, exc)
            return None

        if isinstance(result, dict) and not result.get("error"):
            path = result.get("path")
            if path:
                return str(path)
        logger.warning("[WRITING_AGENT] document_export could not write %s: %s",
                       export_format,
                       result.get("error") if isinstance(result, dict) else result)
        return None

    async def _ask(self, prompt: str, system: str, *, max_tokens: int) -> str:
        return await self.text_client.generate(
            prompt, system=system, json_format=True,
            num_ctx=settings.WRITING_CONTEXT_WINDOW, max_tokens=max_tokens)

    @staticmethod
    def _parse(raw: str, *keys: str) -> Dict[str, Any]:
        """Read the model's JSON, tolerating the usual decorations.

        A model that returns prose instead of JSON has not followed the instruction,
        and guessing at its structure invents content. The text is kept under the
        first requested key only when it is plainly the body that was asked for.
        """
        text = (raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
            text = re.sub(r"\s*```$", "", text).strip()
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                except (ValueError, TypeError):
                    data = None
            else:
                data = None
        if isinstance(data, dict):
            return data
        return {keys[0]: text} if keys and text else {}

    # ----------------------------------------------------------------- narration
    async def _write_overview(self, goal: str, ledger: Ledger, evidence: str,
                              style: WritingStyle, budget: "_Budget",
                              logs: List[str],
                              task_id: str) -> Tuple[str, List[str]]:
        """One model call for the overview and the key points."""
        if not evidence.strip():
            # Nothing was established. There is nothing to narrate, and asking the
            # model to narrate nothing is how a failed run acquires an upbeat summary.
            return "", []
        if not budget.spend():
            return "", []

        paragraphs = 1 if style.format == "summary" else 2
        prompt = SYNTHESIS_PROMPT.format(
            goal=goal or "(not stated)",
            status=ledger.headline(),
            evidence=evidence,
            outstanding_block=build_outstanding_block(ledger),
            paragraphs=paragraphs)
        try:
            raw = await self._ask(prompt, SYNTHESIS_SYSTEM,
                                  max_tokens=style.answer_tokens or 900)
        except Exception as exc:  # noqa: BLE001 - this is the safety net
            # Not only VisionBackendError: a malformed reply raises
            # ValueError from response.json(), and the reporter is the
            # fallback that must deliver whatever the model does.
            budget.close(f"{type(exc).__name__}: {exc}")
            self._log(logs, task_id, f"The model was unavailable: {exc}")
            return "", []

        budget.succeed()
        data = self._parse(raw, "overview")
        overview = str(data.get("overview") or "").strip()
        points = data.get("key_points")
        key_points = ([str(p).strip() for p in points if str(p).strip()]
                      if isinstance(points, list) else [])
        return overview, key_points

    async def _write_section(self, finding: Finding, bibliography: Bibliography,
                             style: WritingStyle, budget: "_Budget", logs: List[str],
                             task_id: str) -> Optional[str]:
        if not budget.spend():
            return None
        quotes = "\n".join(
            f'- "{str(q.get("text") or "")[:300]}"' for q in finding.quotes[:3]
            if str(q.get("text") or "").strip()) or "(none supplied)"
        prompt = SECTION_PROMPT.format(
            question=finding.question or finding.heading,
            answer=bibliography.renumber(finding.answer, finding.task_id)[:2500],
            evidence=quotes,
            sentences=4)
        try:
            raw = await self._ask(prompt, SECTION_SYSTEM, max_tokens=420)
        except Exception as exc:  # noqa: BLE001 - this is the safety net
            # Not only VisionBackendError: a malformed reply raises
            # ValueError from response.json(), and the reporter is the
            # fallback that must deliver whatever the model does.
            budget.close(f"{type(exc).__name__}: {exc}")
            self._log(logs, task_id, f"The model was unavailable: {exc}")
            return None
        budget.succeed()
        return str(self._parse(raw, "text").get("text") or "").strip() or None

    async def _reground(self, draft: str, problems: Sequence[str], evidence: str,
                        budget: "_Budget", logs: List[str],
                        task_id: str) -> Optional[str]:
        """One chance to remove what the contracts do not support."""
        if not budget.spend():
            return None
        prompt = REGROUND_PROMPT.format(draft=draft,
                                        problems="\n".join(f"- {p}" for p in problems),
                                        evidence=evidence)
        try:
            raw = await self._ask(prompt, SYNTHESIS_SYSTEM, max_tokens=900)
        except Exception as exc:  # noqa: BLE001 - this is the safety net
            # Not only VisionBackendError: a malformed reply raises
            # ValueError from response.json(), and the reporter is the
            # fallback that must deliver whatever the model does.
            budget.close(f"{type(exc).__name__}: {exc}")
            self._log(logs, task_id, f"The model was unavailable: {exc}")
            return None
        budget.succeed()
        return str(self._parse(raw, "overview").get("overview") or "").strip() or None

    # ------------------------------------------------------------------- execute
    async def execute(self, context: ExecutionContext) -> TaskResult:
        start = time.time()
        logs: List[str] = []
        task_id = context.task_id

        style = self._resolve_style(context)
        goal = self._goal(context)
        self._log(logs, task_id, f"Writing: {style.describe()}")

        findings = findings_from_inputs(context.resolved_inputs or {})

        # Tasks no agent could do produce no upstream result, so without this the
        # ledger counts only what ran and reports "all tasks completed" for a run
        # that dropped half of what was asked.
        gaps = (context.metadata or {}).get("capability_gaps") or []
        if gaps:
            self._log(logs, task_id,
                      f"{len(gaps)} task(s) were outside this system's "
                      f"capabilities and are reported as such")

        # Most requests to a writer are for a document about a subject -- code,
        # a topic, research findings -- not for a report on the run. Those are
        # authored. Only an explicit status report, or a run with no model,
        # goes straight to the reporter, which is also the fallback if
        # authoring cannot produce an acceptable draft.
        if (self.authoring and style.narrate
                and not authoring.wants_status_report(
                    context.task_description or "", context.user_goal or "")
                and str((context.resolved_inputs or {}).get("document_mode")
                        or "").lower() != "report"):
            authored = await self._author(context, start, logs, findings, gaps)
            if authored is not None:
                return authored
            self._log(logs, task_id, "Authoring did not produce an acceptable "
                                     "draft; writing a report on the results "
                                     "instead.")

        if not findings and not gaps:
            # Nothing upstream. This is a real condition, not an error: a plan can
            # place the writing task first by mistake, and saying so is more useful
            # than inventing a document out of the task description.
            return self._nothing_to_report(context, start, logs, goal, style)

        bibliography = build_bibliography(findings)
        ledger = build_ledger(findings, gaps)
        self._log(logs, task_id,
                  f"Read {len(findings)} task(s): {ledger.headline()} "
                  f"({len(bibliography)} source(s))")

        budget = _Budget(style.max_model_calls)
        evidence = build_evidence_block(findings, bibliography, style.evidence_budget)
        supported = collect_supported_values(findings)

        overview, key_points = "", []
        grounding_note = "not run"
        check = None
        if style.narrate and budget.limit:
            overview, key_points = await self._write_overview(
                goal, ledger, evidence, style, budget, logs, task_id)

            if overview:
                check = self.guard.check(overview, supported, ledger, evidence)
                if not check.grounded:
                    self._log(logs, task_id,
                              f"The draft did not check out: {check.summary}")
                    if self.grounding_mode == "strict":
                        rewritten = await self._reground(
                            overview, check.problems, evidence, budget, logs, task_id)
                        if rewritten:
                            recheck = self.guard.check(rewritten, supported, ledger,
                                                       evidence)
                            if recheck.grounded:
                                overview, check = rewritten, recheck
                                self._log(logs, task_id,
                                          "The rewritten overview checks out.")
                            else:
                                # Twice unsupported. The deterministic document is
                                # complete without prose, so drop it rather than
                                # print a claim no agent made.
                                self._log(logs, task_id,
                                          "The rewrite still did not check out; "
                                          "the written overview was dropped.")
                                overview, key_points, check = "", [], recheck
                        else:
                            overview, key_points = "", []
                # What went wrong is recorded in the contract and the logs, not in
                # the document: printing the rejected figure there puts the invented
                # number back in front of the reader, which is what dropping it was
                # for.
                if check is None or check.grounded:
                    grounding_note = "passed"
                elif overview:
                    grounding_note = ("did not pass; the narrative was kept with the "
                                      "problem recorded")
                else:
                    grounding_note = "did not pass; the written narrative was dropped"
            # Key points go through the same check: a figure is no safer in a bullet.
            if key_points:
                kept = []
                for point in key_points:
                    if self.guard.check(point, supported, ledger, evidence).grounded:
                        kept.append(point)
                if len(kept) != len(key_points):
                    self._log(logs, task_id,
                              f"Dropped {len(key_points) - len(kept)} key point(s) "
                              "the agents' results do not support.")
                key_points = kept

        section_prose: Dict[str, str] = {}
        if style.narrate_sections:
            for finding in ledger.completed:
                if not budget.can_spend():
                    break
                prose = await self._write_section(finding, bibliography, style,
                                                  budget, logs, task_id)
                if not prose:
                    continue
                section_check = self.guard.check(
                    prose, supported + collect_supported_values([finding]),
                    None, evidence)
                if section_check.grounded:
                    section_prose[finding.task_id] = prose
                else:
                    self._log(logs, task_id,
                              f"{finding.task_id}: the written section did not check "
                              f"out ({section_check.summary}); the agent's own "
                              "answer is printed instead.")

        document_id = uuid.uuid4().hex[:12]
        metrics = {
            "tasks_read": len(findings),
            "sources": len(bibliography),
            "model_calls": budget.succeeded,
            "model_calls_attempted": budget.spent,
            "model_calls_allowed": budget.limit,
            "sections_written": len(section_prose),
            "grounding": grounding_note,
            "elapsed_seconds": round(time.time() - start, 2),
        }

        document = compose(style=style, goal=goal, overview=overview,
                           key_points=key_points, ledger=ledger,
                           bibliography=bibliography, findings=findings,
                           section_prose=section_prose, document_id=document_id,
                           metrics=metrics)

        warnings: List[str] = []
        if budget.closed_reason:
            warnings.append(f"the model became unavailable and was not used again: "
                            f"{budget.closed_reason}")
        if style.narrate and budget.limit and not overview:
            warnings.append("the document was assembled from the agents' own reported "
                            "answers; no written narrative is included")
        if check is not None and not check.grounded:
            warnings.append(f"the written narrative did not check out: {check.summary}")

        artifacts: List[str] = []
        written_document: Optional[str] = None
        written_status: Optional[str] = None
        exported: List[str] = []
        try:
            out_dir = self.output_dir / document_id
            out_dir.mkdir(parents=True, exist_ok=True)
            document_path = out_dir / "document.md"
            document_path.write_text(document, encoding="utf-8")
            written_document = str(document_path)
            artifacts.append(written_document)

            # A markdown file is not what "save it as a PDF" asked for. When the
            # task names a file format and document_export is available, the
            # document is written out in that format too. The .md is always kept:
            # it is the source the export is made from, and losing it would make a
            # failed export indistinguishable from a document that was never built.
            for export_format in self._requested_exports(context):
                path = await self._export(context, document, export_format,
                                          out_dir, goal)
                if path:
                    exported.append(path)
                    artifacts.append(path)
                else:
                    warnings.append(
                        f"the document could not be written as {export_format}; "
                        f"the markdown source is in {document_path.name}")

            status_path = out_dir / "status.json"
            status_path.write_text(json.dumps({
                "document_id": document_id, "goal": goal, "style": style.describe(),
                "ledger": ledger.as_dict(),
                "findings": [f.as_dict() for f in findings],
                "sources": bibliography.reference_lines(),
                "metrics": metrics,
            }, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
            written_status = str(status_path)
            artifacts.append(written_status)
        except OSError as exc:
            warnings.append(f"could not write the document to disk: {exc}")

        contract = {
            "version": OUTPUT_CONTRACT_VERSION,
            "kind": "report",
            "producer": self.agent_id,
            "document_id": document_id,
            "goal": goal,
            "mode": style.mode,
            "format": style.format,
            "run_status": ledger.status,
            "headline": ledger.headline(),
            "document_markdown": document,
            "document_path": written_document,
            "status_json_path": written_status,
            # The files a person can actually open, when one was asked for.
            "exported_paths": list(exported),
            "overview": overview,
            "key_points": key_points,
            "ledger": ledger.as_dict(),
            "completed": [f.task_id for f in ledger.completed],
            "not_done": ([f.task_id for f in ledger.failed + ledger.blocked]
                         + [g["task_id"] for g in ledger.unsupported]),
            "unsupported": list(ledger.unsupported),
            "outstanding": [item.as_dict()
                            for item in deduplicate_outstanding(ledger.outstanding)],
            "sources": [{"number": index, "title": source.title, "url": source.url,
                         "provider": source.provider, "doi": source.doi,
                         "published": source.published}
                        for index, source in enumerate(bibliography.entries, start=1)],
            "grounded": check.grounded if check is not None else True,
            "verification": check.as_dict() if check is not None
                            else {"grounded": True, "problems": []},
            "model": self.model_name if budget.succeeded else "none",
            "model_calls": budget.succeeded,
            "warnings": warnings,
            "limitations": [],
            "metrics": metrics,
        }

        self._log(logs, task_id,
                  f"Document {document_id} written in {metrics['elapsed_seconds']}s "
                  f"({len(document)} chars, {budget.succeeded} model call(s), "
                  f"run status {ledger.status})")

        # The document itself is the output. A reporting task whose output is a
        # one-line summary would leave the scheduler's final_output holding a
        # description of the report instead of the report.
        return TaskResult(
            task_id=task_id, status="success", output=document, artifacts=artifacts,
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name if budget.succeeded else "none",
                "execution_logs": logs,
                "document_id": document_id,
                "mode": style.mode,
                "format": style.format,
                "run_status": ledger.status,
                "headline": ledger.headline(),
                "ledger": ledger.as_dict(),
                "model_calls": budget.succeeded,
                "grounded": contract["grounded"],
                "verification": contract["verification"],
                "warnings": warnings,
                "metrics": metrics,
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start, agent_id=self.agent_id)

    async def _author(self, context: ExecutionContext, start: float,
                      logs: List[str], findings: List[Finding],
                      gaps: Sequence[Dict[str, Any]]) -> Optional[TaskResult]:
        """Write the requested document from the upstream material.

        Returns ``None`` when no acceptable draft came back, so the caller can
        fall back to the reporter; the person gets a document either way.
        """
        task_id = context.task_id
        # The request as the brain understood it, when it restated one: "it"
        # resolved to what it meant, every requirement kept. The person's own
        # words otherwise.
        brief = request_brief(context)
        goal = (str(brief.get("request") or "").strip()
                or (context.user_goal or "").strip()
                or (context.task_description or "").strip())
        instruction = (context.task_description or "").strip() or goal
        bibliography = build_bibliography(findings)
        material = authoring.gather(findings, bibliography, gaps)
        # What the person uploaded, as the file reader read it before planning.
        uploads = file_context(context)
        if uploads:
            authoring.add_uploaded_files(material, uploads,
                                         programs=uploaded_programs(context))
            self._log(logs, task_id,
                      f"Writing from {len(uploads)} uploaded file(s) as well")
        title = (str(brief.get("title") or "").strip()
                 or (authoring.subject_title(goal) if goal else "Document"))

        self._log(logs, task_id,
                  "Authoring the document from "
                  + (f"{len(material.code)} program(s), {len(material.texts)} "
                     f"result(s) and {len(material.references)} source(s)"
                     if not material.empty else "the model's own knowledge "
                                               "(no upstream material)"))

        written = await authoring.author(
            self.text_client, goal=goal, instruction=instruction, title=title,
            material=material, num_ctx=settings.WRITING_CONTEXT_WINDOW,
            original=str(brief.get("original") or context.user_goal or ""))
        if written is None:
            return None

        document = written.markdown
        document_id = uuid.uuid4().hex[:12]
        warnings: List[str] = list(material.caveats)
        if written.from_knowledge:
            warnings.append("written from the model's general knowledge; no "
                            "sources were consulted")

        artifacts: List[str] = []
        exported: List[str] = []
        written_document: Optional[str] = None
        try:
            out_dir = self.output_dir / document_id
            out_dir.mkdir(parents=True, exist_ok=True)
            document_path = out_dir / "document.md"
            document_path.write_text(document, encoding="utf-8")
            written_document = str(document_path)
            artifacts.append(written_document)
            for export_format in self._requested_exports(context):
                path = await self._export(context, document, export_format,
                                          out_dir, written.title)
                if path:
                    exported.append(path)
                    artifacts.append(path)
                else:
                    warnings.append(
                        f"the document could not be written as "
                        f"{export_format}; the markdown source is in "
                        f"{document_path.name}")
        except OSError as exc:
            warnings.append(f"could not write the document to disk: {exc}")

        elapsed = round(time.time() - start, 2)
        sources = [{"number": index, "title": source.title, "url": source.url,
                    "provider": source.provider, "doi": source.doi,
                    "published": source.published}
                   for index, source in enumerate(bibliography.entries,
                                                  start=1)]
        completed = [f.task_id for f in findings if f.succeeded]
        not_done = [f.task_id for f in findings if not f.succeeded]
        contract = {
            "version": OUTPUT_CONTRACT_VERSION,
            "kind": "report",
            "producer": self.agent_id,
            "document_id": document_id,
            "goal": goal,
            "mode": "authored",
            "format": written.kind,
            "title": written.title,
            "run_status": "completed" if not not_done else "partial",
            "headline": written.title,
            "document_markdown": document,
            "document_path": written_document,
            "status_json_path": None,
            "exported_paths": list(exported),
            "completed": completed,
            "not_done": not_done,
            "outstanding": [],
            "sources": sources,
            "from_knowledge": written.from_knowledge,
            "grounded": True,
            "verification": {"grounded": True, "problems": []},
            "model": self.model_name,
            "model_calls": written.model_calls,
            "warnings": warnings,
            "limitations": [],
            "metrics": {"tasks_read": len(findings), "sources": len(sources),
                        "programs": len(material.code),
                        "model_calls": written.model_calls,
                        "words": len(re.findall(r"\b\w+\b", document)),
                        "elapsed_seconds": elapsed},
        }
        self._log(logs, task_id,
                  f"Authored a {written.kind.replace('_', ' ')} "
                  f"'{written.title}' in {elapsed}s "
                  f"({contract['metrics']['words']} words, "
                  f"{written.model_calls} model call(s)"
                  + (f", exported {', '.join(Path(p).suffix for p in exported)}"
                     if exported else "") + ")")
        return TaskResult(
            task_id=task_id, status="success", output=document,
            artifacts=artifacts,
            metadata={
                "agent_id": self.agent_id, "model": self.model_name,
                "execution_logs": logs, "document_id": document_id,
                "mode": "authored", "format": written.kind,
                "run_status": contract["run_status"],
                "headline": written.title,
                "model_calls": written.model_calls, "grounded": True,
                "warnings": warnings, "metrics": contract["metrics"],
                "output_contract": contract, "error_type": None,
            },
            execution_time=time.time() - start, agent_id=self.agent_id)

    def _nothing_to_report(self, context: ExecutionContext, start: float,
                           logs: List[str], goal: str,
                           style: WritingStyle) -> TaskResult:
        """No upstream tasks at all.

        Reported as a successful, honest document rather than a failure: the writing
        task did its job, and the plan is what is wrong. Failing here would also
        cascade into blocking anything downstream of it.
        """
        message = ("This task had no upstream results to report on. Either it has no "
                   "dependencies in the plan, or none of them produced a result.")
        self._log(logs, context.task_id, message)
        document = (f"# {goal or 'Report'}\n\n"
                    f"**Nothing to report.** {message}\n")
        contract = {
            "version": OUTPUT_CONTRACT_VERSION, "kind": "report",
            "producer": self.agent_id, "goal": goal, "mode": style.mode,
            "format": style.format, "run_status": "nothing_to_report",
            "headline": message, "document_markdown": document,
            "completed": [], "not_done": [],
            "outstanding": [{"severity": "blocked", "task_id": context.task_id,
                             "summary": "no upstream results were available",
                             "detail": message,
                             "suggestion": "give this task the dependencies whose "
                                           "output it should report on"}],
            "sources": [], "grounded": True, "model": "none", "model_calls": 0,
            "warnings": [message], "limitations": [], "metrics": {"tasks_read": 0},
        }
        return TaskResult(
            task_id=context.task_id, status="success", output=document,
            metadata={"agent_id": self.agent_id, "execution_logs": logs,
                      "run_status": "nothing_to_report", "headline": message,
                      "model_calls": 0, "warnings": [message],
                      "output_contract": contract, "error_type": None},
            execution_time=time.time() - start, agent_id=self.agent_id)


class _Budget:
    """The run's model-call allowance.

    One allowance for narration, section prose and the re-grounding pass together, so
    a five-finding document cannot quietly make fifteen calls at a mode advertised as
    costing six. It closes itself when the daemon turns out to be unreachable, which
    otherwise costs one timeout per finding and reports calls that produced nothing.
    """

    def __init__(self, limit: int):
        self.limit = max(0, int(limit))
        self.spent = 0
        self.succeeded = 0
        self.closed_reason: Optional[str] = None

    def can_spend(self) -> bool:
        return self.closed_reason is None and self.spent < self.limit

    def spend(self) -> bool:
        if not self.can_spend():
            return False
        self.spent += 1
        return True

    def succeed(self) -> None:
        self.succeeded += 1

    def close(self, reason: str) -> None:
        if self.closed_reason is None:
            self.closed_reason = reason
