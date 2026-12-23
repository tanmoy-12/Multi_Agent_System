"""Data Analysis Agent.

Answers questions about tabular data by computing, not by generating:

    load tables -> recover types -> compute statistics -> derive findings
        -> answer directly if the question is arithmetic
        -> otherwise narrate the computed numbers -> verify every figure

Two properties follow from that ordering and are worth stating plainly.

The statistics and the report are produced with no language model at all, so the agent
still returns a complete, correct result when Ollama is stopped or the model is missing.
Narration is an enhancement layer, never a dependency.

And because the numbers exist before the prose, verification can be exact: every figure in
the narrative is checked against the computed values, which is a stronger guarantee than
is available for free-text documents.
"""
from __future__ import annotations

import asyncio

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from ...config import settings
from ...llm.ollama_client import OllamaClient, VisionBackendError
from ...models.execution_plan import TaskResult
from ...scheduler.execution_context import ExecutionContext
from ..unpack import expand_archives
from ..base import (BaseAgent, directory_in as _directory_in,
                    named_among as _named_among,
                    uploaded_files as _uploaded_files)
from .analytics import analyze_dataframe, combine_tables, json_safe
from .charts import MAX_CHARTS_TOTAL, ChartSpec, chart_block, plan_charts
from .grouped import DEFAULT_LIMIT, GroupedAnswer, build_sql, detect_grouping

#: An arithmetic expression stated outright in the question: "what is
#: (1200-980)/1200 * 100". A 7B model asked to do this in its head gets it wrong
#: often enough that a report should never carry the answer, and SymPy is exact.
#: Four characters of arithmetic ("x = 2") is not an expression worth evaluating,
#: so an operator and two numbers are required.
_EXPRESSION_RE = re.compile(
    r"(?<![\w.])((?:\(\s*)?-?\d[\d,]*(?:\.\d+)?"
    r"(?:\s*[-+*/^%]\s*\(?\s*-?\d[\d,]*(?:\.\d+)?\)?){1,12})(?![\w.])")
from .grounding import NarrativePayload, NumericGuard, collect_numbers
from .insights import Finding, derive_findings, findings_to_dicts
from .prompts import (
    NARRATION_PROMPT, NARRATION_SYSTEM_PROMPT, REGROUND_PROMPT,
)
from .query import DirectAnswer, answer_directly
from .reporting import build_report, write_json
from .tabular import TABULAR_EXTENSIONS, Table, TabularError, TabularLimits, load_tables
from ...tools.sql_query import loadable as sql_loadable, table_name_for as sql_table_name

logger = logging.getLogger(__name__)

OUTPUT_CONTRACT_VERSION = "1.0"

_PATH_RE = re.compile(
    r"""(?P<quoted>"[^"]+"|'[^']+')|(?P<bare>(?:[A-Za-z]:)?[\w./\\~-]*[\w)-]\.(?:"""
    + "|".join(sorted(e.lstrip(".") for e in TABULAR_EXTENSIONS))
    + r"))", re.IGNORECASE)

# Characters of statistics JSON handed to the narrator. The full dict for a wide table can
# exceed the context window, so the prompt gets a trimmed view while verification still
# runs against the complete computed set.
_STATS_PROMPT_BUDGET = 6000


class DataAnalysisAgent(BaseAgent):
    agent_id = "data_analysis_agent"
    agent_name = "Data Analysis Agent"
    capabilities = [
        "data_analysis", "statistics", "statistical_analysis", "tabular_analysis",
        "csv_analysis", "excel_analysis", "spreadsheet_analysis", "data_profiling",
        "descriptive_statistics", "correlation_analysis", "outlier_detection",
        "data_quality", "aggregation", "data_aggregation", "dataset_summary",
    ]
    # Deliberately NOT "compute" or "math": planners emit those for arithmetic coding
    # tasks (a factorial task in this repo declares exactly compute + math), and a
    # capability that broad would pull such work away from the coding agent.
    # file_reader is accepted when a plan grants it; datasets elsewhere on disk are read
    # directly by this agent.
    supported_tools = ["file_reader"]
    #: Querying, charting and exact arithmetic over the data it has loaded.
    optional_tools = ["file_search", "sql_query", "chart_renderer", "calculator",
                      "table_convert", "archive_extract"]
    max_concurrency = 1

    def __init__(self,
                 text_client: Optional[OllamaClient] = None,
                 limits: Optional[TabularLimits] = None,
                 grounding: Optional[str] = None,
                 narration: Optional[bool] = None,
                 output_dir: Optional[str] = None):
        self.text_client = text_client or OllamaClient(
            model=settings.ANALYSIS_TEXT_MODEL,
            timeout=settings.ANALYSIS_LLM_TIMEOUT,
            temperature=settings.ANALYSIS_LLM_TEMPERATURE,
        )
        self.limits = limits or TabularLimits(
            max_file_mb=settings.ANALYSIS_MAX_FILE_MB,
            max_rows=settings.ANALYSIS_MAX_ROWS,
            max_tables=settings.ANALYSIS_MAX_TABLES,
        )
        mode = (grounding or settings.ANALYSIS_GROUNDING or "strict").lower()
        self.grounding_mode = mode if mode in ("strict", "warn", "off") else "strict"
        self.guard = NumericGuard(mode=self.grounding_mode)
        self.narration = settings.ANALYSIS_NARRATION if narration is None else narration
        self.output_dir = Path(output_dir or settings.ANALYSIS_OUTPUT_DIR)

    # ------------------------------------------------------------------ helpers
    @property
    def model_name(self) -> str:
        return getattr(self.text_client, "model", "unknown")

    def _log(self, logs: List[str], task_id: str, message: str) -> None:
        logs.append(message)
        logger.info("[ANALYSIS_AGENT:%s] %s", task_id, message)

    def _fail(self, context: ExecutionContext, start: float, logs: List[str],
              message: str, error_type: str,
              extra: Optional[Dict[str, Any]] = None) -> TaskResult:
        logger.error("[ANALYSIS_AGENT:%s] FAILED (%s): %s",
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
            task_id=context.task_id, status="failed", output=None, artifacts=[],
            metadata=metadata, execution_time=time.time() - start,
            agent_id=self.agent_id, error=message,
        )

    # ------------------------------------------------------- input resolution
    def _candidate_paths(self, context: ExecutionContext
                         ) -> Tuple[List[str], Optional[str]]:
        """Collect dataset paths and an explicit question from the resolved inputs."""
        raw = context.resolved_inputs or {}
        paths: List[str] = []
        question: Optional[str] = None

        # Paths a plan states outright, and paths merely found lying around upstream,
        # are kept apart: an upstream agent's artifacts include its own report, and
        # analysing your predecessor's report instead of the data is a silent wrong
        # answer rather than an error. Incidental paths are used only when nothing was
        # stated, and only when they are tabular.
        incidental: List[str] = []

        def add(value: Any, into: Optional[List[str]] = None) -> None:
            target = paths if into is None else into
            if isinstance(value, str):
                if value.strip():
                    target.append(value.strip())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    add(item, into)
            elif isinstance(value, dict):
                for key in ("path", "file_path", "filename", "source_file", "source"):
                    if isinstance(value.get(key), str):
                        add(value[key], into)
                        break

        for key in ("datasets", "dataset", "documents", "source_files", "file_path",
                    "files", "paths", "data"):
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
                    # Stated by the producer: these are the data it read.
                    add(contract.get("dataset_paths"))
                    add(contract.get("datasets"))
                    add(contract.get("document_paths"))
                    # Everything else an upstream task happened to write.
                    add(contract.get("artifacts"), incidental)
                add(record.get("artifacts"), incidental)

        for match in _PATH_RE.finditer(context.task_description or ""):
            token = (match.group("quoted") or match.group("bare") or "").strip("\"'").strip()
            if token:
                paths.append(token)

        # The user's goal, as a last resort. It is the same text for every task in
        # the plan, so it must never outrank what this task named -- but the
        # decomposer routinely shortens a path on its way into a task. A live goal
        # named `test_outputs/analysis_fixtures/orders.csv`; the task it produced
        # said `'orders.csv'`, which resolves to nothing, so the agent searched the
        # whole project, found 25 candidates and refused to guess between them.
        goal_paths: List[str] = []
        for match in _PATH_RE.finditer(str(getattr(context, "user_goal", "") or "")):
            token = (match.group("quoted") or match.group("bare") or "").strip("\"'").strip()
            if token:
                goal_paths.append(token)

        def resolve(candidates: List[str], tabular_only: bool) -> List[str]:
            found: List[str] = []
            for candidate in candidates:
                expanded = Path(candidate).expanduser()
                if not expanded.is_absolute():
                    expanded = Path.cwd() / expanded
                key = str(expanded)
                if not expanded.is_file() or key in found:
                    continue
                if tabular_only and expanded.suffix.lower() not in TABULAR_EXTENSIONS:
                    continue
                found.append(key)
            return found

        resolved = resolve(paths, tabular_only=False)
        if not resolved:
            resolved = resolve(goal_paths, tabular_only=True)
        if not resolved:
            resolved = resolve(incidental, tabular_only=True)
        return resolved, question

    # ---------------------------------------------------------------- narration
    @staticmethod
    def _trim_statistics(statistics: Dict[str, Any]) -> Dict[str, Any]:
        """A compact view for the prompt; verification still uses the full statistics."""
        correlations = statistics.get("correlations") or {}
        return {
            "profile": {k: v for k, v in (statistics.get("profile") or {}).items()
                        if k != "dtypes"},
            "descriptive_statistics": statistics.get("descriptive_statistics") or {},
            "datetime_summary": statistics.get("datetime_summary") or {},
            "categorical_top_values": statistics.get("categorical_top_values") or {},
            # The full matrices are redundant with the ranked pairs and dominate the
            # token budget on wide tables.
            "strongest_associations": correlations.get("strongest_pairs") or [],
            "outlier_screening": {
                k: {kk: vv for kk, vv in v.items() if kk != "row_indices"}
                for k, v in (statistics.get("outlier_screening") or {}).items()
                if (v.get("count") or 0) > 0
            },
        }

    def _uploaded_datasets(self, context: ExecutionContext,
                           logs: List[str]) -> List[str]:
        """Tabular files uploaded for this run, narrowed by name when one is named.

        One upload: it is the dataset. Several: the task or the goal usually names
        which, and ``named_among`` picks it. Several with nothing to go on: all of
        them are analysed, because the person uploaded every one of them for this
        run and dropping the rest silently would be the wrong kind of guess.
        """
        found = _uploaded_files(context, TABULAR_EXTENSIONS)
        if not found:
            return []
        named = _named_among(found, context.task_description or "",
                             getattr(context, "user_goal", "") or "")
        chosen = named or found
        if len(chosen) == 1:
            self._log(logs, context.task_id,
                      f"Using the uploaded dataset: {chosen[0]}")
        else:
            self._log(logs, context.task_id,
                      f"Using {len(chosen)} uploaded dataset(s): {chosen}")
        return chosen

    async def _search_for_datasets(self, context: ExecutionContext,
                                   logs: List[str]) -> List[str]:
        """Tabular files that could be the dataset nobody named. Possibly none.

        Searched under a directory the task mentions when it mentions one, so a
        task about ``data/sales`` does not turn up every CSV in the project. The
        user's goal is consulted for that directory too: the decomposer shortens
        ``test_outputs/analysis_fixtures/orders.csv`` in the goal to ``'orders.csv'``
        in the task, which is how a live run searched the whole project, found 25
        candidates and refused to guess between them.
        """
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "file_search"), None)
        if tool is None:
            return []

        arguments: Dict[str, Any] = {
            "extensions": sorted(TABULAR_EXTENSIONS),
            "limit": 25,
        }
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
                      f"file_search found {len(found)} candidate dataset(s)")
        named = _named_among(found, context.task_description or "",
                             getattr(context, "user_goal", "") or "")
        if named and len(named) < len(found):
            self._log(logs, context.task_id,
                      f"{len(named)} of them are named in the task or the goal: "
                      f"{named}")
            return named
        return found


    async def _evaluate_expression(self, context: ExecutionContext, question: str,
                                   logs: List[str]) -> Optional[Dict[str, Any]]:
        """Evaluate arithmetic the question states outright. None when it states none.

        This is not a statistic over the data; it is the sum the asker wrote down.
        Computing it exactly costs nothing and stops a model doing it in its head.
        """
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "calculator"), None)
        if tool is None or not question:
            return None
        match = _EXPRESSION_RE.search(question)
        if match is None:
            return None

        expression = match.group(1).replace(",", "").strip()
        try:
            result = await tool({"expression": expression})
        except Exception as exc:  # noqa: BLE001 - arithmetic must not fail the task
            self._log(logs, context.task_id,
                      f"calculator raised: {type(exc).__name__}: {exc}")
            return None
        if not isinstance(result, dict) or result.get("error"):
            return None

        self._log(logs, context.task_id,
                  f"Evaluated {expression} = {result.get('result')}")
        return {"expression": expression, "result": result.get("result"),
                "numeric": result.get("numeric"),
                "text": f"{expression} = {result.get('result')}."}

    async def _grouped_answer(self, context: ExecutionContext, question: str,
                              tables: List[Table],
                              per_table: Dict[str, Dict[str, Any]],
                              logs: List[str]) -> Optional[GroupedAnswer]:
        """Answer a per-group question with real SQL, or return None.

        None is the normal answer: most questions are not grouped, and a grouping
        whose columns cannot be identified is left alone rather than guessed at.
        The statement is built from column names that exist in the table, so no
        text from the question reaches the engine.
        """
        if not question:
            return None
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "sql_query"), None)
        if tool is None:
            return None

        for table in tables:
            if not sql_loadable(table.source):
                continue
            detected = detect_grouping(question, per_table.get(table.name, {}))
            if detected is None:
                continue
            aggregate, word, value_column, group_column = detected
            statement = build_sql(aggregate, value_column, group_column,
                                  sql_table_name(table.source), DEFAULT_LIMIT)
            try:
                result = await tool({"query": statement,
                                     "files": [str(table.source)],
                                     "limit": DEFAULT_LIMIT})
            except Exception as exc:  # noqa: BLE001 - statistics stand without it
                self._log(logs, context.task_id,
                          f"sql_query raised: {type(exc).__name__}: {exc}")
                continue
            if not isinstance(result, dict) or result.get("error"):
                detail = result.get("error") if isinstance(result, dict) else result
                self._log(logs, context.task_id, f"sql_query declined: {detail}")
                continue

            answer = GroupedAnswer(
                aggregate=aggregate, aggregate_word=word,
                value_column=value_column, group_column=group_column,
                sql=statement, rows=list(result.get("rows") or []),
                truncated=bool(result.get("truncated")))
            self._log(logs, context.task_id,
                      f"Grouped answer over {table.name}: {word} of "
                      f"{value_column} by {group_column} "
                      f"({len(answer.rows)} group(s))")
            return answer
        return None

    @staticmethod
    def _grouping_caveats(tables: List[Table]) -> List[str]:
        """SQL reads the file; the statistics were computed on the loaded frame.

        When the loader trimmed rows or columns, the two disagree, and a reader
        comparing the breakdown with the profile above would find figures that do
        not add up. Say so rather than let them discover it.
        """
        caveats: List[str] = []
        for table in tables:
            if any("kept the first" in w or "rows; truncated" in w.lower()
                   for w in table.warnings):
                caveats.append(
                    f"the per-group breakdown was computed by SQL over the whole of "
                    f"{table.source}, while the statistics above were computed on the "
                    f"loaded sample, so the two may not reconcile")
        return caveats

    #: Which words in a request mean "hand me the data itself, as a file",
    #: and which file that is. ``pdf`` and ``docx`` are deliberately absent:
    #: a document about the data is the writing agent's job, and claiming it
    #: here is how the analysis agent would start producing reports nobody
    #: asked it for.
    _DATA_FILE_FORMATS = (
        ("xlsx", ("spreadsheet", "excel", "xlsx", "workbook", ".xls")),
        ("csv", ("csv", "comma-separated", "comma separated")),
        ("tsv", ("tsv", "tab-separated", "tab separated")),
        ("json", ("as json", "json file", "to json", "json format")),
    )

    @classmethod
    def _data_file_wanted(cls, *texts: str) -> Optional[str]:
        """The format the person asked the *data* to come back as, if any.

        Requires a delivery word as well as a format word. A task that merely
        says "the sales spreadsheet" is naming its input, not asking for a new
        one; "give me the sales spreadsheet" is asking.
        """
        blob = " ".join(t for t in texts if t).lower()
        if not blob:
            return None
        delivery = ("export", "convert", "save", "write", "produce", "output",
                    "give me", "hand me", "provide", "deliver", "download",
                    "as a", "as an", "into a", "into an", "to a ", "to an ")
        if not any(word in blob for word in delivery):
            return None
        for fmt, words in cls._DATA_FILE_FORMATS:
            if any(word in blob for word in words):
                return fmt
        return None

    async def _export_the_data(self, context: ExecutionContext,
                               tables: List[Table], out_dir: Path,
                               logs: List[str]) -> List[Dict[str, Any]]:
        """Write the dataset back out as the file kind the request named.

        Nothing happens unless the request asked for one, so the ordinary
        analysis is unchanged. A failure here is logged and dropped: the
        analysis itself succeeded, and losing it over a conversion would be
        the wrong trade.
        """
        fmt = self._data_file_wanted(context.task_description or "",
                                     getattr(context, "user_goal", "") or "")
        if not fmt:
            return []

        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "table_convert"), None)
        if tool is None:
            self._log(logs, context.task_id,
                      f"A {fmt} of the data was asked for, but table_convert "
                      f"is not available to this task")
            return []

        written: List[Dict[str, Any]] = []
        for table in tables[:3]:
            try:
                result = await tool({
                    "source": str(table.source),
                    "table": table.name,
                    "format": fmt,
                    "output_dir": str(out_dir),
                })
            except Exception as exc:  # noqa: BLE001
                self._log(logs, context.task_id,
                          f"table_convert raised: {type(exc).__name__}: {exc}")
                continue
            if not isinstance(result, dict) or result.get("error"):
                self._log(logs, context.task_id,
                          f"table_convert declined {table.name}: "
                          f"{(result or {}).get('error')}")
                continue
            written.append({"path": result["path"], "format": fmt,
                            "rows": result.get("rows", 0),
                            "table": table.name})
            self._log(logs, context.task_id,
                      f"Wrote the data as {fmt}: {result['path']}")
        return written

    async def _render_charts(self, context: ExecutionContext, tables: List[Table],
                             per_table: Dict[str, Dict[str, Any]],
                             combined_stats: Optional[Dict[str, Any]],
                             out_dir, logs: List[str],
                             grouped: Optional[GroupedAnswer] = None
                             ) -> List[ChartSpec]:
        """Draw the figures this dataset warrants, through the chart_renderer tool.

        Returns the specs that were actually drawn. A chart is a courtesy: when the
        tool was not granted, or drawing fails, the analysis is unaffected and the
        report simply has no figures.
        """
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "chart_renderer"), None)
        if tool is None:
            return []

        planned: List[ChartSpec] = []
        # The breakdown the question asked for is charted first: it is the answer,
        # not a profile of the data around it.
        if grouped is not None:
            arguments = grouped.chart_arguments()
            if arguments:
                planned.append(ChartSpec(
                    chart_type="bar", title=arguments["title"],
                    arguments=arguments,
                    caption=grouped.answer,
                    grounded_in=f"grouped_answer.sql",
                    table=grouped.group_column))
        if combined_stats:
            planned.extend(plan_charts("combined dataset", combined_stats,
                                       tables[0].data if tables else None))
        for table in tables:
            if len(planned) >= MAX_CHARTS_TOTAL:
                break
            planned.extend(plan_charts(table.name, per_table.get(table.name, {}),
                                       table.data))
        planned = planned[:MAX_CHARTS_TOTAL]
        if not planned:
            self._log(logs, context.task_id,
                      "No chart was warranted by the computed statistics")
            return []

        drawn: List[ChartSpec] = []
        for index, spec in enumerate(planned, start=1):
            arguments = dict(spec.arguments)
            arguments["filename"] = f"figure_{index}_{spec.chart_type}.png"
            arguments["output_dir"] = str(out_dir)
            try:
                result = await tool(arguments)
            except Exception as exc:
                self._log(logs, context.task_id,
                          f"chart_renderer raised on {spec.title}: "
                          f"{type(exc).__name__}: {exc}")
                continue
            if isinstance(result, dict) and not result.get("error") and result.get("path"):
                spec.path = str(result["path"])
                drawn.append(spec)
            else:
                detail = (result.get("error") if isinstance(result, dict)
                          else repr(result))
                self._log(logs, context.task_id,
                          f"chart_renderer declined {spec.title}: {detail}")

        if drawn:
            self._log(logs, context.task_id,
                      f"Drew {len(drawn)} figure(s): "
                      f"{', '.join(spec.title for spec in drawn)}")
        return drawn

    async def _narrate(self, dataset_label: str, question: str,
                       statistics: Dict[str, Any], findings: List[Dict[str, Any]],
                       logs: List[str], task_id: str
                       ) -> Tuple[Optional[NarrativePayload], Any, int]:
        stats_json = json.dumps(self._trim_statistics(statistics), ensure_ascii=False,
                                indent=1)[:_STATS_PROMPT_BUDGET]
        findings_json = json.dumps(
            [{"severity": f["severity"], "message": f["message"]} for f in findings],
            ensure_ascii=False, indent=1)[:4000]

        prompt = NARRATION_PROMPT.format(
            dataset=dataset_label, question=question or "(no specific question)",
            statistics=stats_json, findings=findings_json)

        payload = await self._ask(prompt)
        check = self.guard.verify(payload.all_text(), statistics)
        attempts = 1

        if not check.grounded and self.grounding_mode == "strict":
            self._log(logs, task_id,
                      f"Narrative contained unverified figures {check.unsupported[:6]}; "
                      "regenerating")
            try:
                payload2 = await self._ask(REGROUND_PROMPT.format(
                    unsupported=", ".join(sorted(set(check.unsupported))[:10]),
                    question=question or "(no specific question)",
                    statistics=stats_json, findings=findings_json))
                check2 = self.guard.verify(payload2.all_text(), statistics)
                attempts = 2
                if len(check2.unsupported) <= len(check.unsupported):
                    payload, check = payload2, check2
            except (VisionBackendError, ValueError) as exc:
                self._log(logs, task_id, f"Regeneration failed: {exc}")

        return payload, check, attempts

    async def _ask(self, prompt: str) -> NarrativePayload:
        raw = await self.text_client.generate(
            prompt, system=NARRATION_SYSTEM_PROMPT, json_format=True,
            num_ctx=settings.ANALYSIS_CONTEXT_WINDOW,
            max_tokens=settings.ANALYSIS_ANSWER_MAX_TOKENS,
        )
        return _parse_narrative(raw)

    # -------------------------------------------------------------------- main
    async def execute(self, context: ExecutionContext) -> TaskResult:
        start = time.time()
        logs: List[str] = []
        analysis_id = uuid4().hex[:12]

        paths, explicit_question = self._candidate_paths(context)
        if not paths:
            # A file the person uploaded for this run comes before any search. It
            # is the only candidate they actually chose, and on the dashboard it
            # is the only one they *can* choose: a browser has bytes to give, not
            # a path on the machine running the server.
            paths = self._uploaded_datasets(context, logs)
        if not paths:
            # "Analyse my sales data" names no path, and failing on that is a
            # failure to look. file_search finds the candidates; the agent still
            # refuses to choose between several, because analysing the wrong file
            # is a silent wrong answer where a refusal is merely an inconvenience.
            found = await self._search_for_datasets(context, logs)
            if len(found) == 1:
                paths = found
                self._log(logs, context.task_id,
                          f"No dataset was named; found exactly one candidate "
                          f"and used it: {found[0]}")
            elif len(found) > 1:
                listing = "\n".join(f"  - {path}" for path in found[:10])
                return self._fail(
                    context, start, logs,
                    f"No dataset was named, and {len(found)} could be the one "
                    f"meant. Name one in resolved_inputs['datasets']:\n{listing}",
                    "INPUT_ERROR", extra={"candidates": found})

        if not paths:
            return self._fail(
                context, start, logs,
                "No dataset was provided. Pass a file path in "
                "resolved_inputs['datasets'] (or 'file_path'), or name an existing file "
                "in the task description. Supported formats: "
                f"{', '.join(sorted(TABULAR_EXTENSIONS))}",
                "INPUT_ERROR")

        # A zip of spreadsheets is a thing people hand over. Opening it is
        # not analysis, but refusing to analyse because of it is not an answer.
        paths, unpacked = await expand_archives(paths, context,
                                                sorted(TABULAR_EXTENSIONS))
        for note in unpacked:
            self._log(logs, context.task_id, note)

        self._log(logs, context.task_id, f"Datasets to analyse: {paths}")

        tables: List[Table] = []
        failures: List[Dict[str, str]] = []
        for path in paths:
            try:
                # pandas holds the loop for the whole read; a big
                # spreadsheet is seconds, which is long enough for the
                # dashboard's socket to be declared dead.
                tables.extend(await asyncio.to_thread(
                    load_tables, path, self.limits))
            except TabularError as exc:
                failures.append({"path": path, "reason": exc.reason, "error": str(exc)})
                self._log(logs, context.task_id, f"Could not load {path}: {exc}")

        if not tables:
            detail = "; ".join(f"{f['path']}: {f['error']}" for f in failures)
            return self._fail(context, start, logs,
                              f"No dataset could be loaded. {detail}",
                              failures[0]["reason"] if failures else "UNREADABLE",
                              extra={"load_failures": failures})

        warnings: List[str] = [f"{f['path']}: {f['error']}" for f in failures]
        for table in tables:
            warnings.extend(f"{table.source} ({table.name}): {w}" for w in table.warnings)
            if table.coerced:
                self._log(logs, context.task_id,
                          f"{table.name}: recovered types for {list(table.coerced)}")
            self._log(logs, context.task_id,
                      f"Loaded {table.name}: {table.shape[0]} rows x "
                      f"{table.shape[1]} columns")

        question = (explicit_question or context.task_description or "").strip()

        per_table: Dict[str, Dict[str, Any]] = {}
        all_findings: List[Finding] = []
        for table in tables:
            statistics = analyze_dataframe(table.data)
            per_table[table.name] = statistics
            for finding in derive_findings(statistics):
                finding.evidence.setdefault("table", table.name)
                all_findings.append(finding)
        self._log(logs, context.task_id,
                  f"Computed statistics for {len(per_table)} table(s); "
                  f"{len(all_findings)} finding(s)")

        combined_stats: Optional[Dict[str, Any]] = None
        if len(tables) > 1:
            combined_df, combine_warnings = combine_tables(tables)
            warnings.extend(combine_warnings)
            if combined_df is not None:
                combined_stats = analyze_dataframe(combined_df)
                for finding in derive_findings(combined_stats):
                    finding.evidence.setdefault("table", "combined")
                    all_findings.append(finding)
                self._log(logs, context.task_id,
                          f"Combined {len(tables)} tables into "
                          f"{combined_df.shape[0]} rows")

        # The primary view for question answering: the combined frame when the tables
        # genuinely share a schema, otherwise the first table.
        primary_label = "combined dataset" if combined_stats else tables[0].name
        primary_stats = combined_stats or per_table[tables[0].name]

        direct = answer_directly(question, primary_stats) if question else None
        if direct is None and question and len(tables) > 1 and not combined_stats:
            # With separate schemas the question may target one specific table.
            for table in tables:
                candidate = answer_directly(question, per_table[table.name])
                if candidate is not None:
                    direct, primary_label = candidate, table.name
                    primary_stats = per_table[table.name]
                    break
        if direct is not None:
            self._log(logs, context.task_id,
                      f"Answered arithmetically from computed values: {direct.statistic}")

        # "average order value by region" is not the average order value. The
        # statistics profile has no per-group figures at all, and answer_directly
        # matches the same words and silently drops the grouping -- the right
        # statistic for the wrong question. SQL answers it exactly.
        arithmetic = await self._evaluate_expression(context, question, logs)
        grouped = await self._grouped_answer(context, question, tables,
                                             per_table, logs)
        if grouped is not None:
            warnings.extend(self._grouping_caveats(tables))

        findings_dicts = findings_to_dicts(all_findings)

        narrative: Optional[NarrativePayload] = None
        check = None
        attempts = 0
        if self.narration:
            try:
                narrative, check, attempts = await self._narrate(
                    primary_label, question, primary_stats, findings_dicts,
                    logs, context.task_id)
            except ValueError as exc:
                warnings.append(f"narration could not be parsed: {exc}")
                self._log(logs, context.task_id, f"Narration unparseable: {exc}")
            except Exception as exc:
                # Statistics do not need a model. Losing narration costs wording, not
                # results, so this degrades rather than fails -- and it catches every
                # exception, not just VisionBackendError, because a transport error
                # leaking from the HTTP stack must not discard work already finished.
                # (asyncio.CancelledError is a BaseException and still propagates.)
                warnings.append(f"narration unavailable: {exc}")
                self._log(logs, context.task_id,
                          f"Narration unavailable, returning computed results only: {exc}")
        else:
            self._log(logs, context.task_id, "Narration disabled; computed results only")

        narrative_dict: Optional[Dict[str, Any]] = None
        grounded = True
        if narrative is not None and check is not None:
            if not check.grounded and self.grounding_mode == "strict":
                grounded = False
                warnings.append(
                    "narrative discarded: it contained figures that were never computed "
                    f"({sorted(set(check.unsupported))[:6]}). The computed statistics "
                    "below are unaffected.")
                self._log(logs, context.task_id,
                          "Discarded ungrounded narrative; using computed results only")
                narrative = None
            else:
                if not check.grounded:
                    grounded = False
                    warnings.append(f"narrative figures unverified: "
                                    f"{sorted(set(check.unsupported))[:6]}")
                narrative_dict = {
                    "summary": narrative.summary,
                    "answer": narrative.answer,
                    "findings": narrative.findings,
                    "caveats": narrative.caveats,
                }

        answer_text = self._compose_answer(direct, narrative_dict, findings_dicts,
                                           tables, primary_stats, grouped,
                                           arithmetic)

        report = build_report(
            analysis_id, question,
            [t.describe() for t in tables], per_table, combined_stats,
            findings_dicts, narrative_dict, warnings,
            {"text": self.model_name if narrative_dict else "none"})

        artifacts: List[str] = []
        report_path = json_path = None
        out_dir = self.output_dir / analysis_id
        charts: List[ChartSpec] = []
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            warnings.append(f"could not create {out_dir}: {exc}")
        else:
            # Figures are drawn before the report is written, because their captions
            # belong in it. Every chart comes from a statistic already computed
            # above, so a figure can be traced back the way a number can.
            charts = await self._render_charts(context, tables, per_table,
                                               combined_stats, out_dir, logs,
                                               grouped)
            if grouped is not None:
                report = report.rstrip() + "\n\n" + _breakdown_block(grouped)
            block = chart_block(charts)
            if block:
                report = report.rstrip() + "\n\n" + block
                artifacts.extend(spec.path for spec in charts if spec.path)

        try:
            report_path = out_dir / "report.md"
            report_path.write_text(report, encoding="utf-8")
            json_path = out_dir / "result.json"
            write_json(json_path, json_safe({
                "analysis_id": analysis_id, "question": question,
                "datasets": [t.describe() for t in tables],
                "per_table_statistics": per_table,
                "combined_statistics": combined_stats,
                "findings": findings_dicts,
                "direct_answer": direct.to_dict() if direct else None,
                "grouped_answer": grouped.as_dict() if grouped else None,
                "narrative": narrative_dict,
                "warnings": warnings,
            }))
            artifacts.extend([str(report_path), str(json_path)])
            self._log(logs, context.task_id, f"Wrote report to {report_path}")
        except OSError as exc:
            warnings.append(f"could not write report files: {exc}")
            self._log(logs, context.task_id, f"Report write failed: {exc}")

        # "...and give me the cleaned data as a spreadsheet" is a request for a
        # file, not for prose about a file. It is a deterministic conversion of
        # a table this agent has already read, so it runs here rather than being
        # described to the person as something they should do themselves.
        data_files = await self._export_the_data(context, tables, out_dir, logs)
        artifacts.extend(f["path"] for f in data_files)

        contract = {
            "version": OUTPUT_CONTRACT_VERSION,
            "kind": "data_analysis",
            "producer": self.agent_id,
            "analysis_id": analysis_id,
            "question": question,
            "answer": answer_text,
            "datasets": [t.describe() for t in tables],
            "dataset_paths": [str(Path(t.source)) for t in tables],
            "primary_view": primary_label,
            "direct_answer": direct.to_dict() if direct else None,
            "grouped_answer": grouped.as_dict() if grouped else None,
            "arithmetic": arithmetic,
            "narrative": narrative_dict,
            "findings": findings_dicts,
            "per_table_statistics": per_table,
            "combined_statistics": combined_stats,
            "report_markdown": report,
            "report_path": str(report_path) if report_path else None,
            "figures": [spec.as_dict() for spec in charts if spec.path],
            "result_json_path": str(json_path) if json_path else None,
            "data_files": data_files,
            "exported_paths": [f["path"] for f in data_files],
            "grounded": grounded,
            "figures_verified": list(check.verified) if check else [],
            "figures_unsupported": list(check.unsupported) if check else [],
            "warnings": warnings,
            "models": {"text": self.model_name if narrative_dict else "none"},
        }

        confidence = _confidence(direct, narrative_dict, grounded, tables)
        self._log(logs, context.task_id,
                  f"Analysis complete in {time.time() - start:.1f}s "
                  f"(grounded={grounded}, narration_attempts={attempts})")

        return TaskResult(
            task_id=context.task_id,
            status="success",
            output=answer_text,
            artifacts=artifacts,
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name if narrative_dict else "none",
                "execution_logs": logs,
                "analysis_id": analysis_id,
                "datasets": [t.describe() for t in tables],
                "findings": findings_dicts,
                "direct_answer": direct.to_dict() if direct else None,
                "narrative": narrative_dict,
                "grounded": grounded,
                "grounding_mode": self.grounding_mode,
                "narration_attempts": attempts,
                "figures_verified": list(check.verified) if check else [],
                "figures_unsupported": list(check.unsupported) if check else [],
                "confidence": confidence,
                "report_path": str(report_path) if report_path else None,
                "figures": [spec.as_dict() for spec in charts if spec.path],
                "data_files": data_files,
                "load_failures": failures,
                "warnings": warnings,
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start,
            agent_id=self.agent_id,
        )

    # ------------------------------------------------------------------ output
    @staticmethod
    def _compose_answer(direct: Optional[DirectAnswer],
                        narrative: Optional[Dict[str, Any]],
                        findings: List[Dict[str, Any]],
                        tables: List[Table],
                        statistics: Dict[str, Any],
                        grouped: Optional[GroupedAnswer] = None,
                        arithmetic: Optional[Dict[str, Any]] = None) -> str:
        """Build the human-readable answer, preferring computed text over generated."""
        parts: List[str] = []
        # The grouped answer leads: when the question asked for a breakdown, the
        # overall figure is background, and putting it first would read as the
        # answer to a question nobody asked.
        if arithmetic is not None:
            parts.append(arithmetic["text"])
        if grouped is not None:
            parts.append(grouped.answer)
        if direct is not None:
            parts.append(direct.text)
        if narrative:
            if narrative.get("answer") and (direct is None
                                            or narrative["answer"] not in parts[0]):
                parts.append(narrative["answer"])
            if narrative.get("summary"):
                parts.append(narrative["summary"])

        if not parts:
            # No question answered and no narration: report the shape and the headline
            # findings, which are always available because they were computed.
            profile = statistics.get("profile") or {}
            parts.append(
                f"Analysed {len(tables)} table(s); the primary dataset has "
                f"{profile.get('rows')} rows and {profile.get('columns')} columns.")
            headline = [f["message"] for f in findings
                        if f["severity"] in ("warning", "notice")][:4]
            if headline:
                parts.append("Key findings:\n" + "\n".join(f"- {m}" for m in headline))
        return "\n\n".join(p for p in parts if p).strip()


def _breakdown_block(grouped: GroupedAnswer) -> str:
    """The per-group table, with the statement that produced it.

    The SQL is printed because a figure nobody can check is worth no more than a
    guess, and this is the one number in the report that was not computed from the
    profile above.
    """
    lines = [f"## Breakdown: {grouped.aggregate_word} of {grouped.value_column} "
             f"by {grouped.group_column}", ""]
    if grouped.rows:
        keys = list(grouped.rows[0])
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "|".join([" --- "] * len(keys)) + "|")
        for row in grouped.rows:
            lines.append("| " + " | ".join(
                str(_round_cell(row.get(key))) for key in keys) + " |")
        if grouped.truncated:
            lines.append("")
            lines.append(f"*Showing the first {len(grouped.rows)} groups.*")
    else:
        lines.append("The query returned no rows.")
    lines += ["", "Computed by:", "", "```sql", grouped.sql, "```", ""]
    return "\n".join(lines)


def _round_cell(value: Any) -> Any:
    return round(value, 4) if isinstance(value, float) else value


def _parse_narrative(raw: str) -> NarrativePayload:
    """Parse the narrator's JSON, tolerating the usual local-model deviations."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("empty narration response")

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                raise ValueError(f"narration was not valid JSON: {exc}") from exc
        elif text.lstrip().startswith("{") or '"summary"' in text:
            # Truncated JSON must not be shown to a reader as prose.
            salvaged = re.search(r'"(?:summary|answer)"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            if not salvaged:
                raise ValueError("narration was truncated with nothing recoverable")
            try:
                recovered = json.loads(f'"{salvaged.group(1)}"')
            except json.JSONDecodeError:
                recovered = salvaged.group(1)
            return NarrativePayload(summary=recovered)
        else:
            return NarrativePayload(summary=text)

    if isinstance(data, list):
        data = data[0] if data and isinstance(data[0], dict) else {"summary": str(data)}
    if not isinstance(data, dict):
        return NarrativePayload(summary=str(data))
    return NarrativePayload.model_validate(data)


def _confidence(direct: Optional[DirectAnswer], narrative: Optional[Dict[str, Any]],
                grounded: bool, tables: List[Table]) -> str:
    rows = sum(t.shape[0] for t in tables)
    if direct is not None:
        # An arithmetic answer is exact regardless of sample size; only the breadth of
        # the data it summarises is in question.
        return "high" if rows >= 30 else "medium"
    if not grounded:
        return "low"
    if narrative:
        return "medium" if rows >= 30 else "low"
    return "medium"
