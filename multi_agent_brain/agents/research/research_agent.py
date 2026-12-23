"""The research agent.

Finds information on the live web, reads the pages, and answers with citations that
have been mechanically verified against the text of the sources they point at.

Three things define it:

**Sources decide, the model words.** Same contract as the other agents here: the
deterministic part -- searching, fetching, ranking, retrieving passages -- produces the
evidence, and the model's only job is to write about what it was given. Anything it
writes that cannot be traced back to a quotation is removed or flagged before the user
sees it.

**It knows when it does not need the web.** A question about durable knowledge is
answered directly and labelled as unsourced. A question about anything current is
searched, because answering that from model weights produces a confident, plausible,
wrong answer -- the single worst output this agent could give.

**It degrades instead of failing.** No API key: it falls back to Wikipedia and the open
academic indexes, which need none. No Ollama: it returns ranked sources and their own
words. Failed verification: it returns the quotations rather than the prose. At every
step losing the model costs wording, not findings.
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
from ..base import BaseAgent
from ..vision.chunker import Chunk
from ..vision.retriever import HybridRetriever, RetrievalConfig
from .citations import (
    CitationReport, CitationVerifier, CitedAnswer, build_evidence_block,
    clean_answer_text, parse_cited_answer,
)
from .depth import DEFAULT_DEPTH, DepthProfile, normalize_depth, profile_for
from .netguard import registrable_host
from ..integrations import as_sources, gather_context
from .passages import build_passages, passages_by_source
from .planner import ResearchPlan, build_plan, merge_model_plan
from .prompts import (
    ANSWER_PROMPT, ANSWER_SYSTEM_PROMPT, LENGTH_INSTRUCTIONS, PLAN_PROMPT,
    TODAY_LINE,
    PLAN_SYSTEM_PROMPT, REGROUND_PROMPT, SYNTHESIS_PROMPT, SYNTHESIS_SYSTEM_PROMPT,
    UNSOURCED_PROMPT, UNSOURCED_SYSTEM_PROMPT,
)
from .providers import ProviderOutcome, academic_search, web_search
from .providers.fetch import fetch_pages
from .reporting import build_digest, build_report
from .sources import Source, credibility, dedupe_sources, filter_by_year, rank_sources

logger = logging.getLogger(__name__)

OUTPUT_CONTRACT_VERSION = "1.0"

#: Where a plan may state the depth.
_DEPTH_KEYS = ("depth", "research_depth", "mode", "effort", "thoroughness")

#: Where a plan may state the question.
_QUESTION_KEYS = ("question", "query", "topic", "task", "goal", "subject", "prompt")

#: "a quick search", "research this thoroughly"
_DEPTH_IN_TEXT = re.compile(
    r"\b(?:depth|mode|effort)\s*[:=]\s*(quick|standard|deep|fast|thorough|brief)\b"
    r"|\b(quick|brief|fast|thorough|exhaustive|comprehensive|in-depth|deep)\s+"
    r"(?:search|research|review|investigation|look)\b",
    re.IGNORECASE)

_YEAR_FROM = re.compile(r"\b(?:since|after|from)\s+(19\d{2}|20\d{2})\b", re.IGNORECASE)
_YEAR_TO = re.compile(r"\b(?:before|until|up to|through)\s+(19\d{2}|20\d{2})\b",
                      re.IGNORECASE)

_RECENCY_RE = re.compile(r"\b(latest|current|recent|newest|today|now)\b", re.IGNORECASE)


def _integration_sources(records: List[Dict[str, Any]]) -> List["Source"]:
    """MCP records as sources that are already fetched.

    The research pipeline cites what it has read. A record from GitHub or Jira
    is something read -- more directly than a web page, since it came from the
    system of record rather than from someone writing about it -- so it enters
    as a ``Source`` with ``content`` filled and ``fetch_status`` set, and is
    then chunked, retrieved and cited by exactly the same code as everything
    else. No second citation path, and so no second thing to get wrong.
    """
    built: List[Source] = []
    for record, described in zip(records, as_sources(records)):
        data = record.get("data") or {}
        text = _integration_text(record.get("server", ""), data)
        if not text.strip():
            continue
        built.append(Source(
            title=described["title"] or "Integration record",
            url=described["url"] or "",
            provider=f"MCP/{record.get('server')}",
            # Not "web": it was not searched for and was not fetched from the
            # open internet, and a report that says where a fact came from
            # should not call this a web page.
            source_type="integration",
            snippet=text[:400],
            content=text[:40_000],
            fetch_status="fetched",
            fetch_detail=f"read via {described['origin']}",
        ))
    return built


def _integration_text(server: str, data: Dict[str, Any]) -> str:
    """One record as prose a retriever can index.

    Each server's shape is turned into sentences rather than dumped as JSON: a
    passage reading ``{'stars': 190847}`` matches no question anybody asks,
    while "It has 190,847 stars" matches "how popular is it".
    """
    if server == "github" and data.get("text"):
        return str(data["text"])
    if server == "github" and data.get("full_name"):
        parts = [f"{data['full_name']} is a GitHub repository."]
        if data.get("description"):
            parts.append(str(data["description"]))
        if data.get("language"):
            parts.append(f"It is written mainly in {data['language']}.")
        if isinstance(data.get("languages"), dict) and data["languages"]:
            parts.append("Languages by share: " + ", ".join(
                f"{k} {v}" for k, v in data["languages"].items()) + ".")
        for label, key in (("stars", "stars"), ("forks", "forks"),
                           ("open issues", "open_issues")):
            if isinstance(data.get(key), int):
                parts.append(f"It has {data[key]:,} {label}.")
        if data.get("license"):
            parts.append(f"It is licensed under {data['license']}.")
        if data.get("topics"):
            parts.append("Topics: " + ", ".join(map(str, data["topics"])) + ".")
        for label, key in (("created", "created_at"), ("last pushed to",
                                                       "pushed_at")):
            if data.get(key):
                parts.append(f"It was {label} {data[key]}.")
        if data.get("archived"):
            parts.append("The repository is archived.")
        return " ".join(parts)

    if server == "jira" and data.get("key"):
        parts = [f"{data['key']}: {data.get('summary', '')}".strip(),
                 f"Status: {data.get('status', 'unknown')}.",
                 f"Type: {data.get('type', 'unknown')}.",
                 f"Assignee: {data.get('assignee', 'unassigned')}."]
        if data.get("description"):
            parts.append(str(data["description"]))
        for comment in (data.get("comments") or [])[:20]:
            if isinstance(comment, dict) and comment.get("body"):
                parts.append(f"Comment by {comment.get('author', 'someone')}: "
                             f"{comment['body']}")
        return "\n\n".join(p for p in parts if p)

    if server == "slack" and data.get("messages"):
        lines = [f"{m.get('author', 'someone')}: {m.get('text', '')}"
                 for m in data["messages"] if isinstance(m, dict)
                 and m.get("text")]
        return "\n".join(lines)

    if isinstance(data.get("body"), str):
        return data["body"]
    if isinstance(data.get("body"), (dict, list)):
        import json as _json
        return _json.dumps(data["body"], indent=2, default=str)[:40_000]

    # Anything whose shape is not known here still carries its own words.
    import json as _json
    return _json.dumps({k: v for k, v in data.items()
                        if k not in ("server", "action")},
                       indent=2, default=str)[:40_000]


class ResearchAgent(BaseAgent):
    """Web and academic research with verified citations."""

    agent_id = "research_agent"
    agent_name = "Research Agent"
    capabilities = [
        "web_research", "web_search", "online_search", "live_information",
        "current_events", "news_retrieval", "source_discovery", "citation",
        "literature_review", "academic_search", "fact_checking", "fact_extraction",
        "background_research", "competitive_research", "evidence_gathering",
    ]
    # No overlap with the other agents, by design: "summarization" belongs to the
    # writing and vision agents, "information_retrieval" to vision (documents on
    # disk), "data_analysis" to the analysis agent. Two agents claiming one
    # capability makes routing a coin toss.
    supported_tools: List[str] = ["web_search"]
    #: web_fetch reads a page search only summarised; current_datetime is what
    #: lets it judge whether a source is recent, which it could not do before.
    optional_tools: List[str] = ["web_fetch", "current_datetime",
                                 # Primary sources. Consulted only when the
                                 # question names one; see agents/integrations.
                                 "github", "jira", "slack", "http_api"]
    max_concurrency = 1

    def __init__(self,
                 text_client: Optional[OllamaClient] = None,
                 depth: Optional[str] = None,
                 grounding: Optional[str] = None,
                 output_dir: Optional[str] = None,
                 allow_network: Optional[bool] = None):
        self.default_depth = normalize_depth(
            depth if depth is not None else settings.RESEARCH_DEPTH, DEFAULT_DEPTH)
        self.text_client = text_client or OllamaClient(
            model=settings.RESEARCH_TEXT_MODEL,
            timeout=settings.RESEARCH_LLM_TIMEOUT,
            temperature=settings.RESEARCH_LLM_TEMPERATURE,
        )
        mode = (grounding or settings.RESEARCH_GROUNDING or "strict").lower()
        self.grounding_mode = mode if mode in ("strict", "warn", "off") else "strict"
        self.verifier = CitationVerifier(mode=self.grounding_mode)
        self.output_dir = Path(output_dir or settings.RESEARCH_OUTPUT_DIR)
        self.allow_network = (settings.RESEARCH_ALLOW_NETWORK
                              if allow_network is None else bool(allow_network))

    # ------------------------------------------------------------------- helpers
    @property
    def model_name(self) -> str:
        return getattr(self.text_client, "model", "unknown")

    def _log(self, logs: List[str], task_id: str, message: str) -> None:
        logs.append(message)
        logger.info("[RESEARCH_AGENT:%s] %s", task_id, message)

    def _resolve_depth(self, context: ExecutionContext) -> str:
        raw = context.resolved_inputs or {}
        for key in _DEPTH_KEYS:
            if raw.get(key) is not None:
                return normalize_depth(raw[key], self.default_depth)
        meta = context.metadata or {}
        for key in _DEPTH_KEYS:
            if meta.get(key) is not None:
                return normalize_depth(meta[key], self.default_depth)
        match = _DEPTH_IN_TEXT.search(context.task_description or "")
        if match:
            return normalize_depth(match.group(1) or match.group(2), self.default_depth)
        return self.default_depth

    @staticmethod
    def _question(context: ExecutionContext) -> str:
        """The question, from the plan's inputs or the task description."""
        raw = context.resolved_inputs or {}
        for key in _QUESTION_KEYS:
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        # An upstream agent's contract may carry the question forward.
        for value in raw.values():
            if not isinstance(value, dict):
                continue
            contract = value.get("output_contract")
            for candidate_dict in (contract if isinstance(contract, dict) else None,
                                   value):
                if not isinstance(candidate_dict, dict):
                    continue
                for key in ("question", "query", "topic"):
                    candidate = candidate_dict.get(key)
                    if isinstance(candidate, str) and candidate.strip():
                        return candidate.strip()

        return (context.task_description or context.user_goal or "").strip()

    @staticmethod
    def _year_window(text: str,
                     raw: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
        def as_year(value) -> Optional[int]:
            if value is None:
                return None
            match = re.search(r"(19\d{2}|20\d{2})", str(value))
            return int(match.group(1)) if match else None

        year_from = as_year(raw.get("year_from") or raw.get("date_from"))
        year_to = as_year(raw.get("year_to") or raw.get("date_to"))
        if year_from is None:
            match = _YEAR_FROM.search(text or "")
            year_from = int(match.group(1)) if match else None
        if year_to is None:
            match = _YEAR_TO.search(text or "")
            year_to = int(match.group(1)) if match else None
        return year_from, year_to

    async def _ask(self, prompt: str, system: str, *, max_tokens: int) -> str:
        return await self.text_client.generate(
            prompt, system=system, json_format=True,
            num_ctx=settings.RESEARCH_CONTEXT_WINDOW, max_tokens=max_tokens)

    # ------------------------------------------------------------------ searching
    async def _search(self, plan: ResearchPlan, profile: DepthProfile,
                      logs: List[str],
                      task_id: str) -> Tuple[List[Source], List[Dict], List[str]]:
        """Run every planned query against every enabled provider."""
        found: List[Source] = []
        errors: List[Dict[str, Any]] = []
        providers_used: List[str] = []
        per_query = max(4, profile.max_sources // 2)

        for query in plan.search_queries:
            outcomes: List[ProviderOutcome] = []

            if plan.include_academic:
                outcomes.extend(await academic_search(query, per_query))
            if plan.include_web:
                outcomes.append(await web_search(query, per_query))

            new_sources = 0
            for outcome in outcomes:
                found.extend(outcome.items)
                new_sources += len(outcome.items)
                errors.extend(outcome.errors)
                providers_used.extend(outcome.providers_used)

            self._log(logs, task_id, f"Searched {query!r}: {new_sources} result(s)")

            # Stop early once there is clearly enough to work with; each further query
            # costs several seconds and returns mostly duplicates.
            if len(dedupe_sources(found)) >= profile.max_sources * 2:
                self._log(logs, task_id,
                          "Enough candidates found; remaining queries skipped")
                break

        return found, errors, list(dict.fromkeys(providers_used))

    async def _read_pages(self, sources: List[Source], profile: DepthProfile,
                          logs: List[str], task_id: str) -> Dict[str, int]:
        """Download and read the most promising sources, in place.

        Only sources that need it are fetched: an OpenAlex record already carries its
        abstract, and re-downloading the publisher's paywall page for it would spend
        the budget to gain nothing.
        """
        wanted: List[Source] = []
        for source in sources:
            if len(wanted) >= profile.max_fetches:
                break
            if source.text_origin == "page":
                continue
            # An abstract is real source text; fetch past it only when it is thin.
            if source.text_origin == "abstract" and len(source.abstract) > 900:
                continue
            if source.pdf_url or source.url:
                wanted.append(source)

        if not wanted:
            return {"attempts": 0, "fetched": 0}

        targets = [s.pdf_url or s.url for s in wanted]
        self._log(logs, task_id, f"Reading {len(targets)} page(s)")
        pages = await fetch_pages(targets,
                                  concurrency=settings.RESEARCH_FETCH_CONCURRENCY,
                                  max_chars=settings.RESEARCH_MAX_PAGE_CHARS)

        fetched = 0
        for source in wanted:
            page = pages.get(source.pdf_url or source.url)
            if page is None:
                continue
            source.fetch_status = page.status
            source.fetch_detail = page.detail
            source.final_url = page.final_url or source.url
            if page.ok:
                source.content = page.text
                fetched += 1
                if page.title and source.title in ("", "Untitled"):
                    source.title = page.title
        self._log(logs, task_id, f"Read {fetched} of {len(targets)} page(s)")
        return {"attempts": len(targets), "fetched": fetched}

    async def _today(self, context: ExecutionContext) -> str:
        """Today's date, through the current_datetime tool. "" when unavailable.

        Never ``datetime.now()`` directly: the tool is what a plan can point at a
        different time zone, and an agent that reads the clock its own way is an
        agent whose answer cannot be reproduced by calling its tools.
        """
        tool = next((t for t in (context.available_tools or [])
                     if getattr(t, "tool_id", "") == "current_datetime"), None)
        if tool is None:
            return ""
        arguments: Dict[str, Any] = {}
        zone = (context.resolved_inputs or {}).get("timezone")
        if isinstance(zone, str) and zone.strip():
            arguments["timezone"] = zone.strip()
        try:
            result = await tool(arguments)
        except Exception as exc:  # noqa: BLE001 - a clock must not fail a search
            logger.warning("[RESEARCH_AGENT] current_datetime raised: %s", exc)
            return ""
        if isinstance(result, dict) and not result.get("error"):
            return str(result.get("date") or result.get("iso") or "")
        return ""

    # ------------------------------------------------------------------ answering
    async def _answer_question(self, question: str, passages: List[Chunk],
                               sources: List[Source], profile: DepthProfile,
                               length: str, budget: "_Budget",
                               logs: List[str], task_id: str,
                               today: str = "") -> Dict[str, Any]:
        """Answer one sub-question from the retrieved passages, then verify it."""
        evidence, offered = build_evidence_block(passages, sources,
                                                 max_chars=profile.evidence_budget)
        record: Dict[str, Any] = {
            "question": question,
            "answer": "",
            "citations": [],
            "verified_quotes": [],
            "grounded": False,
            "problems": [],
            "sources_offered": offered,
            "model_used": False,
            "attempts": 0,
        }

        if not evidence.strip():
            record["answer"] = ("No usable source text was retrieved for this "
                                "question, so nothing is stated here.")
            record["problems"] = ["no evidence was retrieved"]
            return record

        if not budget.can_spend():
            # Quotations only. Nothing was written by a model, so the digest is
            # grounded by construction -- there is nothing in it to invent.
            record["answer"] = build_digest(question, sources, passages)
            record["grounded"] = True
            record["problems"] = ["no model call was available at this depth"]
            return record

        prompt = ANSWER_PROMPT.format(
            question=question, evidence=evidence,
            today_line=TODAY_LINE.format(today=today) if today else "",
            length_instruction=LENGTH_INSTRUCTIONS.get(
                length, LENGTH_INSTRUCTIONS["detailed"]))

        payload: Optional[CitedAnswer] = None
        report: Optional[CitationReport] = None

        for attempt in range(2):
            if not budget.spend():
                break
            record["attempts"] = attempt + 1
            try:
                raw = await self._ask(prompt, ANSWER_SYSTEM_PROMPT,
                                      max_tokens=settings.RESEARCH_ANSWER_MAX_TOKENS)
                candidate = parse_cited_answer(raw)
            except VisionBackendError as exc:
                # The daemon is down or the model is missing: asking again, for this
                # sub-question or the next, will fail the same way.
                self._log(logs, task_id, f"The model could not answer: {exc}")
                record["problems"].append(f"the model failed: {exc}")
                budget.close(str(exc))
                break
            except ValueError as exc:
                self._log(logs, task_id, f"The model's reply was unusable: {exc}")
                record["problems"].append(f"the model returned nothing usable: {exc}")
                break
            except Exception as exc:  # noqa: BLE001 - the model is advisory
                self._log(logs, task_id, f"Unexpected model failure: {exc}")
                record["problems"].append(f"the model failed: {type(exc).__name__}")
                break

            budget.succeed()
            candidate_report = self.verifier.verify(candidate, passages, offered)
            record["model_used"] = True
            if payload is None or candidate_report.grounded:
                payload, report = candidate, candidate_report

            if candidate_report.grounded or self.grounding_mode != "strict":
                break

            self._log(logs, task_id,
                      f"Answer failed verification ({candidate_report.problem_summary});"
                      " asking once more")
            prompt = REGROUND_PROMPT.format(
                question=question, evidence=evidence,
                problem=candidate_report.problem_summary,
                specifics=_specifics(candidate_report))

        if payload is None or report is None:
            record["answer"] = build_digest(question, sources, passages)
            record["grounded"] = True
            record["problems"].append("the model produced nothing usable; "
                                      "source quotations are shown instead")
            return record

        text = clean_answer_text(payload.answer, payload.insufficient_evidence)
        record["citations"] = sorted(set(report.valid_citations))
        record["verified_quotes"] = report.verified_quotes
        record["problems"] = list(report.problems)
        record["grounded"] = report.grounded
        record["verification"] = report.as_dict()
        record["insufficient_evidence"] = payload.insufficient_evidence
        record["missing"] = payload.missing

        if report.grounded or self.grounding_mode == "warn":
            record["answer"] = text or build_digest(question, sources, passages)
        else:
            # Strict mode refuses to present prose whose citations did not check out.
            # The quotations that *did* verify are still real evidence, so they are
            # shown; the unverifiable wording is not.
            self._log(logs, task_id,
                      "Strict grounding: the model's wording was dropped")
            record["answer"] = (_quote_only_answer(report, sources)
                                or build_digest(question, sources, passages))
            record["dropped_model_text"] = text
        return record

    async def _answer_without_sources(self, question: str, budget: "_Budget",
                                      logs: List[str],
                                      task_id: str) -> Dict[str, Any]:
        """Answer from model knowledge, labelled plainly as having no sources."""
        record: Dict[str, Any] = {
            "question": question, "answer": "", "citations": [],
            "verified_quotes": [], "grounded": False, "problems": [],
            "sources_offered": [], "model_used": False, "attempts": 0,
            "unsourced": True,
        }
        if not budget.spend():
            record["answer"] = ("This question was judged answerable without live "
                                "sources, but no model call was available at this "
                                "depth, so nothing is stated.")
            record["problems"] = ["no model call available"]
            return record
        try:
            raw = await self._ask(UNSOURCED_PROMPT.format(question=question),
                                  UNSOURCED_SYSTEM_PROMPT,
                                  max_tokens=settings.RESEARCH_ANSWER_MAX_TOKENS)
            payload = parse_cited_answer(raw)
        except Exception as exc:  # noqa: BLE001
            self._log(logs, task_id, f"Unsourced answer failed: {exc}")
            budget.close(str(exc))
            record["problems"] = [f"the model failed: {type(exc).__name__}"]
            record["answer"] = ("No sources were searched and the model was "
                                "unavailable, so this question is unanswered.")
            return record

        budget.succeed()
        record["model_used"] = True
        record["attempts"] = 1
        answer = clean_answer_text(payload.answer, payload.insufficient_evidence)
        record["answer"] = (
            answer + "\n\n_This answer comes from the model's own knowledge. No "
                     "sources were searched and nothing in it has been verified "
                     "against one._")
        record["problems"] = ["answered without sources; nothing is verified"]
        return record

    # -------------------------------------------------------------------- execute
    async def execute(self, context: ExecutionContext) -> TaskResult:
        start = time.time()
        logs: List[str] = []
        warnings: List[str] = []
        limitations: List[str] = []

        depth = self._resolve_depth(context)
        profile = profile_for(depth)
        budget = _Budget(profile.max_model_calls)
        question = self._question(context)
        raw_inputs = context.resolved_inputs or {}
        length = str(raw_inputs.get("output_length")
                     or settings.RESEARCH_OUTPUT_LENGTH).strip().lower()

        self._log(logs, context.task_id,
                  f"Research at {depth} depth: {profile.describe()}")

        if not question:
            return self._failure(context, start, logs,
                                 "No research question was given. Supply one in the "
                                 "task description or as a 'question' input.",
                                 "no_question")

        # A question about "the latest" cannot be answered by a model with no clock:
        # it answers from its training data and calls that current, and it cannot
        # tell that a source dated two years ago is stale. The date is read through
        # the current_datetime tool when the question is time-sensitive.
        today = ""
        if _RECENCY_RE.search(question):
            today = await self._today(context)
            if today:
                self._log(logs, context.task_id,
                          f"Time-sensitive question; answering as of {today}")
            else:
                warnings.append("the question asks for current information but no "
                                "clock was available, so recency is judged only "
                                "from the sources' own dates")

        # -- what the question actually named --------------------------------------
        # A question about a repository, a Jira issue or a Slack channel has a
        # primary source, and searching the open web for it is strictly worse
        # than reading it. These lookups are driven by explicit references in
        # the text -- ``owner/repo``, ``ENG-412``, ``#channel`` -- so they cost
        # no model call and cannot invent a source that was never mentioned.
        integration_records, integration_notes = await gather_context(
            context, question, context.task_description or "",
            getattr(context, "user_goal", "") or "")
        for note in integration_notes:
            warnings.append(note)
            self._log(logs, context.task_id, f"Integration: {note}")
        if integration_records:
            self._log(logs, context.task_id,
                      f"Read {len(integration_records)} record(s) from "
                      + ", ".join(sorted({r["server"]
                                          for r in integration_records})))

        include_web = _as_bool(raw_inputs.get("include_web"), True)
        include_academic = _as_bool(raw_inputs.get("include_academic"),
                                    settings.RESEARCH_INCLUDE_ACADEMIC)
        plan = build_plan(question, profile, include_web=include_web,
                          include_academic=include_academic)

        forced = raw_inputs.get("require_sources")
        if forced is not None:
            plan.needs_live_information = _as_bool(forced, True)
            plan.live_reason = "the plan required sources explicitly"

        if not self.allow_network:
            plan.needs_live_information = False
            plan.live_reason = "network access is disabled for this agent"
            limitations.append("Network access is disabled, so no source was consulted.")

        # -- model-assisted planning, at deep depth only --------------------------
        if profile.model_planning and plan.needs_live_information and budget.spend():
            try:
                raw = await self._ask(
                    PLAN_PROMPT.format(question=question,
                                       max_subquestions=profile.max_subquestions,
                                       max_queries=profile.max_queries),
                    PLAN_SYSTEM_PROMPT, max_tokens=600)
                budget.succeed()
                plan = merge_model_plan(plan, raw, profile)
                self._log(logs, context.task_id, f"Planning: {plan.note}")
            except Exception as exc:  # noqa: BLE001
                budget.close(str(exc))
                warnings.append(f"model planning failed: {type(exc).__name__}")
                self._log(logs, context.task_id,
                          f"Model planning failed, derived plan stands: {exc}")

        # -- the no-sources path ---------------------------------------------------
        if not plan.needs_live_information:
            self._log(logs, context.task_id,
                      f"Answering without sources: {plan.live_reason}")
            answer_record = await self._answer_without_sources(
                question, budget, logs, context.task_id)
            limitations.append(f"No sources were searched: {plan.live_reason}.")
            return self._finish(context, start, logs, question, depth, profile, plan,
                                [], [answer_record], None, warnings, limitations,
                                budget, {"attempts": 0, "fetched": 0}, [], [],
                                today)

        # -- search ----------------------------------------------------------------
        found, provider_errors, providers_used = await self._search(
            plan, profile, logs, context.task_id)

        sources = dedupe_sources(found)
        # The primary sources go in front of the search results, already read.
        # They are the thing the question named; a blog post about the same
        # repository should not outrank the repository.
        primary = _integration_sources(integration_records)
        if primary:
            sources = primary + sources
            self._log(logs, context.task_id,
                      f"{len(primary)} primary source(s) from integrations, "
                      f"used ahead of search results")

        year_from, year_to = self._year_window(question, raw_inputs)
        if year_from or year_to:
            sources, dropped = filter_by_year(sources, year_from, year_to)
            if dropped:
                self._log(logs, context.task_id,
                          f"Date filter removed {len(dropped)} source(s) outside "
                          f"{year_from or 'any'}-{year_to or 'any'}")
                limitations.append(
                    f"{len(dropped)} source(s) were excluded by the "
                    f"{year_from or 'any'}-{year_to or 'any'} date filter. Undated "
                    "sources were kept.")

        sources = rank_sources(
            sources, question=question,
            prefer_recent=bool(_RECENCY_RE.search(question)),
            min_relevance=settings.RESEARCH_MIN_RELEVANCE)
        sources = sources[:profile.max_sources]
        self._log(logs, context.task_id,
                  f"{len(found)} result(s) -> {len(sources)} source(s) after "
                  "deduplication and ranking")

        if not sources:
            limitations.append("No sources were found for this question.")
            for error in provider_errors[:4]:
                limitations.append(f"{error.get('provider')}: {error.get('message')}")
            return self._finish(context, start, logs, question, depth, profile, plan,
                                [], [], None, warnings, limitations, budget,
                                {"attempts": 0, "fetched": 0}, provider_errors,
                                providers_used, today)

        # -- read the pages --------------------------------------------------------
        fetch_stats = await self._read_pages(sources, profile, logs, context.task_id)

        # -- build and retrieve passages -------------------------------------------
        passages = build_passages(sources)
        self._log(logs, context.task_id,
                  f"{len(passages)} passage(s) across "
                  f"{len(passages_by_source(passages))} source(s)")

        retriever = HybridRetriever(config=RetrievalConfig(top_k=profile.top_k))
        retriever.index(passages)

        # -- answer each sub-question ----------------------------------------------
        answers: List[Dict[str, Any]] = []
        for subquestion in plan.subquestions:
            retrieved = retriever.search(subquestion, top_k=profile.top_k)
            selected = [item.chunk for item in retrieved.results] or \
                passages[:profile.top_k]
            record = await self._answer_question(
                subquestion, selected, sources, profile, length, budget,
                logs, context.task_id, today)
            record["retrieval"] = {
                "dense_available": retrieved.dense_available,
                "term_coverage": round(retrieved.term_coverage, 3),
                "passages_used": len(selected),
            }
            answers.append(record)
            self._log(logs, context.task_id,
                      f"Answered {subquestion[:70]!r}: "
                      f"grounded={record['grounded']}, "
                      f"citations={record['citations']}")

        # -- summarise, when there is more than one answer and budget remains -------
        summary: Optional[str] = None
        if len(answers) > 1 and budget.can_spend():
            summary = await self._summarise(question, answers, budget,
                                            logs, context.task_id)
        elif len(answers) == 1:
            summary = answers[0].get("answer")

        limitations.extend(_limitations(sources, answers, provider_errors, fetch_stats))

        return self._finish(context, start, logs, question, depth, profile, plan,
                            sources, answers, summary, warnings, limitations, budget,
                            fetch_stats, provider_errors, providers_used, today)

    async def _summarise(self, question: str, answers: List[Dict[str, Any]],
                         budget: "_Budget", logs: List[str],
                         task_id: str) -> Optional[str]:
        """Write the executive summary from the verified answers only.

        The findings it is given are already verified, so the summary is checked
        against *them* rather than against the raw sources: a summary that introduces a
        figure none of the findings contained is the failure worth catching here.
        """
        findings = "\n\n".join(
            f"### {a['question']}\n{a['answer']}" for a in answers if a.get("answer"))
        if not findings.strip() or not budget.spend():
            return None
        try:
            raw = await self._ask(
                SYNTHESIS_PROMPT.format(question=question, findings=findings[:9000]),
                SYNTHESIS_SYSTEM_PROMPT,
                max_tokens=settings.RESEARCH_ANSWER_MAX_TOKENS)
            payload = parse_cited_answer(raw)
            budget.succeed()
        except Exception as exc:  # noqa: BLE001
            budget.close(str(exc))
            self._log(logs, task_id, f"Summary failed, findings stand: {exc}")
            return None

        summary_passages = [
            Chunk(chunk_id=f"finding-{index}", ordinal=index,
                  text=answer.get("answer", ""), pages=[index + 1],
                  source_file="verified findings")
            for index, answer in enumerate(answers)]
        report = self.verifier.verify(
            payload, summary_passages, list(range(1, len(answers) + 1)))
        text = clean_answer_text(payload.answer, payload.insufficient_evidence)

        if not report.unsupported_figures or self.grounding_mode != "strict":
            return text or None
        self._log(logs, task_id,
                  "The summary introduced figures the findings did not contain; "
                  "it was dropped")
        return None

    # ------------------------------------------------------------------- assembly
    def _finish(self, context: ExecutionContext, start: float, logs: List[str],
                question: str, depth: str, profile: DepthProfile, plan: ResearchPlan,
                sources: List[Source], answers: List[Dict[str, Any]],
                summary: Optional[str], warnings: List[str], limitations: List[str],
                budget: "_Budget", fetch_stats: Dict[str, int],
                provider_errors: List[Dict[str, Any]],
                providers_used: List[str], today: str = "") -> TaskResult:

        research_id = uuid.uuid4().hex[:12]
        verification = _verification_summary(answers)
        metrics = {
            "sources": len(sources),
            "queries": len(plan.search_queries),
            "fetch_attempts": fetch_stats.get("attempts", 0),
            "pages_fetched": fetch_stats.get("fetched", 0),
            "model_calls": budget.succeeded,
            "model_calls_attempted": budget.spent,
            "providers_used": providers_used,
            "elapsed_seconds": round(time.time() - start, 2),
        }
        models = {"text_model": self.model_name if budget.succeeded else None}
        if budget.closed_reason:
            warnings.append(f"the model became unavailable and was not used again: "
                            f"{budget.closed_reason}")
            limitations = list(limitations) + [
                "The language model was unavailable, so the findings below are "
                "verbatim source extracts rather than written prose."]

        report_markdown = build_report(
            research_id=research_id, question=question, plan=plan.as_dict(),
            sources=sources, answers=answers, summary=summary,
            verification=verification, limitations=limitations, warnings=warnings,
            depth=depth, models=models, metrics=metrics)

        artifacts: List[str] = []
        try:
            out_dir = self.output_dir / research_id
            out_dir.mkdir(parents=True, exist_ok=True)
            report_path = out_dir / "report.md"
            report_path.write_text(report_markdown, encoding="utf-8")
            artifacts.append(str(report_path))

            result_path = out_dir / "result.json"
            result_path.write_text(json.dumps({
                "research_id": research_id, "question": question, "depth": depth,
                "plan": plan.as_dict(),
                "sources": [{**source.model_dump(exclude={"content"}),
                             "content_chars": len(source.content),
                             "credibility": credibility(source)}
                            for source in sources],
                "answers": answers, "summary": summary,
                "verification": verification, "metrics": metrics,
                "provider_errors": provider_errors,
            }, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
            artifacts.append(str(result_path))
        except OSError as exc:
            warnings.append(f"could not write the report: {exc}")

        answer_text = _compose_output(summary, answers, sources, limitations)
        grounded = bool(answers) and all(a.get("grounded") for a in answers)
        confidence = _confidence(sources, answers, verification, grounded)

        contract = {
            "version": OUTPUT_CONTRACT_VERSION,
            "kind": "research",
            "producer": self.agent_id,
            "research_id": research_id,
            "question": question,
            "answer": answer_text,
            "summary": summary,
            "depth": depth,
            "depth_detail": profile.describe(),
            # The date the answer was judged current against. Empty when the
            # question was not time-sensitive, so a reader can tell the difference
            # between "checked today" and "recency never came into it".
            "as_of": today,
            "plan": plan.as_dict(),
            "needs_live_information": plan.needs_live_information,
            "answers": answers,
            "sources": [
                {"number": index, "title": source.title,
                 "url": source.final_url or source.url, "provider": source.provider,
                 "source_type": source.source_type, "published": source.published,
                 "doi": source.doi, "authors": source.authors,
                 "evidence_origin": source.text_origin,
                 "credibility": credibility(source)}
                for index, source in enumerate(sources, start=1)
            ],
            "citations": sorted({c for a in answers for c in a.get("citations", [])}),
            "verification": verification,
            "grounded": grounded,
            "confidence": confidence,
            "report_markdown": report_markdown,
            "report_path": artifacts[0] if artifacts else None,
            "result_json_path": artifacts[1] if len(artifacts) > 1 else None,
            "model": self.model_name if budget.succeeded else "none",
            "model_calls": budget.succeeded,
            "providers_used": providers_used,
            "provider_errors": provider_errors,
            "limitations": limitations,
            "warnings": warnings,
            "metrics": metrics,
        }

        self._log(logs, context.task_id,
                  f"Done in {metrics['elapsed_seconds']}s "
                  f"({len(sources)} source(s), {budget.succeeded} model call(s), "
                  f"grounded={grounded}, confidence={confidence})")

        return TaskResult(
            task_id=context.task_id, status="success", output=answer_text,
            artifacts=artifacts,
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name if budget.succeeded else "none",
                "execution_logs": logs,
                "research_id": research_id,
                "depth": depth,
                "model_calls": budget.succeeded,
                "sources": contract["sources"],
                "citations": contract["citations"],
                "verification": verification,
                "grounded": grounded,
                "confidence": confidence,
                "needs_live_information": plan.needs_live_information,
                "providers_used": providers_used,
                "provider_errors": provider_errors,
                "limitations": limitations,
                "warnings": warnings,
                "metrics": metrics,
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start, agent_id=self.agent_id)

    def _failure(self, context: ExecutionContext, start: float, logs: List[str],
                 message: str, error_type: str) -> TaskResult:
        self._log(logs, context.task_id, message)
        return TaskResult(
            task_id=context.task_id, status="failure", output=message,
            metadata={"agent_id": self.agent_id, "execution_logs": logs,
                      "error_type": error_type},
            error=message, execution_time=time.time() - start,
            agent_id=self.agent_id)


# --------------------------------------------------------------------- free helpers

class _Budget:
    """The run's model-call allowance.

    One object, passed everywhere, so planning, answering, re-grounding and
    summarising draw on the same allowance. Separate per-stage limits would let a
    four-sub-question run make twelve calls at a depth advertised as costing three.

    It also closes itself when the model turns out to be unreachable. Without that,
    a stopped Ollama daemon costs a connection attempt and a timeout for every
    sub-question in the plan, and the run reports three model calls having produced
    nothing -- slow, and a misleading number in the contract.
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
        """Stop spending: the model is not going to answer this run."""
        if self.closed_reason is None:
            self.closed_reason = reason


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _specifics(report: CitationReport) -> str:
    """Name the exact failures, so the retry has something to act on."""
    lines: List[str] = []
    if report.invalid_citations:
        lines.append(f"- These source numbers do not exist: "
                     f"{sorted(set(report.invalid_citations))}.")
    for quote in report.unverified_quotes[:4]:
        lines.append(f'- This quote is not in any source: "{quote["text"][:160]}".')
    if report.unsupported_figures:
        lines.append(f"- These figures appear in no source at all: "
                     f"{sorted(set(report.unsupported_figures))[:8]}. Remove them.")
    if report.unquoted_figures:
        lines.append(f"- These figures are in the sources but you did not quote them: "
                     f"{sorted(set(report.unquoted_figures))[:8]}. Add a quote giving "
                     "the exact sentence each was read from.")
    if report.irrelevant_citations:
        lines.append(f"- These sources do not discuss your answer: "
                     f"{sorted(set(report.irrelevant_citations))}.")
    return "\n".join(lines)


def _quote_only_answer(report: CitationReport, sources: Sequence[Source]) -> str:
    """What survives when the prose is rejected: the quotations that verified."""
    if not report.verified_quotes:
        return ""
    lines = ["The model's wording could not be verified against the sources, so only "
             "the quotations that did verify are shown:"]
    for quote in report.verified_quotes[:8]:
        number = quote.get("actually_in") or quote.get("source")
        label = ""
        if isinstance(number, int) and 1 <= number <= len(sources):
            label = f" - [{number}] {sources[number - 1].title[:70]}"
        lines.append(f'  "{quote["text"].strip()}"{label}')
    return "\n".join(lines)


def _verification_summary(answers: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    checked = verified = misattributed = 0
    invalid: List[int] = []
    unsupported: List[str] = []
    unquoted: List[str] = []
    for answer in answers:
        detail = answer.get("verification") or {}
        verified_quotes = detail.get("verified_quotes",
                                     answer.get("verified_quotes", []))
        unverified = detail.get("unverified_quotes", [])
        verified += len(verified_quotes)
        checked += len(verified_quotes) + len(unverified)
        invalid.extend(detail.get("invalid_citations", []))
        unsupported.extend(detail.get("unsupported_figures", []))
        unquoted.extend(detail.get("unquoted_figures", []))
        misattributed += len(detail.get("misattributed_quotes", []))
    return {
        "quotes_checked": checked,
        "quotes_verified": verified,
        "quotes_misattributed": misattributed,
        "citations_valid": len({c for a in answers for c in a.get("citations", [])}),
        "citations_invalid": sorted(set(invalid)),
        "figures_unsupported": sorted(set(unsupported)),
        "figures_unquoted": sorted(set(unquoted)),
        "all_answers_grounded": bool(answers) and all(a.get("grounded")
                                                      for a in answers),
    }


def _limitations(sources: Sequence[Source], answers: Sequence[Dict[str, Any]],
                 provider_errors: Sequence[Dict[str, Any]],
                 fetch_stats: Dict[str, int]) -> List[str]:
    out: List[str] = []

    if len(sources) < 3:
        out.append(f"Only {len(sources)} source(s) were found; treat the findings as "
                   "preliminary.")

    hosts = {registrable_host(s.final_url or s.url) for s in sources}
    hosts.discard("")
    if sources and len(hosts) == 1:
        out.append(f"Every source comes from {next(iter(hosts))}; nothing here is "
                   "independently corroborated.")

    snippet_only = sum(1 for s in sources if s.text_origin == "snippet")
    if snippet_only and snippet_only >= len(sources) / 2:
        out.append(f"{snippet_only} of {len(sources)} sources are known only by their "
                   "search snippet; those pages were not read.")

    preprints = sum(1 for s in sources if s.source_type == "preprint")
    if preprints:
        out.append(f"{preprints} source(s) are preprints and have not been peer "
                   "reviewed.")

    undated = sum(1 for s in sources if s.year is None)
    if undated and sources and undated >= len(sources) / 2:
        out.append(f"{undated} of {len(sources)} sources carry no publication date, so "
                   "their currency could not be checked.")

    failed = fetch_stats.get("attempts", 0) - fetch_stats.get("fetched", 0)
    if failed > 0:
        out.append(f"{failed} page(s) could not be read; their sources rest on "
                   "abstracts or snippets.")

    ungrounded = [a for a in answers if not a.get("grounded")]
    if ungrounded:
        out.append(f"{len(ungrounded)} of {len(answers)} answers did not pass citation "
                   "checking; see the Verification section.")

    seen_codes = set()
    for error in provider_errors:
        code = error.get("code")
        if code in ("not_configured", None) or code in seen_codes:
            continue
        seen_codes.add(code)
        out.append(f"{error.get('provider')}: {error.get('message')}")

    return out


def _compose_output(summary: Optional[str], answers: Sequence[Dict[str, Any]],
                    sources: Sequence[Source],
                    limitations: Sequence[str]) -> str:
    """The task output: the answer, then the references its citations point at."""
    parts: List[str] = []

    if summary and summary.strip():
        parts.append(summary.strip())
    elif answers:
        for answer in answers:
            body = (answer.get("answer") or "").strip()
            if not body:
                continue
            parts.append(f"**{answer['question']}**\n{body}"
                         if len(answers) > 1 else body)
    else:
        parts.append("No answer could be produced for this question.")

    cited = sorted({c for a in answers for c in a.get("citations", [])})
    if cited and sources:
        references = ["Sources:"]
        for number in cited:
            if 1 <= number <= len(sources):
                source = sources[number - 1]
                url = source.final_url or source.url
                references.append(f"  [{number}] {source.title.strip() or 'Untitled'}"
                                  + (f" - {url}" if url else ""))
        parts.append("\n".join(references))

    if limitations:
        parts.append("Limitations: " + " ".join(limitations[:3]))

    return "\n\n".join(parts).strip()


def _confidence(sources: Sequence[Source], answers: Sequence[Dict[str, Any]],
                verification: Dict[str, Any], grounded: bool) -> str:
    """Confidence in the *evidence*, never in how well the answer reads."""
    if not answers:
        return "low"
    if any(a.get("unsourced") for a in answers):
        return "low"
    if not sources or not grounded:
        return "low"
    if verification.get("figures_unsupported") or verification.get("citations_invalid"):
        return "low"

    hosts = {registrable_host(s.final_url or s.url) for s in sources}
    hosts.discard("")
    read = sum(1 for s in sources if s.text_origin == "page")
    strong = sum(1 for s in sources if credibility(s)["score"] >= 0.7)

    if len(hosts) >= 3 and read >= 2 and strong >= 2 and verification["quotes_verified"]:
        return "high"
    if len(hosts) >= 2 and verification["quotes_verified"]:
        return "medium"
    return "low"
