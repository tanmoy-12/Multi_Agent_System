"""The reasoning agent.

Deterministic engines answer the question; the model only explains the answer. Three
effort modes (low, medium, high) decide how much explaining and self-checking happens,
and therefore how much load the agent puts on the shared local model server. Low makes
no model calls at all, which is what makes it safe to run beside the other agents.

The agent never fails because the model is unavailable: losing the narration costs
wording, not results.
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...config import settings
from ...llm.ollama_client import OllamaClient, VisionBackendError
from ...models.execution_plan import TaskResult
from ...scheduler.execution_context import ExecutionContext
from ..base import BaseAgent
from .effort import DEFAULT_EFFORT, EffortProfile, normalize_effort, profile_for
from .executor import execute_plan
from .interpreter import interpret
from .planner import build_plan
from .prompts import (
    CRITIQUE_PROMPT, NARRATION_PROMPT, NARRATION_SYSTEM_PROMPT, REGROUND_PROMPT,
)
from .schemas import Plan, SubtaskResult
from .verifier import ClaimGuard, NumericGuard, verify_results

logger = logging.getLogger(__name__)

OUTPUT_CONTRACT_VERSION = "1.0"

#: Characters of computed results to show the model. Beyond this the prompt crowds out
#: the question itself on an 8k context.
_COMPUTED_BUDGET = 5000

#: Where a plan may state the effort mode.
_EFFORT_KEYS = ("effort", "reasoning_effort", "mode", "reasoning_mode", "depth")

#: "think harder", "use high effort", "reason deeply"
_EFFORT_IN_TEXT = re.compile(
    r"\b(?:effort|reasoning|think|reason|analysis)\s*[:=]?\s*"
    r"(low|medium|high|minimal|quick|fast|deep|thorough|careful|rigorous|exhaustive)\b"
    r"|\b(low|medium|high|deep|thorough|exhaustive)\s+(?:effort|reasoning|mode|analysis)\b",
    re.IGNORECASE)


class ReasoningAgent(BaseAgent):
    """Deterministic reasoning with an advisory model and three effort modes."""

    agent_id = "reasoning_agent"
    agent_name = "Reasoning Agent"
    capabilities = [
        "reasoning", "logical_reasoning", "deduction", "inference", "entailment",
        "consistency_checking", "symbolic_math", "mathematical_reasoning", "arithmetic",
        "equation_solving", "calculus", "constraint_solving", "graph_reasoning",
        "verification", "explanation", "analysis",
    ]
    supported_tools: List[str] = []
    #: Not calculator: this agent already carries its own SymPy numeric engine,
    #: and declaring a second route to the same arithmetic only invites the
    #: selector to route on a capability that is already there.
    optional_tools: List[str] = ["current_datetime"]
    max_concurrency = 1

    def __init__(self,
                 text_client: Optional[OllamaClient] = None,
                 effort: Optional[str] = None,
                 grounding: Optional[str] = None,
                 engine_timeout: Optional[float] = None,
                 output_dir: Optional[str] = None):
        self.default_effort = normalize_effort(
            effort if effort is not None else settings.REASONING_EFFORT, DEFAULT_EFFORT)
        self.text_client = text_client or OllamaClient(
            model=settings.REASONING_TEXT_MODEL,
            timeout=settings.REASONING_MAX_SECONDS,
            temperature=settings.REASONING_LLM_TEMPERATURE,
        )
        mode = (grounding or settings.REASONING_GROUNDING or "strict").lower()
        self.grounding_mode = mode if mode in ("strict", "warn", "off") else "strict"
        self.guard = NumericGuard(mode=self.grounding_mode)
        self.claim_guard = ClaimGuard(mode=self.grounding_mode)
        self.engine_timeout = (engine_timeout if engine_timeout is not None
                               else settings.REASONING_ENGINE_TIMEOUT)
        self.output_dir = Path(output_dir or settings.REASONING_OUTPUT_DIR)

    # ------------------------------------------------------------------ helpers
    @property
    def model_name(self) -> str:
        return getattr(self.text_client, "model", "unknown")

    def _log(self, logs: List[str], task_id: str, message: str) -> None:
        logs.append(message)
        logger.info("[REASONING_AGENT:%s] %s", task_id, message)

    def _resolve_effort(self, context: ExecutionContext) -> str:
        """Effort from the plan's inputs, its metadata, or the task wording."""
        raw = context.resolved_inputs or {}
        for key in _EFFORT_KEYS:
            if raw.get(key) is not None:
                return normalize_effort(raw[key], self.default_effort)
        meta = context.metadata or {}
        for key in _EFFORT_KEYS:
            if meta.get(key) is not None:
                return normalize_effort(meta[key], self.default_effort)
        match = _EFFORT_IN_TEXT.search(context.task_description or "")
        if match:
            return normalize_effort(match.group(1) or match.group(2),
                                    self.default_effort)
        return self.default_effort

    @staticmethod
    def _question_and_context(context: ExecutionContext) -> Tuple[str, Dict[str, Any]]:
        raw = context.resolved_inputs or {}
        question = ""
        for key in ("question", "query", "task", "problem", "goal"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                question = value.strip()
                break
        if not question:
            question = (context.task_description or "").strip()

        payload: Dict[str, Any] = {}
        # Structured reasoning inputs a plan may supply directly.
        for key in ("expression", "expected", "left", "right", "lhs", "rhs", "symbol",
                    "order", "variables", "premises", "conclusion", "claims", "smt2",
                    "constraints", "edges", "nodes", "directed", "source", "target",
                    "operation", "weight_attr", "top_k", "values", "x", "y"):
            if raw.get(key) is not None:
                payload[key] = raw[key]
        nested = raw.get("context")
        if isinstance(nested, dict):
            for key, value in nested.items():
                payload.setdefault(key, value)
        return question, payload

    def _fail(self, context: ExecutionContext, start: float, logs: List[str],
              message: str, error_type: str,
              extra: Optional[Dict[str, Any]] = None) -> TaskResult:
        logger.error("[REASONING_AGENT:%s] FAILED (%s): %s",
                     context.task_id, error_type, message)
        metadata: Dict[str, Any] = {
            "agent_id": self.agent_id, "model": self.model_name,
            "error_type": error_type, "execution_logs": logs,
            "output_contract": None,
        }
        metadata.update(extra or {})
        return TaskResult(
            task_id=context.task_id, status="failed", output=None, artifacts=[],
            metadata=metadata, execution_time=time.time() - start,
            agent_id=self.agent_id, error=message)

    # ---------------------------------------------------------------- narration
    @staticmethod
    def _trim(payload: Any) -> str:
        text = json.dumps(payload, indent=1, default=str, ensure_ascii=False)
        if len(text) <= _COMPUTED_BUDGET:
            return text
        return text[:_COMPUTED_BUDGET] + "\n... (truncated; figures above are complete)"

    async def _ask(self, prompt: str, profile: EffortProfile) -> str:
        return await self.text_client.generate(
            prompt, system=NARRATION_SYSTEM_PROMPT, json_format=True,
            num_ctx=settings.REASONING_CONTEXT_WINDOW,
            max_tokens=profile.answer_tokens)

    async def _narrate(self, question: str, computed: Dict[str, Any],
                       verification: Dict[str, Any], profile: EffortProfile,
                       logs: List[str], task_id: str,
                       ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], int]:
        """Explain the computed result, rejecting any narration that invents a figure."""
        calls = 0
        prompt = NARRATION_PROMPT.format(
            question=question, computed=self._trim(computed),
            verification=self._trim(verification))
        raw = await self._ask(prompt, profile)
        calls += 1
        payload = _parse_json(raw)
        if not _has_answer(payload):
            # An empty or unparseable reply says nothing, so both guards pass
            # trivially. Reporting that as a grounded narration would claim a verified
            # explanation exists when none does.
            return None, {"grounded": False, "verified": [], "unsupported": [],
                          "contradictions": [],
                          "problem": "the model returned no usable answer"}, calls
        check = self._inspect(payload, computed)

        if not check["grounded"] and calls < profile.max_model_calls:
            self._log(logs, task_id,
                      f"Narration not grounded ({check['problem']}); "
                      "asking again from the computed values")
            retry = await self._ask(REGROUND_PROMPT.format(
                question=question, unsupported=check["problem"],
                computed=self._trim(computed)), profile)
            calls += 1
            retry_payload = _parse_json(retry)
            if not _has_answer(retry_payload):
                return None, {"grounded": False, "verified": [], "unsupported": [],
                              "contradictions": [],
                              "problem": "the correction returned no usable answer"}, calls
            retry_check = self._inspect(retry_payload, computed)
            if retry_check["grounded"]:
                return retry_payload, retry_check, calls
            return None, retry_check, calls

        if not check["grounded"]:
            return None, check, calls
        return payload, check, calls

    def _inspect(self, payload: Optional[Dict[str, Any]],
                 computed: Dict[str, Any]) -> Dict[str, Any]:
        """Both guards: invented figures and contradicted verdicts.

        A logical answer may carry no figures at all, so the numeric guard alone let
        through prose that asserted the opposite of what the solver found.
        """
        text = _all_text(payload)
        numeric = self.guard.check(text, computed)
        claims = self.claim_guard.check(text, computed)
        problems: List[str] = []
        if numeric["unsupported"]:
            problems.append("figures never computed: "
                            + ", ".join(numeric["unsupported"][:8]))
        for item in claims["contradictions"]:
            problems.append(f"wrote {item['written']!r} but the engine computed "
                            f"{item['computed']!r}")
        return {
            "grounded": bool(numeric["grounded"] and claims["grounded"]),
            "verified": numeric["verified"],
            "unsupported": numeric["unsupported"],
            "contradictions": claims["contradictions"],
            "problem": "; ".join(problems) or "none",
        }

    async def _critique(self, question: str, computed: Dict[str, Any], draft: str,
                        profile: EffortProfile, logs: List[str], task_id: str
                        ) -> Dict[str, Any]:
        """High effort only: let the model attack the draft, then re-test its claims."""
        raw = await self.text_client.generate(
            CRITIQUE_PROMPT.format(question=question, computed=self._trim(computed),
                                   draft=draft),
            system=NARRATION_SYSTEM_PROMPT, json_format=True,
            num_ctx=settings.REASONING_CONTEXT_WINDOW,
            max_tokens=profile.answer_tokens)
        payload = _parse_json(raw)
        objections = payload.get("objections")
        if not isinstance(objections, list):
            objections = []

        kept: List[Dict[str, Any]] = []
        for item in objections[:3]:
            if not isinstance(item, dict):
                continue
            entry = {"claim": str(item.get("claim", ""))[:300],
                     "problem": str(item.get("problem", ""))[:300],
                     "rechecked": None}
            expression = str(item.get("recheck") or "").strip()
            if expression:
                # An objection that names an expression is settled by the engine, not
                # by the model: its own arithmetic is never trusted.
                from .engines.math_engine import evaluate
                try:
                    entry["rechecked"] = evaluate(expression)
                except Exception as exc:  # noqa: BLE001
                    entry["rechecked"] = {"error": f"could not re-test: {exc}"}
            kept.append(entry)

        self._log(logs, task_id,
                  f"Self-critique returned {len(kept)} objection(s), "
                  f"verdict={payload.get('verdict', 'unknown')}")
        return {"verdict": str(payload.get("verdict", "unknown")), "objections": kept}

    # ------------------------------------------------------------------ execute
    async def execute(self, context: ExecutionContext) -> TaskResult:
        start = time.time()
        logs: List[str] = []
        warnings: List[str] = []

        effort = self._resolve_effort(context)
        profile = profile_for(effort)
        self._log(logs, context.task_id, f"Effort {profile.describe()}")

        question, payload = self._question_and_context(context)
        if not question:
            return self._fail(context, start, logs,
                              "No question was given. Pass one in "
                              "resolved_inputs['question'] or in the task description.",
                              "INPUT_ERROR", {"effort": effort})

        interp = interpret(str(payload.get("task_type", "auto")), question, payload)
        self._log(logs, context.task_id,
                  f"Interpreted as {interp.intents or ['general.reason']}")
        if interp.ambiguities:
            warnings.extend(interp.ambiguities)

        plan: Plan = build_plan(interp, question, payload, profile)
        self._log(logs, context.task_id,
                  f"Planned {len(plan.subtasks)} subtask(s): "
                  f"{[s.capability for s in plan.subtasks]}")

        results: Dict[str, SubtaskResult] = await execute_plan(
            plan.subtasks, self.engine_timeout)
        report = verify_results(plan, results)

        computed = {
            sid: result.output for sid, result in results.items()
            if result.status == "ok"
        }
        failures = {sid: result.error for sid, result in results.items()
                    if result.status != "ok" and result.error}
        if failures:
            warnings.extend(f"{sid}: {err}" for sid, err in failures.items())

        verification_summary = {
            "verified": report.passed,
            "confidence": report.confidence,
            "checks": [c.model_dump() for c in report.checks],
            "issues": report.issues,
            "limitations": report.limitations,
        }
        self._log(logs, context.task_id,
                  f"Verification passed={report.passed} "
                  f"confidence={report.confidence} issues={len(report.issues)}")

        # ------------------------------------------------------------ narration
        narrative: Optional[Dict[str, Any]] = None
        grounding: Dict[str, Any] = {"grounded": True, "verified": [], "unsupported": [],
                                     "contradictions": [], "problem": "none"}
        model_calls = 0
        critique: Optional[Dict[str, Any]] = None

        if profile.narrate and computed:
            try:
                narrative, grounding, model_calls = await self._narrate(
                    question, computed, verification_summary, profile, logs,
                    context.task_id)
                if narrative is None:
                    warnings.append(
                        f"narration was rejected: {grounding.get('problem')}")
                    self._log(logs, context.task_id,
                              "Narration rejected; returning the computed answer only")
            except Exception as exc:  # noqa: BLE001 - the model is advisory
                warnings.append(f"narration unavailable: {exc}")
                self._log(logs, context.task_id,
                          f"Narration unavailable, computed results stand: {exc}")
        elif profile.narrate and not computed:
            self._log(logs, context.task_id,
                      "Nothing was computed, so there is nothing to narrate")
        else:
            self._log(logs, context.task_id,
                      f"{profile.name} effort: no model call made")

        if (profile.self_critique and narrative is not None
                and model_calls < profile.max_model_calls):
            try:
                critique = await self._critique(
                    question, computed, _all_text(narrative), profile, logs,
                    context.task_id)
                model_calls += 1
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"self-critique unavailable: {exc}")

        answer = _compose_answer(question, interp, computed, narrative, report,
                                 plan, critique)
        confidence = _confidence(report, computed, narrative, grounding, profile)

        # -------------------------------------------------------------- artifacts
        run_id = uuid.uuid4().hex[:12]
        artifacts: List[str] = []
        try:
            out_dir = self.output_dir / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            trace_path = out_dir / "reasoning.json"
            trace_path.write_text(json.dumps({
                "run_id": run_id, "question": question, "effort": profile.name,
                "interpretation": interp.model_dump(),
                "plan": plan.model_dump(),
                "results": {sid: r.model_dump() for sid, r in results.items()},
                "verification": verification_summary,
                "narrative": narrative, "critique": critique,
                "answer": answer,
            }, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
            artifacts.append(str(trace_path))
        except OSError as exc:
            warnings.append(f"could not write the reasoning trace: {exc}")

        contract = {
            "version": OUTPUT_CONTRACT_VERSION,
            "kind": "reasoning",
            "producer": self.agent_id,
            "run_id": run_id,
            "question": question,
            "answer": answer,
            "effort": profile.name,
            "effort_detail": profile.describe(),
            "model_calls": model_calls,
            "model": self.model_name if model_calls else "none",
            "intents": list(interp.intents),
            "subtasks": [
                {"id": s.id, "kind": s.kind, "capability": s.capability,
                 "description": s.description,
                 "status": results[s.id].status if s.id in results else "missing",
                 "output": results[s.id].output if s.id in results else None,
                 "error": results[s.id].error if s.id in results else None}
                for s in plan.subtasks
            ],
            "computed": computed,
            "verification": verification_summary,
            "recomputed": report.recomputed,
            "narrative": narrative,
            "critique": critique,
            "grounded": bool(grounding.get("grounded")),
            "figures_verified": grounding.get("verified", []),
            "figures_unsupported": grounding.get("unsupported", []),
            "claim_contradictions": grounding.get("contradictions", []),
            "confidence": confidence,
            "ambiguities": list(interp.ambiguities),
            "warnings": warnings,
            "trace_path": str(artifacts[0]) if artifacts else None,
        }

        status = "success" if (computed or narrative or not interp.intents) else "success"
        self._log(logs, context.task_id,
                  f"Done in {time.time() - start:.1f}s "
                  f"(effort={profile.name}, model_calls={model_calls}, "
                  f"confidence={confidence})")

        return TaskResult(
            task_id=context.task_id, status=status, output=answer, artifacts=artifacts,
            metadata={
                "agent_id": self.agent_id,
                "model": self.model_name if model_calls else "none",
                "execution_logs": logs,
                "run_id": run_id,
                "effort": profile.name,
                "model_calls": model_calls,
                "intents": list(interp.intents),
                "computed": computed,
                "verification": verification_summary,
                "narrative": narrative,
                "critique": critique,
                "grounded": bool(grounding.get("grounded")),
                "figures_unsupported": grounding.get("unsupported", []),
                "claim_contradictions": grounding.get("contradictions", []),
                "confidence": confidence,
                "ambiguities": list(interp.ambiguities),
                "warnings": warnings,
                "output_contract": contract,
                "error_type": None,
            },
            execution_time=time.time() - start, agent_id=self.agent_id)


# --------------------------------------------------------------------- free functions

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _parse_json(raw: str) -> Dict[str, Any]:
    """Parse the model's JSON, salvaging a truncated answer rather than losing it."""
    text = _FENCE_RE.sub("", (raw or "").strip())
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {"answer": str(data)}
    except json.JSONDecodeError:
        pass
    match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if match:
        try:
            return {"answer": json.loads(f'"{match.group(1)}"')}
        except json.JSONDecodeError:
            return {"answer": match.group(1)}
    return {}


def _has_answer(payload: Optional[Dict[str, Any]]) -> bool:
    """True when the model actually said something in its "answer" field."""
    if not payload:
        return False
    answer = payload.get("answer")
    return isinstance(answer, str) and bool(answer.strip())


def _all_text(payload: Optional[Dict[str, Any]]) -> str:
    if not payload:
        return ""
    parts: List[str] = []
    for key in ("answer", "reasoning"):
        value = payload.get(key)
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, (list, tuple)):
            parts.extend(str(v) for v in value)
    caveats = payload.get("caveats")
    if isinstance(caveats, (list, tuple)):
        parts.extend(str(c) for c in caveats)
    elif isinstance(caveats, str):
        parts.append(caveats)
    return "\n".join(parts)


def _describe_computed(computed: Dict[str, Any], plan: Plan) -> List[str]:
    """One plain line per computed result, used when there is no narration."""
    by_id = {s.id: s for s in plan.subtasks}
    lines: List[str] = []
    for sid, output in computed.items():
        subtask = by_id.get(sid)
        label = subtask.capability if subtask else sid
        if not isinstance(output, dict):
            lines.append(f"- {label}: {output}")
            continue
        if "derivative" in output:
            lines.append(f"- d/d{subtask.inputs.get('symbol', 'x') if subtask else 'x'}"
                         f" of {output.get('input')} is {output['derivative']}")
        elif "antiderivative" in output:
            lines.append(f"- the integral of {output.get('input')} is "
                         f"{output['antiderivative']} + C")
        elif "solutions" in output:
            solutions = output["solutions"]
            lines.append(f"- {output.get('equation', label)} has "
                         + (f"solutions {', '.join(map(str, solutions))}" if solutions
                            else "no solutions"))
        elif "equal" in output and "left" in output:
            verdict = "are equivalent" if output["equal"] else "are not equivalent"
            lines.append(f"- {output['left']} and {output['right']} {verdict}"
                         + ("" if output["equal"]
                            else f" (they differ by {output.get('difference')})"))
        elif "value" in output:
            lines.append(f"- {output.get('input', label)} = {output['value']}")
        elif "entails" in output:
            verdict = "do entail" if output["entails"] else "do not entail"
            line = f"- the premises {verdict} {output.get('conclusion')}"
            if not output["entails"] and output.get("counterexample"):
                line += f"; counterexample: {output['counterexample']}"
            lines.append(line)
        elif "consistent" in output:
            lines.append(f"- the premises are "
                         f"{'consistent' if output['consistent'] else 'inconsistent'}")
        elif "path" in output:
            path = output["path"]
            lines.append(f"- shortest path: {' -> '.join(map(str, path))} "
                         f"(weight {output.get('total_weight')})" if path
                         else "- no path exists between those nodes")
        else:
            compact = ", ".join(f"{k}={v}" for k, v in list(output.items())[:6]
                                if not isinstance(v, (dict, list)))
            lines.append(f"- {label}: {compact}")
    return lines


def _compose_answer(question: str, interp, computed: Dict[str, Any],
                    narrative: Optional[Dict[str, Any]], report, plan: Plan,
                    critique: Optional[Dict[str, Any]]) -> str:
    """The user-facing answer: computed facts first, model wording second."""
    parts: List[str] = []

    if narrative and isinstance(narrative.get("answer"), str) \
            and narrative["answer"].strip():
        parts.append(narrative["answer"].strip())
        reasoning = narrative.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            parts.append(reasoning.strip())
    elif computed:
        lines = _describe_computed(computed, plan)
        parts.append("\n".join(lines) if lines else "The computation produced no value.")
    else:
        # Nothing computed and nothing narrated: say so instead of inventing an answer.
        reason = ("No deterministic engine covers this question. This agent answers "
                  "mathematics, logic, graph and statistics questions exactly; it does "
                  "not have general world knowledge, so it cannot answer this one.")
        if interp.ambiguities:
            reason += " (" + "; ".join(interp.ambiguities) + ")"
        return reason

    if narrative:
        caveats = narrative.get("caveats")
        if isinstance(caveats, (list, tuple)) and caveats:
            parts.append("Caveats: " + "; ".join(str(c) for c in caveats if str(c).strip()))

    if critique and critique.get("objections"):
        kept = [o for o in critique["objections"] if o.get("problem")]
        if kept:
            parts.append("Self-review raised: "
                         + "; ".join(o["problem"] for o in kept[:2]))

    if not report.passed and report.issues:
        parts.append("Verification problems: " + "; ".join(report.issues[:3]))

    return "\n\n".join(p for p in parts if p).strip()


def _confidence(report, computed: Dict[str, Any],
                narrative: Optional[Dict[str, Any]], grounding: Dict[str, Any],
                profile: EffortProfile) -> str:
    """Confidence reflects verification, never how fluent the wording was."""
    if not computed:
        return "low"
    if not report.passed:
        return "low"
    if report.confidence < 1.0:
        return "medium"
    if narrative is not None and not grounding.get("grounded"):
        return "medium"
    return "high"
