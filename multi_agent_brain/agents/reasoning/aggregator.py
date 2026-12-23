"""Aggregation of subtask results into a final answer, verdict and evidence."""

from __future__ import annotations

from typing import Any

from .schemas import Evidence, Interpretation, Plan, SubtaskResult


def result_verdict(subtask_kind: str, result: SubtaskResult) -> str:
    if result.status in {"error", "unavailable", "skipped"}:
        return "uncertain"
    output = result.output if isinstance(result.output, dict) else {}
    if subtask_kind == "agent":
        # External statements are never treated as independently verified.
        return "uncertain"
    if "equal" in output:
        return "verified" if output["equal"] else "rejected"
    if "entails" in output and isinstance(output["entails"], bool):
        return "verified" if output["entails"] else "rejected"
    if "consistent" in output:
        return "verified" if output["consistent"] else "rejected"
    if "satisfiable" in output:
        if output["satisfiable"] is True:
            return "verified"
        if output["satisfiable"] is False:
            return "rejected"
        return "uncertain"
    if "valid" in output and isinstance(output["valid"], bool):
        return "verified" if output["valid"] else "rejected"
    # No recognised verification field. A successful tool call is not proof
    # that the overall answer is correct, so do not default to "verified".
    return "uncertain"


def combine_verdict(verdicts: list[str], has_general_only: bool) -> str:
    if has_general_only and not verdicts:
        return "not_applicable"
    if not verdicts:
        return "uncertain"
    if "rejected" in verdicts:
        return "rejected"
    if "uncertain" in verdicts:
        return "uncertain"
    return "verified"


def build_summary(
    verdict: str,
    plan: Plan,
    results: list[SubtaskResult],
    issues: list[str],
    limitations: list[str],
) -> str:
    ok = [r for r in results if r.status == "ok"]
    failed = [r for r in results if r.status != "ok"]
    if verdict == "rejected":
        detail = "; ".join(issues[:3]) if issues else "a verifiable check failed"
        return f"Rejected: {detail}."
    if verdict == "verified":
        details = []
        for result in ok:
            output = result.output if isinstance(result.output, dict) else {}
            if "expected" in output and "expression" in output:
                details.append(f"{output['expression']} = {output['expected']} is {'correct' if output.get('equal') else 'incorrect'}")
            elif "path" in output:
                details.append(f"shortest path: {' -> '.join(map(str, output['path']))}")
            elif "satisfiable" in output:
                details.append(f"constraints are {'satisfiable' if output['satisfiable'] else 'unsatisfiable'}")
            elif "consistent" in output:
                details.append("claims are consistent" if output["consistent"] else "claims contradict")
            elif "mean" in output:
                details.append(f"mean = {output['mean']:.6g}")
            elif "slope" in output:
                details.append(f"regression fit: {output.get('equation', '')}")
        if details:
            return "Verified. " + "; ".join(details[:3]) + "."
        return "Verified by deterministic execution and verification checks."
    if verdict == "not_applicable":
        return "No deterministic reasoning capability matched this request; no claim was verified."
    if failed:
        return (
            "Uncertain: "
            + "; ".join(f"{r.subtask_id}: {r.error or r.status}" for r in failed[:3])
        )
    if limitations:
        return "Uncertain: " + limitations[0]
    return "Uncertain: results could not be independently verified."


def build_evidence(results: list[SubtaskResult], plan: Plan) -> list[Evidence]:
    plan_by_id = {s.id: s for s in plan.subtasks}
    evidence: list[Evidence] = []
    for result in results:
        subtask = plan_by_id.get(result.subtask_id)
        if subtask is None:
            continue
        if subtask.kind == "agent":
            evidence.append(
                Evidence(
                    kind="delegation",
                    source=result.agent_id or "unknown-agent",
                    detail=(
                        "SIMULATED delegation result (not real specialist work)"
                        if result.simulated
                        else "delegated result; external content not independently verified"
                    ),
                    verified=False if result.simulated else None,
                    confidence=0.2 if result.simulated else 0.5,
                    metadata={"capability": subtask.capability, "simulated": result.simulated},
                )
            )
            continue
        if result.status == "ok" and subtask.tool_id:
            evidence.append(
                Evidence(
                    kind="computation",
                    source=subtask.tool_id,
                    detail=f"{subtask.capability} executed locally",
                    verified=True,
                    confidence=0.95,
                    metadata={"subtask_id": subtask.id},
                )
            )
        elif result.status != "ok":
            evidence.append(
                Evidence(
                    kind="note",
                    source=subtask.tool_id or subtask.capability,
                    detail=result.error or f"subtask status={result.status}",
                    verified=False,
                    confidence=0.0,
                    metadata={"subtask_id": subtask.id},
                )
            )
    return evidence


def flatten_outputs(results: list[SubtaskResult]) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    for result in results:
        outputs[result.subtask_id] = {
            "status": result.status,
            "simulated": result.simulated,
            "output": result.output,
            "error": result.error,
        }
    return outputs


def final_result(results: list[SubtaskResult]) -> dict[str, Any]:
    completed = [r for r in results if r.status == "ok"]
    payload: dict[str, Any] = {"outputs": flatten_outputs(results)}
    if len(completed) == 1 and isinstance(completed[0].output, dict):
        payload.update(completed[0].output)
    elif completed:
        payload["combined"] = [r.output for r in completed]
    return payload


def confidence_for(results: list[SubtaskResult], verification_confidence: float) -> float:
    if not results:
        return 0.0
    ok = sum(1 for r in results if r.status == "ok")
    ratio = ok / len(results)
    simulated = any(r.simulated for r in results)
    confidence = verification_confidence * ratio
    if simulated:
        confidence = min(confidence, 0.4)
    return round(max(0.0, min(1.0, confidence)), 4)
