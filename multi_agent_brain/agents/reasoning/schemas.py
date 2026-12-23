"""Core domain schemas shared across the reasoning engine.

These models are transport-agnostic and versioned. The public API contract in
``app.models`` embeds several of them.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0.0"

SubtaskKind = Literal["math", "logic", "graph", "tool", "agent", "compose"]
SubtaskStatus = Literal["pending", "running", "ok", "error", "skipped", "unavailable"]
Verdict = Literal["verified", "rejected", "uncertain", "not_applicable"]
ResultClass = Literal["success", "partial", "failed", "simulated", "unusable"]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Evidence(BaseModel):
    """A single piece of evidence supporting (or challenging) a result."""

    kind: Literal["computation", "delegation", "source", "schema", "consistency", "note"]
    source: str
    detail: str
    verified: bool | None = None
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Subtask(BaseModel):
    id: str
    description: str
    kind: SubtaskKind
    capability: str
    depends_on: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)
    tool_id: str | None = None
    agent_id: str | None = None
    expected_output: str | None = None


class Plan(BaseModel):
    plan_id: str
    goal: str
    rationale: str
    subtasks: list[Subtask] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    def subtask(self, subtask_id: str) -> Subtask | None:
        return next((s for s in self.subtasks if s.id == subtask_id), None)


class ModelPlanStep(BaseModel):
    """One model-proposed tool call. Strict: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,31}$")
    tool: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    expected_output: str | None = None
    why: str = ""


class ModelPlan(BaseModel):
    """Strict schema for a model-generated plan. An empty steps list is valid."""

    model_config = ConfigDict(extra="forbid")

    steps: list[ModelPlanStep] = Field(default_factory=list)


class SubtaskResult(BaseModel):
    subtask_id: str
    status: SubtaskStatus
    output: Any = None
    error: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    simulated: bool = False
    duration_ms: float = 0.0
    tool_id: str | None = None
    agent_id: str | None = None
    classification: ResultClass | None = None


class DelegationRecord(BaseModel):
    agent_id: str
    agent_name: str
    capability: str
    status: Literal["ok", "error", "unavailable"]
    simulated: bool = False
    request: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0.0
    result_class: ResultClass | None = None
    fallback_used: bool = False
    attempts: list[dict[str, Any]] = Field(default_factory=list)


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str
    severity: Literal["info", "warning", "error"] = "info"


class VerificationReport(BaseModel):
    passed: bool
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    checks: list[CheckResult] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recomputed: dict[str, Any] = Field(default_factory=dict)
    # Checks grouped by the subtask they belong to, so one failing subtask
    # cannot reject its siblings.
    subtask_checks: dict[str, list[CheckResult]] = Field(default_factory=dict)

    def add(self, check: CheckResult) -> None:
        self.checks.append(check)
        if not check.passed and check.severity == "error":
            self.issues.append(check.detail)


class Interpretation(BaseModel):
    """Result of deterministic task interpretation."""

    task_type: str
    intents: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    extracted: dict[str, Any] = Field(default_factory=dict)
    ambiguities: list[str] = Field(default_factory=list)
    note: str = ""
