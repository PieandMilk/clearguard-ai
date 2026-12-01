"""Immutable Pydantic v2 contracts for LangGraph multi-agent state, verdicts, and HITL."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.ml.schemas import ClearingEventInput

VerdictType = Literal["legitimate", "suspicious_hold", "confirmed_fraud", "sar_required"]
TypologyLabel = Literal[
    "none",
    "card_velocity",
    "aml_structuring",
    "ato_wire",
    "prompt_injection_memo",
    "unknown",
]
StagedActionType = Literal["hold_wire", "freeze_account", "file_sar"]
HitlDecisionType = Literal["approve", "reject", "override"]


class DraftedVerdict(BaseModel):
    """Strict structured output contract produced by the SAR Drafter node."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    verdict: VerdictType
    suspected_typology: TypologyLabel
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    recommended_actions: tuple[StagedActionType, ...] = ()
    sar_narrative: str = Field(..., min_length=20, max_length=2500)
    citations: tuple[str, ...] = ()


class DemoScenario(BaseModel):
    """Pre-built 1-click clearing investigation scenario for Mission-Control UI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str
    title: str
    badge: str
    description: str
    expected_typology: TypologyLabel
    event: ClearingEventInput


class RunInvestigationRequest(BaseModel):
    """API payload to trigger a clearing investigation (strictly XOR scenario_id vs event)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str | None = Field(default=None, min_length=1, max_length=64)
    event: ClearingEventInput | None = None
    thread_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")

    @model_validator(mode="after")
    def _validate_xor(self) -> RunInvestigationRequest:
        if (self.scenario_id is None) == (self.event is None):
            raise ValueError("Provide exactly one of 'scenario_id' or 'event'.")
        return self


class HitlDecisionRequest(BaseModel):
    """Human-in-the-Loop analyst decision resuming a persisted LangGraph checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: HitlDecisionType
    reviewer_id: str = Field(..., min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    notes: str = Field(..., min_length=5, max_length=1000)
    override_verdict: VerdictType | None = None

    @model_validator(mode="after")
    def _validate_override(self) -> HitlDecisionRequest:
        if self.decision == "override" and self.override_verdict is None:
            raise ValueError("decision='override' requires 'override_verdict'")
        return self
