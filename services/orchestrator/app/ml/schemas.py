"""Immutable Pydantic v2 contracts for Stage-1 ML scoring, training, and safe artifacts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ChannelType = Literal["card_cnp", "card_present", "ach", "wire", "p2p"]
TypologyType = Literal[
    "legitimate",
    "card_velocity",
    "aml_structuring",
    "ato_wire",
    "prompt_injection_memo",
]
RoutingTier = Literal["auto_clear", "local_slm", "frontier_llm"]


class ClearingEventInput(BaseModel):
    """Strict point-in-time feature input contract for a single clearing transaction."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    external_tx_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    account_id: int = Field(..., ge=1)
    occurred_at: datetime | None = None
    amount: float = Field(..., gt=0.0, le=50_000_000.0)
    channel: ChannelType
    avg_tx_amount: float = Field(..., gt=0.0, le=50_000_000.0)
    tx_count_1h: int = Field(..., ge=0, le=10_000)
    tx_count_24h: int = Field(..., ge=0, le=100_000)
    sum_amount_24h: float = Field(..., ge=0.0, le=500_000_000.0)
    distinct_counterparties_24h: int = Field(..., ge=0, le=100_000)
    geo_distance_km: float = Field(..., ge=0.0, le=25_000.0)
    geo_velocity_kmh: float = Field(..., ge=0.0, le=50_000.0)
    is_new_device: bool
    beneficiary_changed_24h: bool
    hour_of_day: int = Field(..., ge=0, le=23)
    account_age_days: int = Field(..., ge=0, le=36_500)
    memo_raw: str = Field(default="", max_length=2000)

    @field_validator("occurred_at")
    @classmethod
    def _ensure_tz_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> ClearingEventInput:
        if self.tx_count_1h > self.tx_count_24h:
            raise ValueError("tx_count_1h cannot exceed tx_count_24h")
        if self.distinct_counterparties_24h > self.tx_count_24h:
            raise ValueError("distinct_counterparties_24h cannot exceed tx_count_24h")
        return self


class ShapDriver(BaseModel):
    """Single feature attribution computed via exact LightGBM TreeSHAP."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    feature: str
    feature_value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class ScoringResult(BaseModel):
    """Stage-1 online scoring envelope returned to the LangGraph triage node."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    external_tx_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    base_value_log_odds: float
    recommended_tier: RoutingTier
    prompt_injection_flag: bool
    taint_isolated: bool
    matched_injection_patterns: tuple[str, ...]
    quarantined_memo: str
    top_shap_drivers: tuple[ShapDriver, ...]
    model_version: str
    is_fallback: bool = False
    latency_ms: float = Field(..., ge=0.0)


class SplitMetrics(BaseModel):
    """Offline evaluation & calibration metrics on a temporal split at serving threshold."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    roc_auc: float
    pr_auc: float
    brier_score: float
    ece: float
    precision_at_threshold: float
    recall_at_threshold: float
    f1_at_threshold: float
    fpr_at_threshold: float
    decision_threshold: float


class SliceMetrics(BaseModel):
    """Per-cohort slice evaluation metrics with explicit sample support."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    support: int = Field(..., ge=1)
    positive_count: int = Field(..., ge=0)
    recall: float | None = None
    fpr: float | None = None


class ModelManifest(BaseModel):
    """Versioned, tamper-evident integrity manifest for non-pickle LightGBM artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    model_version: str = Field(..., min_length=1, max_length=64)
    previous_model_version: str | None = None
    model_filename: str = Field(default="model.txt", pattern=r"^[A-Za-z0-9._-]+$")
    sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    feature_names: tuple[str, ...]
    escalation_threshold: float = Field(..., gt=0.0, lt=1.0)
    high_risk_threshold: float = Field(..., gt=0.0, lt=1.0)
    high_value_amount_usd: float = Field(default=10_000.0, gt=0.0)
    seed: int
    n_train_rows: int = Field(..., ge=1)
    n_val_rows: int = Field(..., ge=1)
    n_test_rows: int = Field(..., ge=1)
    embargo_hours: int = Field(..., ge=0)
    best_iteration: int = Field(..., ge=1)
    dataset_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    config_hash: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    code_sha: str = Field(default="local")
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    created_at_utc: str

    @field_validator("model_filename")
    @classmethod
    def _reject_parent_traversal(cls, value: str) -> str:
        if ".." in value or value.startswith("."):
            raise ValueError("model_filename cannot contain parent traversal or leading dot")
        return value

    @model_validator(mode="after")
    def _validate_thresholds(self) -> ModelManifest:
        if self.escalation_threshold > self.high_risk_threshold:
            raise ValueError("escalation_threshold must be <= high_risk_threshold")
        return self


class TrainingReport(BaseModel):
    """Complete offline training, baseline comparison, calibration, and slice eval report."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    model_version: str
    manifest: ModelManifest
    baseline_test: SplitMetrics
    baseline_slices: dict[str, SliceMetrics]
    lightgbm_val: SplitMetrics
    lightgbm_test: SplitMetrics
    lightgbm_slices: dict[str, SliceMetrics]
    p95_inference_ms: float
    promotion_passed: bool
