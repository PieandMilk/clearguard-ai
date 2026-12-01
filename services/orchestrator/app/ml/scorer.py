"""Zero-TOCTOU safe online Stage-1 clearing scorer, TreeSHAP explainer, and rule-based fallback."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from pydantic import ValidationError

from app.ml.features import (
    FEATURE_NAMES,
    detect_prompt_injection,
    extract_single_features,
    scrub_pii_and_quarantine_memo,
)
from app.ml.schemas import (
    ClearingEventInput,
    ModelManifest,
    RoutingTier,
    ScoringResult,
    ShapDriver,
)

logger = logging.getLogger("clearguard.ml.scorer")


class ArtifactIntegrityError(RuntimeError):
    """Raised when a model artifact fails path, schema, or SHA-256 verification."""


def _sigmoid(log_odds: float) -> float:
    if log_odds >= 0.0:
        z = math.exp(-log_odds)
        return 1.0 / (1.0 + z)
    z = math.exp(log_odds)
    return z / (1.0 + z)


def _determine_routing_tier(
    *,
    risk_score: float,
    amount: float,
    prompt_injection_flag: bool,
    escalation_threshold: float,
    high_risk_threshold: float,
    high_value_amount_usd: float,
) -> RoutingTier:
    """Canonical routing policy aligned 1:1 with ADR-001.

    - Prompt injection OR risk_score >= high_risk_threshold -> frontier_llm (mandatory HITL).
    - risk_score >= escalation_threshold AND amount >= high_value_amount_usd -> frontier_llm.
    - risk_score >= escalation_threshold -> local_slm.
    - Otherwise -> auto_clear (0 token cost).
    """
    if prompt_injection_flag or risk_score >= high_risk_threshold:
        return "frontier_llm"
    if risk_score >= escalation_threshold and amount >= high_value_amount_usd:
        return "frontier_llm"
    if risk_score >= escalation_threshold:
        return "local_slm"
    return "auto_clear"


class ClearingRiskScorer:
    """Loads a SHA-256 verified LightGBM native model in-memory and computes exact TreeSHAP."""

    def __init__(
        self,
        booster: lgb.Booster,
        manifest: ModelManifest,
        *,
        escalation_threshold: float | None = None,
        high_risk_threshold: float | None = None,
        high_value_amount_usd: float | None = None,
    ) -> None:
        esc = (
            manifest.escalation_threshold if escalation_threshold is None else escalation_threshold
        )
        high = manifest.high_risk_threshold if high_risk_threshold is None else high_risk_threshold
        hv_amt = (
            manifest.high_value_amount_usd
            if high_value_amount_usd is None
            else high_value_amount_usd
        )
        if not (0.0 < esc <= high < 1.0):
            raise ValueError(
                f"Invalid thresholds: require 0 < escalation ({esc}) <= high_risk ({high}) < 1"
            )
        if hv_amt <= 0.0:
            raise ValueError("high_value_amount_usd must be positive")

        self._booster = booster
        self._manifest = manifest
        self._escalation_threshold = esc
        self._high_risk_threshold = high
        self._high_value_amount_usd = hv_amt

    @property
    def model_version(self) -> str:
        return self._manifest.model_version

    @property
    def escalation_threshold(self) -> float:
        return self._escalation_threshold

    @property
    def high_risk_threshold(self) -> float:
        return self._high_risk_threshold

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: Path,
        *,
        escalation_threshold: float | None = None,
        high_risk_threshold: float | None = None,
    ) -> ClearingRiskScorer:
        """Fail-closed single-read loader eliminating path traversal and SHA-256 TOCTOU."""
        try:
            resolved_dir = artifact_dir.resolve(strict=True)
        except OSError as exc:
            raise ArtifactIntegrityError(
                "Artifact directory does not exist or is inaccessible"
            ) from exc

        manifest_path = resolved_dir / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise ArtifactIntegrityError("Model manifest is missing or invalid")

        try:
            manifest_raw = manifest_path.read_text(encoding="utf-8")
            manifest = ModelManifest.model_validate(json.loads(manifest_raw))
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise ArtifactIntegrityError("Model manifest failed JSON/schema validation") from exc

        if tuple(manifest.feature_names) != FEATURE_NAMES:
            raise ArtifactIntegrityError(
                "Feature contract mismatch between model manifest and serving code"
            )

        candidate_model_path = resolved_dir / manifest.model_filename
        if candidate_model_path.is_symlink():
            raise ArtifactIntegrityError("Model artifact symlinks are forbidden")
        try:
            resolved_model_path = candidate_model_path.resolve(strict=True)
        except OSError as exc:
            raise ArtifactIntegrityError("Native model artifact is missing") from exc

        if not resolved_model_path.is_relative_to(resolved_dir):
            raise ArtifactIntegrityError("Model filename escapes artifact directory boundary")

        # Single atomic read eliminates TOCTOU between SHA-256 verification and Booster loading
        try:
            raw_bytes = resolved_model_path.read_bytes()
        except OSError as exc:
            raise ArtifactIntegrityError("Failed reading native model artifact bytes") from exc

        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if not hmac.compare_digest(actual_sha, manifest.sha256.lower()):
            raise ArtifactIntegrityError("Model artifact SHA-256 integrity check failed")

        try:
            booster = lgb.Booster(model_str=raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ArtifactIntegrityError("Failed to deserialize verified LightGBM model") from exc

        if tuple(booster.feature_name()) != FEATURE_NAMES or booster.num_feature() != len(
            FEATURE_NAMES
        ):
            raise ArtifactIntegrityError(
                "Loaded LightGBM feature schema mismatches serving contract"
            )

        return cls(
            booster=booster,
            manifest=manifest,
            escalation_threshold=escalation_threshold,
            high_risk_threshold=high_risk_threshold,
        )

    def score(self, event: ClearingEventInput, *, top_k: int = 5) -> ScoringResult:
        """Compute calibrated risk probability, exact TreeSHAP drivers, and routing tier."""
        if not (1 <= top_k <= len(FEATURE_NAMES)):
            raise ValueError(f"top_k must be between 1 and {len(FEATURE_NAMES)}")

        t0 = time.perf_counter()

        injection_flag, matched_patterns = detect_prompt_injection(event.memo_raw)
        quarantined_memo = scrub_pii_and_quarantine_memo(event.memo_raw, flagged=injection_flag)

        vec = extract_single_features(event, prompt_injection_override=injection_flag)
        matrix = vec.reshape(1, -1)

        # Single native TreeSHAP call returns exact per-feature log-odds + base value;
        # sigmoid(sum(contrib)) equals booster.predict(matrix)[0] with half the compute.
        contrib = np.asarray(self._booster.predict(matrix, pred_contrib=True)[0], dtype=np.float64)
        shap_values = contrib[:-1]
        base_value = float(contrib[-1])
        risk_prob = float(np.clip(_sigmoid(float(contrib.sum())), 0.0, 1.0))

        ranked_indices = np.argsort(np.abs(shap_values))[::-1][:top_k]
        drivers = tuple(
            ShapDriver(
                feature=FEATURE_NAMES[int(idx)],
                feature_value=round(float(vec[int(idx)]), 4),
                shap_value=round(float(shap_values[int(idx)]), 5),
                direction=(
                    "increases_risk"
                    if shap_values[int(idx)] > 1e-12
                    else ("decreases_risk" if shap_values[int(idx)] < -1e-12 else "neutral")
                ),
            )
            for idx in ranked_indices
        )

        tier = _determine_routing_tier(
            risk_score=risk_prob,
            amount=event.amount,
            prompt_injection_flag=injection_flag,
            escalation_threshold=self._escalation_threshold,
            high_risk_threshold=self._high_risk_threshold,
            high_value_amount_usd=self._high_value_amount_usd,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        result = ScoringResult(
            external_tx_id=event.external_tx_id,
            risk_score=round(risk_prob, 5),
            base_value_log_odds=round(base_value, 5),
            recommended_tier=tier,
            prompt_injection_flag=injection_flag,
            taint_isolated=injection_flag,
            matched_injection_patterns=matched_patterns,
            quarantined_memo=quarantined_memo,
            top_shap_drivers=drivers,
            model_version=self._manifest.model_version,
            is_fallback=False,
            latency_ms=latency_ms,
        )

        # PII-safe prediction log (never logs memo_raw)
        logger.info(
            "stage1_scored tx=%s model=%s risk=%.4f tier=%s injection=%s latency_ms=%.3f",
            result.external_tx_id,
            result.model_version,
            result.risk_score,
            result.recommended_tier,
            result.prompt_injection_flag,
            result.latency_ms,
        )
        return result


class RuleBasedFallbackScorer:
    """Fail-closed deterministic fallback scorer activated if ML artifacts fail verification."""

    model_version: str = "fallback-rules-v1"

    def __init__(
        self,
        *,
        escalation_threshold: float = 0.45,
        high_risk_threshold: float = 0.75,
        high_value_amount_usd: float = 10_000.0,
    ) -> None:
        self._escalation_threshold = escalation_threshold
        self._high_risk_threshold = high_risk_threshold
        self._high_value_amount_usd = high_value_amount_usd

    def score(self, event: ClearingEventInput, *, top_k: int = 5) -> ScoringResult:
        t0 = time.perf_counter()
        injection_flag, matched_patterns = detect_prompt_injection(event.memo_raw)
        quarantined_memo = scrub_pii_and_quarantine_memo(event.memo_raw, flagged=injection_flag)

        rules: list[tuple[str, float, float]] = [
            (
                "prompt_injection_flag",
                1.0 if injection_flag else 0.0,
                0.90 if injection_flag else 0.0,
            ),
            (
                "is_new_device",
                1.0 if event.is_new_device else 0.0,
                0.35
                if (event.is_new_device and event.beneficiary_changed_24h)
                else (0.15 if event.is_new_device else 0.0),
            ),
            (
                "beneficiary_changed_24h",
                1.0 if event.beneficiary_changed_24h else 0.0,
                0.30 if event.beneficiary_changed_24h else 0.0,
            ),
            (
                "tx_count_1h",
                float(event.tx_count_1h),
                0.45
                if (event.channel == "card_cnp" and event.tx_count_1h >= 4 and event.is_new_device)
                else 0.0,
            ),
            (
                "structuring_24h_breach",
                1.0 if (event.sum_amount_24h >= 9500.0 and event.tx_count_24h >= 3) else 0.0,
                0.45
                if (
                    2400.0 <= event.amount <= 9950.0
                    and event.sum_amount_24h >= 9500.0
                    and event.distinct_counterparties_24h >= 3
                )
                else 0.0,
            ),
            (
                "geo_velocity_kmh",
                event.geo_velocity_kmh,
                0.30 if (event.geo_velocity_kmh >= 850.0 and event.is_new_device) else 0.0,
            ),
        ]

        risk_prob = float(np.clip(sum(weight for _, _, weight in rules), 0.05, 0.99))
        rules.sort(key=lambda item: abs(item[2]), reverse=True)
        drivers = tuple(
            ShapDriver(
                feature=feat,
                feature_value=round(val, 4),
                shap_value=round(weight, 5),
                direction="increases_risk" if weight > 0 else "neutral",
            )
            for feat, val, weight in rules[:top_k]
        )

        tier = _determine_routing_tier(
            risk_score=risk_prob,
            amount=event.amount,
            prompt_injection_flag=injection_flag,
            escalation_threshold=self._escalation_threshold,
            high_risk_threshold=self._high_risk_threshold,
            high_value_amount_usd=self._high_value_amount_usd,
        )
        return ScoringResult(
            external_tx_id=event.external_tx_id,
            risk_score=round(risk_prob, 5),
            base_value_log_odds=0.0,
            recommended_tier=tier,
            prompt_injection_flag=injection_flag,
            taint_isolated=injection_flag,
            matched_injection_patterns=matched_patterns,
            quarantined_memo=quarantined_memo,
            top_shap_drivers=drivers,
            model_version=self.model_version,
            is_fallback=True,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )


def load_scorer_with_fallback(
    artifact_dir: Path,
) -> ClearingRiskScorer | RuleBasedFallbackScorer:
    """Load verified LightGBM scorer or fail closed to deterministic rules with CRITICAL alert."""
    try:
        return ClearingRiskScorer.from_artifact_dir(artifact_dir)
    except ArtifactIntegrityError as exc:
        logger.critical(
            "ALERT_MODEL_INTEGRITY_FALLBACK reason=%s fallback_model=fallback-rules-v1",
            str(exc),
        )
        return RuleBasedFallbackScorer()
