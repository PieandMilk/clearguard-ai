# ADR-001: Stage-1 Clearing Anomaly Scorer (ECC MLE Iteration Compact)

## Iteration Compact
- **Goal:** Score every incoming fintech clearing transaction in `<10ms` p95 end-to-end and output a calibrated risk probability, quarantined PII-scrubbed memo, and exact TreeSHAP feature attributions before invoking the multi-agent investigation graph.
- **Who cares:** Fraud Operations Analysts (alert fatigue / false positives), Compliance Officers (missed AML structuring & ATO wires), Engineering (LLM token budget / latency).
- **Decision owner:** ClearGuard AI Risk & ML Engineering.
- **System action changed by the model (canonical routing policy aligned 1:1 with `scorer.py`):**
  - `prompt_injection_flag == True` OR `risk_score >= manifest.high_risk_threshold (0.75)` -> **Tier-2 Frontier LLM + Taint Isolation + Mandatory HITL**.
  - `risk_score >= manifest.escalation_threshold` AND `amount >= manifest.high_value_amount_usd ($10,000)` -> **Tier-2 Frontier LLM + Mandatory HITL**.
  - `risk_score >= manifest.escalation_threshold` (below `$10,000` and no injection) -> **Tier-1 Local SLM (Ollama)**.
  - `risk_score < manifest.escalation_threshold` (and no injection) -> **Auto-Clear** (0 token cost).
- **Success metric & Promotion Gates (enforced fail-closed in `assert_promotion_ready`):**
  - Primary: **PR-AUC >= 0.90** on embargoed temporal holdout, and `LightGBM PR-AUC >= Baseline PR-AUC`.
  - Secondary: **Recall >= 0.85** at **FPR <= 0.05** at the exact serving `escalation_threshold`, plus **ECE <= 0.08**.
  - Slice Recall >= 0.80 across `card_velocity`, `aml_structuring`, `ato_wire`, `prompt_injection_memo`, and `high_value_5k` (`amount >= $5,000`).
- **Guardrail metrics:**
  - End-to-end `ClearingRiskScorer.score()` latency `< 10ms` p95 (500-event steady-state benchmark after warmup).
  - Zero train/serve skew (`features.py` single shared transform across all 18 features).
  - Zero pickle deserialization + zero TOCTOU: single-read SHA-256 verification (`hmac.compare_digest`) + in-memory `lgb.Booster(model_str=...)` + path-traversal containment.
- **Mistake budget:**
  - **Unacceptable mistakes:** Missing high-value ATO wires or AML structuring rings (`FN` on `amount >= $5,000`); future leakage into causal point-in-time rolling windows; leaking PII/untrusted memo payloads to external LLMs or logs.
  - **Acceptable mistakes:** Borderline false positives (`escalation_threshold..0.75`) routed to cheap local SLM triage that cleanly dismisses them.
- **Labels, data snapshot & delay:** Deterministic seeded causal clearing replay (`seed=42`, 12,000 chronological events across 240 accounts, 30 days) with **24-hour embargo** between temporal train/val/test partitions. In live fintech deployments, chargeback/SAR labels arrive 7–45 days after `occurred_at`; online logs record `external_tx_id`, `model_version`, `risk_score`, `recommended_tier`, and `latency_ms` (never `memo_raw`) for delayed-label joins.
- **Baseline:** Regularized `LogisticRegression` (`StandardScaler`) evaluated on the exact same embargoed temporal split and all 7 evaluation slices.
- **Candidate:** Calibrated `LightGBM` (`objective="binary"`, `metric="binary_logloss"`, no distorted `scale_pos_weight`, `bagging_freq=1`, `force_col_wise=True`) with exact native TreeSHAP (`pred_contrib=True`).
- **Monitoring & Rollback:**
  - **Alerts (Owner: Risk ML On-Call):** Trigger alert on `ALERT_MODEL_INTEGRITY_FALLBACK`, p95 latency `> 15ms`, daily escalation rate drift `> ±25%`, or delayed-label PR-AUC `< 0.85`.
  - **Fail-Closed Fallback:** On `ArtifactIntegrityError`, `load_scorer_with_fallback()` emits a `CRITICAL` log and activates deterministic `RuleBasedFallbackScorer` (`fallback-rules-v1`).
  - **Rollback:** Point `ML_MODEL_DIR` to `manifest.previous_model_version` (artifacts are immutable and never overwritten in place).
