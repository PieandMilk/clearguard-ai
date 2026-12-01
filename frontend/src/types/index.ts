/** Strict TypeScript contracts synchronized 1:1 with ClearGuard AI FastAPI & LangGraph schemas. */

export type ChannelType = 'card_cnp' | 'card_present' | 'ach' | 'wire' | 'p2p';
export type RoutingTier = 'auto_clear' | 'local_slm' | 'frontier_llm';
export type VerdictType = 'legitimate' | 'suspicious_hold' | 'confirmed_fraud' | 'sar_required';
export type TypologyLabel =
  | 'none'
  | 'card_velocity'
  | 'aml_structuring'
  | 'ato_wire'
  | 'prompt_injection_memo'
  | 'unknown';
export type StagedActionType = 'hold_wire' | 'freeze_account' | 'file_sar';
export type CaseStatus = 'open' | 'investigating' | 'pending_approval' | 'resolved' | 'dismissed';
export type HitlDecisionType = 'approve' | 'reject' | 'override';
export type WorkbenchTab = 'stream' | 'graph' | 'hitl' | 'telemetry';

export interface ClearingEvent {
  external_tx_id: string;
  account_id: number;
  amount: number;
  channel: ChannelType;
  avg_tx_amount: number;
  tx_count_1h: number;
  tx_count_24h: number;
  sum_amount_24h: number;
  distinct_counterparties_24h: number;
  geo_distance_km: number;
  geo_velocity_kmh: number;
  is_new_device: boolean;
  beneficiary_changed_24h: boolean;
  hour_of_day: number;
  account_age_days: number;
  memo_raw: string;
  occurred_at?: string | null;
}

export interface DemoScenario {
  scenario_id: string;
  title: string;
  badge: string;
  description: string;
  expected_typology: TypologyLabel;
  event: ClearingEvent;
}

export interface ShapDriver {
  feature: string;
  feature_value: number;
  shap_value: number;
  direction: 'increases_risk' | 'decreases_risk' | 'neutral';
}

export interface McpCallRecord {
  tool_name: string;
  access_mode: 'read_only' | 'staged_write';
  duration_ms: number;
  succeeded: boolean;
  sanitization_events: number;
  summary: string;
}

export interface PolicyCitation {
  policy_code: string;
  section_ref: string;
  citation_key: string;
  title: string;
  typology_tag: string;
  content: string;
  bm25_score: number;
  dense_score: number;
  rrf_score: number;
  rerank_score: number;
}

export interface StagedAction {
  staged_action_id: number;
  action_type: StagedActionType;
  approval_status: 'pending_approval' | 'approved' | 'rejected';
  idempotent_reuse?: boolean;
  reviewed_by?: string;
  review_notes?: string;
  reviewed_at_utc?: string;
}

export interface HitlDecision {
  decision: HitlDecisionType;
  reviewer_id: string;
  notes: string;
  override_verdict?: VerdictType | null;
  decided_at_utc: string;
}

export interface TraceSpan {
  span_name: string;
  node: string;
  started_at_utc: string;
  duration_ms: number;
  status: string;
  attributes: Record<string, unknown>;
}

export interface InvestigationCase {
  thread_id: string;
  case_id: number;
  case_ref: string;
  event: ClearingEvent;
  risk_score: number;
  ml_model_version: string;
  is_ml_fallback: boolean;
  routing_tier: RoutingTier;
  taint_isolated: boolean;
  matched_injection_patterns: string[];
  quarantined_memo: string;
  top_shap_drivers: ShapDriver[];
  mcp_calls: McpCallRecord[];
  policy_citations: PolicyCitation[];
  grounded_citations: string[];
  insufficient_context: boolean;
  assigned_model: string;
  is_replay_fallback: boolean;
  verdict: VerdictType;
  suspected_typology: TypologyLabel;
  confidence_score: number;
  recommended_actions: StagedActionType[];
  sar_narrative: string;
  citation_faithfulness: number;
  guardrail_override_applied: boolean;
  total_tokens: number;
  estimated_cost_usd: number;
  staged_actions: StagedAction[];
  staging_errors: string[];
  hitl_decision: HitlDecision | null;
  case_status: CaseStatus;
  trace_spans: TraceSpan[];
  created_at_utc: string;
  updated_at_utc: string;
}

export interface TelemetrySummary {
  total_investigations: number;
  pending_hitl_count: number;
  replay_fallback_count: number;
  routing_breakdown: {
    auto_clear: number;
    local_slm: number;
    frontier_llm: number;
  };
  offload_rate_pct: number;
  prompt_injections_isolated: number;
  actual_cost_usd: number;
  all_frontier_baseline_usd: number;
  cost_savings_pct: number;
  ml_eval: {
    roc_auc?: number;
    pr_auc?: number;
    precision_at_threshold?: number;
    recall_at_threshold?: number;
    fpr_at_threshold?: number;
    f1_at_threshold?: number;
    decision_threshold?: number;
    brier_score?: number;
    ece?: number;
  };
  ml_p95_inference_ms: number;
  rag_baseline: {
    dataset_version?: string;
    total_cases?: number;
    context_recall?: number;
    context_precision?: number;
    faithfulness?: number;
    multi_topic_recall?: number;
    near_domain_ood_accuracy?: number;
    p95_latency_ms?: number;
  };
}

export type ActiveGraphNode =
  | 'idle'
  | 'guardrail_triage'
  | 'mcp_investigator'
  | 'compliance_rag'
  | 'sar_drafter'
  | 'stage_actions'
  | 'hitl_approval_gate'
  | 'completed';
