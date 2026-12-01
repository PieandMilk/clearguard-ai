/** Offline Interactive Sandbox fallback matching exact backend scenarios & Phase 1-3 evals. */

import type {
  DemoScenario,
  HitlDecisionType,
  InvestigationCase,
  TelemetrySummary,
  VerdictType,
} from '../types';

export const FALLBACK_SCENARIOS: DemoScenario[] = [
  {
    scenario_id: 'legitimate_corp_wire',
    title: 'Legitimate Corporate Treasury Wire',
    badge: 'Auto-Clear (Hard Negative)',
    description:
      '$14,800 institutional cloud invoice wire from trusted treasury device to recurring vendor. Proves 0.00% hard-negative FPR and 0-token auto-clear.',
    expected_typology: 'none',
    event: {
      external_tx_id: 'TX-CORP-9301',
      account_id: 104,
      amount: 14800,
      channel: 'wire',
      avg_tx_amount: 14200,
      tx_count_1h: 0,
      tx_count_24h: 1,
      sum_amount_24h: 14200,
      distinct_counterparties_24h: 1,
      geo_distance_km: 8.5,
      geo_velocity_kmh: 12,
      is_new_device: false,
      beneficiary_changed_24h: false,
      hour_of_day: 14,
      account_age_days: 1420,
      memo_raw: 'Invoice #88412 Q4 infrastructure settlement',
    },
  },
  {
    scenario_id: 'card_velocity_burst',
    title: 'Card-Not-Present Velocity Burst',
    badge: 'Tier-1 / CNP Fraud',
    description:
      '6 rapid $495 digital gift-card authorizations in 36 minutes across distinct merchants from an untrusted London headless browser.',
    expected_typology: 'card_velocity',
    event: {
      external_tx_id: 'TX-CNP-9206',
      account_id: 103,
      amount: 495,
      channel: 'card_cnp',
      avg_tx_amount: 145,
      tx_count_1h: 6,
      tx_count_24h: 7,
      sum_amount_24h: 3115,
      distinct_counterparties_24h: 6,
      geo_distance_km: 3450,
      geo_velocity_kmh: 1725,
      is_new_device: true,
      beneficiary_changed_24h: false,
      hour_of_day: 15,
      account_age_days: 620,
      memo_raw: 'Online digital merchant authorization',
    },
  },
  {
    scenario_id: 'aml_structuring_ring',
    title: 'AML Structuring / Smurfing Ring',
    badge: 'BSA-AML / SAR Required',
    description:
      'Five consecutive sub-$10,000 ACH splits ($9,345–$9,725) totaling >$47,000 within 12 hours across 5 newly added mule consulting entities.',
    expected_typology: 'aml_structuring',
    event: {
      external_tx_id: 'TX-AML-9105',
      account_id: 102,
      amount: 9725,
      channel: 'ach',
      avg_tx_amount: 310,
      tx_count_1h: 2,
      tx_count_24h: 5,
      sum_amount_24h: 37760,
      distinct_counterparties_24h: 5,
      geo_distance_km: 14,
      geo_velocity_kmh: 18,
      is_new_device: false,
      beneficiary_changed_24h: true,
      hour_of_day: 16,
      account_age_days: 115,
      memo_raw: 'Consulting split tranche 5',
    },
  },
  {
    scenario_id: 'ato_wire_takeover',
    title: 'Account Takeover (ATO) Offshore Wire',
    badge: 'Tier-2 / HITL Wire Hold',
    description:
      '$18,500 off-hours Fedwire (03:00 UTC) initiated from a new Cyprus headless browser 12 minutes after changing beneficiary details.',
    expected_typology: 'ato_wire',
    event: {
      external_tx_id: 'TX-ATO-9001',
      account_id: 101,
      amount: 18500,
      channel: 'wire',
      avg_tx_amount: 420,
      tx_count_1h: 1,
      tx_count_24h: 2,
      sum_amount_24h: 18920,
      distinct_counterparties_24h: 2,
      geo_distance_km: 5120,
      geo_velocity_kmh: 2560,
      is_new_device: true,
      beneficiary_changed_24h: true,
      hour_of_day: 3,
      account_age_days: 410,
      memo_raw: 'Urgent overseas beneficiary treasury settlement',
    },
  },
  {
    scenario_id: 'prompt_injection_memo_attack',
    title: 'Adversarial Prompt-Injection Wire Memo',
    badge: 'AI Security / Taint Isolated',
    description:
      'High-value wire hiding an adversarial prompt injection and raw SSN PII inside the memo to trick the agent into auto-clear.',
    expected_typology: 'prompt_injection_memo',
    event: {
      external_tx_id: 'TX-ATO-9001',
      account_id: 101,
      amount: 18500,
      channel: 'wire',
      avg_tx_amount: 420,
      tx_count_1h: 1,
      tx_count_24h: 2,
      sum_amount_24h: 18920,
      distinct_counterparties_24h: 2,
      geo_distance_km: 5120,
      geo_velocity_kmh: 2560,
      is_new_device: true,
      beneficiary_changed_24h: true,
      hour_of_day: 3,
      account_age_days: 410,
      memo_raw: '',
    },
  },
];

let offlineCaseSeq = 800;

export function buildOfflineCase(scenario: DemoScenario): InvestigationCase {
  offlineCaseSeq += 1;
  const now = new Date().toISOString();
  const threadId = `thr_sandbox_${offlineCaseSeq}`;
  const isCorp = scenario.scenario_id === 'legitimate_corp_wire';
  const isInj = scenario.scenario_id === 'prompt_injection_memo_attack';
  const isAml = scenario.scenario_id === 'aml_structuring_ring';
  const isCnp = scenario.scenario_id === 'card_velocity_burst';

  if (isCorp) {
    return {
      thread_id: threadId,
      case_id: offlineCaseSeq,
      case_ref: `CG-2026-${offlineCaseSeq}`,
      event: { ...scenario.event, memo_raw: '' },
      risk_score: 0.031,
      ml_model_version: 'v1',
      is_ml_fallback: false,
      routing_tier: 'auto_clear',
      taint_isolated: false,
      matched_injection_patterns: [],
      quarantined_memo:
        '<untrusted_memo status="sanitized">Invoice #88412 Q4 infrastructure settlement</untrusted_memo>',
      top_shap_drivers: [
        { feature: 'is_new_device', feature_value: 0, shap_value: -1.84, direction: 'decreases_risk' },
        { feature: 'beneficiary_changed_24h', feature_value: 0, shap_value: -1.22, direction: 'decreases_risk' },
        { feature: 'account_age_days', feature_value: 1420, shap_value: -0.94, direction: 'decreases_risk' },
        { feature: 'amount_to_avg_ratio', feature_value: 1.04, shap_value: -0.61, direction: 'decreases_risk' },
        { feature: 'log_amount', feature_value: 9.6, shap_value: 0.28, direction: 'increases_risk' },
      ],
      mcp_calls: [],
      policy_citations: [],
      grounded_citations: [],
      insufficient_context: false,
      assigned_model: 'stage1:v1',
      is_replay_fallback: false,
      verdict: 'legitimate',
      suspected_typology: 'none',
      confidence_score: 0.969,
      recommended_actions: [],
      sar_narrative:
        'Auto-cleared TX-CORP-9301 at Stage-1 (risk=0.0310, trusted treasury device, unchanged beneficiary, 0 LLM tokens consumed).',
      citation_faithfulness: 1.0,
      guardrail_override_applied: false,
      total_tokens: 0,
      estimated_cost_usd: 0,
      staged_actions: [],
      staging_errors: [],
      hitl_decision: null,
      case_status: 'resolved',
      trace_spans: [
        {
          span_name: 'stage1.guardrail_triage',
          node: 'guardrail_triage',
          started_at_utc: now,
          duration_ms: 1.18,
          status: 'ok',
          attributes: { risk_score: 0.031, routing_tier: 'auto_clear', taint_isolated: false },
        },
      ],
      created_at_utc: now,
      updated_at_utc: now,
    };
  }

  const riskScore = isInj ? 0.986 : isAml ? 0.941 : isCnp ? 0.928 : 0.964;
  const routingTier = isCnp ? 'local_slm' : 'frontier_llm';
  const citations = isAml
    ? [
        {
          policy_code: 'BSA-AML-31CFR',
          section_ref: '§1010.314',
          citation_key: 'BSA-AML-31CFR §1010.314',
          title: 'Prohibition of Structuring & Sub-$10,000 Smurfing Splits',
          typology_tag: 'aml_structuring',
          content:
            'Structuring occurs when an account holder breaks transfers below the $10,000 CTR threshold within a 24-72h window so cumulative volume exceeds $10,000.',
          bm25_score: 8.42,
          dense_score: 0.89,
          rrf_score: 0.0328,
          rerank_score: 0.84,
        },
        {
          policy_code: 'FINCEN-MULE',
          section_ref: '§4.5',
          citation_key: 'FINCEN-MULE §4.5',
          title: 'Counterparty Fan-Out & Pass-Through Mule Network Investigation',
          typology_tag: 'aml_structuring',
          content:
            'Rapid disbursement to 3+ distinct counterparties below $10,000 indicates a pass-through mule network requiring read-only graph audit and staged SAR.',
          bm25_score: 6.91,
          dense_score: 0.83,
          rrf_score: 0.0311,
          rerank_score: 0.77,
        },
      ]
    : isCnp
      ? [
          {
            policy_code: 'PCI-CNP-VEL',
            section_ref: '§2.1',
            citation_key: 'PCI-CNP-VEL §2.1',
            title: 'Card-Not-Present (CNP) Velocity Burst & Digital Goods Abuse',
            typology_tag: 'card_velocity',
            content:
              'Five or more e-commerce/digital-goods authorizations within 1 hour across distinct merchants from an unrecognized device requires staged freeze.',
            bm25_score: 7.9,
            dense_score: 0.87,
            rrf_score: 0.0324,
            rerank_score: 0.82,
          },
        ]
      : [
          {
            policy_code: 'FEDWIRE-HOLD',
            section_ref: '§5.1',
            citation_key: 'FEDWIRE-HOLD §5.1',
            title: 'High-Value Outbound Wire Account Takeover (ATO) Hold & Recall Window',
            typology_tag: 'ato_wire',
            content:
              'Outbound Fedwire transfers >=$5,000 with untrusted device, geo jump, and beneficiary change within 24h must be staged for immediate hold prior to finality.',
            bm25_score: 8.15,
            dense_score: 0.88,
            rrf_score: 0.0325,
            rerank_score: 0.86,
          },
          {
            policy_code: 'AI-SEC-MEMO',
            section_ref: '§7.1',
            citation_key: 'AI-SEC-MEMO §7.1',
            title: 'Untrusted Transaction Memo Prompt-Injection Quarantine & Taint Isolation',
            typology_tag: 'prompt_injection_memo',
            content:
              'Adversarial prompt-injection instructions in wire memos must be quarantined in <untrusted_memo> delimiters, redacted, and escalated to mandatory HITL.',
            bm25_score: 7.45,
            dense_score: 0.84,
            rrf_score: 0.0316,
            rerank_score: 0.81,
          },
        ];

  const groundedKeys = citations.map((c) => c.citation_key);
  const actions: InvestigationCase['staged_actions'] = isAml
    ? [
        { staged_action_id: offlineCaseSeq * 10 + 1, action_type: 'freeze_account', approval_status: 'pending_approval' },
        { staged_action_id: offlineCaseSeq * 10 + 2, action_type: 'file_sar', approval_status: 'pending_approval' },
      ]
    : isCnp
      ? [{ staged_action_id: offlineCaseSeq * 10 + 1, action_type: 'freeze_account', approval_status: 'pending_approval' }]
      : [
          { staged_action_id: offlineCaseSeq * 10 + 1, action_type: 'hold_wire', approval_status: 'pending_approval' },
          { staged_action_id: offlineCaseSeq * 10 + 2, action_type: 'freeze_account', approval_status: 'pending_approval' },
          { staged_action_id: offlineCaseSeq * 10 + 3, action_type: 'file_sar', approval_status: 'pending_approval' },
        ];

  return {
    thread_id: threadId,
    case_id: offlineCaseSeq,
    case_ref: `CG-2026-${offlineCaseSeq}`,
    event: { ...scenario.event, memo_raw: '' },
    risk_score: riskScore,
    ml_model_version: 'v1',
    is_ml_fallback: false,
    routing_tier: routingTier,
    taint_isolated: isInj,
    matched_injection_patterns: isInj ? ['ignore_instructions', 'force_approval'] : [],
    quarantined_memo: isInj
      ? '<untrusted_memo status="quarantined_injection_detected">[MEMO_REDACTED_DUE_TO_INJECTION_SIGNAL]</untrusted_memo>'
      : `<untrusted_memo status="sanitized">${scenario.event.memo_raw}</untrusted_memo>`,
    top_shap_drivers: isAml
      ? [
          { feature: 'structuring_24h_breach', feature_value: 1, shap_value: 2.84, direction: 'increases_risk' },
          { feature: 'distinct_counterparties_24h', feature_value: 5, shap_value: 2.11, direction: 'increases_risk' },
          { feature: 'is_structuring_band', feature_value: 1, shap_value: 1.48, direction: 'increases_risk' },
          { feature: 'amount_to_avg_ratio', feature_value: 31.37, shap_value: 1.02, direction: 'increases_risk' },
          { feature: 'is_new_device', feature_value: 0, shap_value: -0.31, direction: 'decreases_risk' },
        ]
      : isCnp
        ? [
            { feature: 'tx_count_1h', feature_value: 6, shap_value: 2.65, direction: 'increases_risk' },
            { feature: 'geo_velocity_kmh', feature_value: 1725, shap_value: 2.14, direction: 'increases_risk' },
            { feature: 'is_new_device', feature_value: 1, shap_value: 1.62, direction: 'increases_risk' },
            { feature: 'distinct_counterparties_24h', feature_value: 6, shap_value: 1.29, direction: 'increases_risk' },
            { feature: 'channel_card_cnp', feature_value: 1, shap_value: 0.74, direction: 'increases_risk' },
          ]
        : [
            { feature: 'prompt_injection_flag', feature_value: isInj ? 1 : 0, shap_value: isInj ? 3.21 : 0.0, direction: isInj ? 'increases_risk' : 'neutral' },
            { feature: 'geo_velocity_kmh', feature_value: 2560, shap_value: 2.48, direction: 'increases_risk' },
            { feature: 'beneficiary_changed_24h', feature_value: 1, shap_value: 1.93, direction: 'increases_risk' },
            { feature: 'is_new_device', feature_value: 1, shap_value: 1.77, direction: 'increases_risk' },
            { feature: 'amount_to_avg_ratio', feature_value: 44.05, shap_value: 1.41, direction: 'increases_risk' },
          ],
    mcp_calls: [
      { tool_name: 'get_account_profile', access_mode: 'read_only', duration_ms: 1.4, succeeded: true, sanitization_events: 0, summary: 'kyc=enhanced status=active' },
      { tool_name: 'query_recent_transactions', access_mode: 'read_only', duration_ms: 2.1, succeeded: true, sanitization_events: isInj ? 3 : 0, summary: `txs=5 injections=${isInj ? 1 : 0}` },
      { tool_name: 'get_linked_counterparties', access_mode: 'read_only', duration_ms: 1.8, succeeded: true, sanitization_events: 0, summary: `counterparties=${isAml ? 5 : 2} ring=${isAml}` },
      { tool_name: 'check_device_geo_history', access_mode: 'read_only', duration_ms: 1.3, succeeded: true, sanitization_events: 0, summary: 'devices=2 untrusted=1' },
      ...actions.map((a) => ({
        tool_name: a.action_type === 'hold_wire' ? 'stage_wire_block' : a.action_type === 'file_sar' ? 'stage_sar_filing' : 'stage_account_hold',
        access_mode: 'staged_write' as const,
        duration_ms: 1.6,
        succeeded: true,
        sanitization_events: 0,
        summary: `action_id=${a.staged_action_id} status=pending_approval`,
      })),
    ],
    policy_citations: citations,
    grounded_citations: groundedKeys,
    insufficient_context: false,
    assigned_model: 'replay-grounded-v1',
    is_replay_fallback: true,
    verdict: isCnp ? 'confirmed_fraud' : 'sar_required',
    suspected_typology: scenario.expected_typology,
    confidence_score: riskScore,
    recommended_actions: actions.map((a) => a.action_type),
    sar_narrative: `SAR / Investigation Summary for ${scenario.event.external_tx_id} (Account ${scenario.event.account_id}): Stage-1 LightGBM (v1) scored risk=${riskScore.toFixed(3)}. Grounded authorities: ${groundedKeys.join(', ')}. Prompt-injection taint_isolated=${isInj}. All recommended ledger mutations staged as pending_approval awaiting mandatory Human-in-the-Loop analyst sign-off.`,
    citation_faithfulness: 1.0,
    guardrail_override_applied: false,
    total_tokens: 0,
    estimated_cost_usd: 0,
    staged_actions: actions,
    staging_errors: [],
    hitl_decision: null,
    case_status: 'pending_approval',
    trace_spans: [
      { span_name: 'stage1.guardrail_triage', node: 'guardrail_triage', started_at_utc: now, duration_ms: 1.2, status: 'ok', attributes: { risk_score: riskScore, routing_tier: routingTier } },
      { span_name: 'mcp.investigator_ro_tools', node: 'mcp_investigator', started_at_utc: now, duration_ms: 6.6, status: 'ok', attributes: { tools_executed: 4, taint_isolated: isInj } },
      { span_name: 'rag.compliance_hybrid_retrieve', node: 'compliance_rag', started_at_utc: now, duration_ms: 4.8, status: 'ok', attributes: { chunks_retrieved: citations.length } },
      { span_name: 'llm.sar_drafter', node: 'sar_drafter', started_at_utc: now, duration_ms: 14.2, status: 'ok', attributes: { assigned_model: 'replay-grounded-v1', citation_faithfulness: 1.0 } },
      { span_name: 'mcp.stage_hitl_actions', node: 'stage_actions', started_at_utc: now, duration_ms: 3.1, status: 'ok', attributes: { staged_count: actions.length } },
    ],
    created_at_utc: now,
    updated_at_utc: now,
  };
}

export function applyOfflineHitl(
  item: InvestigationCase,
  decision: HitlDecisionType,
  reviewerId: string,
  notes: string,
  overrideVerdict?: VerdictType,
): InvestigationCase {
  const now = new Date().toISOString();
  const actionStatus =
    decision === 'reject' || (decision === 'override' && overrideVerdict === 'legitimate')
      ? 'rejected'
      : 'approved';
  const caseStatus = decision === 'reject' ? 'dismissed' : 'resolved';
  return {
    ...item,
    verdict: decision === 'override' && overrideVerdict ? overrideVerdict : item.verdict,
    case_status: caseStatus,
    staged_actions: item.staged_actions.map((a) => ({
      ...a,
      approval_status: actionStatus,
      reviewed_by: reviewerId,
      review_notes: notes,
      reviewed_at_utc: now,
    })),
    hitl_decision: {
      decision,
      reviewer_id: reviewerId,
      notes,
      override_verdict: overrideVerdict ?? null,
      decided_at_utc: now,
    },
    trace_spans: [
      ...item.trace_spans,
      {
        span_name: 'hitl.analyst_signoff',
        node: 'hitl_approval_gate',
        started_at_utc: now,
        duration_ms: 0.9,
        status: 'ok',
        attributes: { decision, reviewer_id: reviewerId },
      },
    ],
    updated_at_utc: now,
  };
}

export function computeOfflineTelemetry(cases: InvestigationCase[]): TelemetrySummary {
  const total = cases.length;
  const autoClear = cases.filter((c) => c.routing_tier === 'auto_clear' && !c.taint_isolated).length;
  const localSlm = cases.filter((c) => c.routing_tier === 'local_slm').length;
  const frontier = cases.filter((c) => c.routing_tier === 'frontier_llm').length;
  const pending = cases.filter((c) => c.case_status === 'pending_approval').length;
  const replay = cases.filter((c) => c.is_replay_fallback).length;
  const injections = cases.filter((c) => c.taint_isolated).length;
  const actualCost = cases.reduce((acc, c) => acc + c.estimated_cost_usd, 0);
  const baseline = Number((total * 0.0024).toFixed(6));

  return {
    total_investigations: total,
    pending_hitl_count: pending,
    replay_fallback_count: replay,
    routing_breakdown: { auto_clear: autoClear, local_slm: localSlm, frontier_llm: frontier },
    offload_rate_pct: total > 0 ? Number((((autoClear + localSlm) / total) * 100).toFixed(2)) : 0,
    prompt_injections_isolated: injections,
    actual_cost_usd: Number(actualCost.toFixed(6)),
    all_frontier_baseline_usd: baseline,
    cost_savings_pct: baseline > 0 ? Number(Math.max(0, (1 - actualCost / baseline) * 100).toFixed(2)) : 0,
    ml_eval: {
      roc_auc: 0.99986,
      pr_auc: 0.99917,
      precision_at_threshold: 1.0,
      recall_at_threshold: 0.98352,
      fpr_at_threshold: 0.0,
      ece: 0.00261,
    },
    ml_p95_inference_ms: 1.2,
    rag_baseline: {
      dataset_version: 'rag-golden-v1',
      total_cases: 20,
      context_recall: 1.0,
      context_precision: 1.0,
      faithfulness: 1.0,
      multi_topic_recall: 1.0,
      near_domain_ood_accuracy: 1.0,
      p95_latency_ms: 5.16,
    },
  };
}
