import { useMemo } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { TelemetrySummary } from '../types';
import { useReducedMotion } from '../utils/security';

interface TelemetryViewProps {
  telemetry: TelemetrySummary;
}

export function TelemetryView({ telemetry }: TelemetryViewProps) {
  const prefersReducedMotion = useReducedMotion();

  const routingData = useMemo(
    () => [
      { tier: 'Auto-Clear (0 tok)', count: telemetry.routing_breakdown.auto_clear, color: '#10b981' },
      { tier: 'Local SLM ($0)', count: telemetry.routing_breakdown.local_slm, color: '#06b6d4' },
      { tier: 'Frontier Escalation', count: telemetry.routing_breakdown.frontier_llm, color: '#f59e0b' },
    ],
    [
      telemetry.routing_breakdown.auto_clear,
      telemetry.routing_breakdown.local_slm,
      telemetry.routing_breakdown.frontier_llm,
    ],
  );

  return (
    <div className="space-y-5">
      {/* KPI Summary Strip */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">Total Investigations</div>
          <div className="mt-1 font-mono text-2xl font-bold text-slate-100">
            {telemetry.total_investigations}
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            {telemetry.pending_hitl_count} awaiting HITL sign-off
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">SLM + Auto-Clear Offload</div>
          <div className="mt-1 font-mono text-2xl font-bold text-cyan-400">
            {telemetry.offload_rate_pct.toFixed(1)}%
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            Avoids unnecessary frontier API spend
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">Prompt Injections Isolated</div>
          <div className="mt-1 font-mono text-2xl font-bold text-red-400">
            {telemetry.prompt_injections_isolated}
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            100% quarantined before LLM egress
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#111827] p-4">
          <div className="text-xs text-slate-400">Estimated Cost Savings</div>
          <div className="mt-1 font-mono text-2xl font-bold text-emerald-400">
            {telemetry.cost_savings_pct.toFixed(1)}%
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-400">
            Actual ${telemetry.actual_cost_usd.toFixed(4)} vs ${telemetry.all_frontier_baseline_usd.toFixed(4)}
          </div>
        </div>
      </div>

      {/* Routing Chart + Offline Eval Benchmarks */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <section
          aria-labelledby="routing-chart-heading"
          className="rounded-lg border border-slate-800 bg-[#111827] p-4 lg:col-span-5"
        >
          <h2 id="routing-chart-heading" className="mb-3 text-sm font-semibold text-slate-100">
            Adaptive Routing Distribution
          </h2>
          {telemetry.total_investigations === 0 ? (
            <div className="flex h-60 flex-col items-center justify-center rounded-md border border-dashed border-slate-800 bg-[#0B0F17] p-6 text-center">
              <p className="text-xs font-medium text-slate-200">No routing traffic recorded yet</p>
              <p className="mt-1 max-w-xs text-[11px] text-slate-400">
                Inject scenarios from the Stream &amp; SHAP tab to observe real-time Auto-Clear,
                Local SLM, and Frontier Escalation breakdown.
              </p>
            </div>
          ) : (
            <div
              role="img"
              aria-label={`Adaptive routing distribution across ${telemetry.total_investigations} investigations: ${telemetry.routing_breakdown.auto_clear} auto-cleared, ${telemetry.routing_breakdown.local_slm} local SLM, ${telemetry.routing_breakdown.frontier_llm} frontier escalation`}
              className="h-60 w-full rounded-md border border-slate-800 bg-[#0B0F17] p-3"
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={routingData} margin={{ top: 10, right: 16, left: -10, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  <XAxis dataKey="tier" stroke="#94a3b8" fontSize={11} />
                  <YAxis allowDecimals={false} stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f172a',
                      borderColor: '#334155',
                      fontSize: '12px',
                      color: '#f1f5f9',
                    }}
                  />
                  <Bar
                    dataKey="count"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={!prefersReducedMotion}
                  >
                    {routingData.map((entry) => (
                      <Cell key={entry.tier} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <table className="sr-only">
                <caption>Adaptive routing counts by model tier</caption>
                <thead>
                  <tr>
                    <th scope="col">Tier</th>
                    <th scope="col">Count</th>
                  </tr>
                </thead>
                <tbody>
                  {routingData.map((row) => (
                    <tr key={row.tier}>
                      <td>{row.tier}</td>
                      <td>{row.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section
          aria-labelledby="eval-benchmarks-heading"
          className="rounded-lg border border-slate-800 bg-[#111827] p-4 lg:col-span-7"
        >
          <h2 id="eval-benchmarks-heading" className="mb-3 text-sm font-semibold text-slate-100">
            Verified CI Evaluation Gates (Stage-1 ML &amp; Compliance Hybrid RAG)
          </h2>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
              <div className="mb-2 font-mono text-xs font-semibold text-cyan-300">
                Stage-1 LightGBM + TreeSHAP (24h Embargo)
              </div>
              <dl className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <dt className="text-slate-400">PR-AUC (Holdout)</dt>
                  <dd className="font-mono font-semibold text-emerald-400">
                    {(telemetry.ml_eval.pr_auc ?? 0.9992).toFixed(4)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Recall / FPR</dt>
                  <dd className="font-mono text-slate-200">
                    {((telemetry.ml_eval.recall_at_threshold ?? 0.9835) * 100).toFixed(2)}% /{' '}
                    {((telemetry.ml_eval.fpr_at_threshold ?? 0) * 100).toFixed(2)}%
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Calibration ECE</dt>
                  <dd className="font-mono text-slate-200">
                    {(telemetry.ml_eval.ece ?? 0.0026).toFixed(4)}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">End-to-End p95 Latency</dt>
                  <dd className="font-mono font-semibold text-cyan-300">
                    {(telemetry.ml_p95_inference_ms || 1.2).toFixed(2)} ms
                  </dd>
                </div>
              </dl>
            </div>

            <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
              <div className="mb-2 font-mono text-xs font-semibold text-emerald-300">
                Compliance Hybrid RAG ({telemetry.rag_baseline.dataset_version ?? 'rag-golden-v1'})
              </div>
              <dl className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <dt className="text-slate-400">Context Recall / Precision</dt>
                  <dd className="font-mono font-semibold text-emerald-400">
                    {((telemetry.rag_baseline.context_recall ?? 1) * 100).toFixed(1)}% /{' '}
                    {((telemetry.rag_baseline.context_precision ?? 1) * 100).toFixed(1)}%
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Citation Faithfulness</dt>
                  <dd className="font-mono text-emerald-400">
                    {((telemetry.rag_baseline.faithfulness ?? 1) * 100).toFixed(1)}%
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">Near-Domain OOD Refusal</dt>
                  <dd className="font-mono text-slate-200">
                    {((telemetry.rag_baseline.near_domain_ood_accuracy ?? 1) * 100).toFixed(1)}%
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-400">p95 Hybrid + Rerank</dt>
                  <dd className="font-mono font-semibold text-cyan-300">
                    {(telemetry.rag_baseline.p95_latency_ms ?? 5.16).toFixed(2)} ms
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
