import { useMemo } from 'react';
import { AlertTriangle, CheckCircle2, Play, ShieldAlert, Zap } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { DemoScenario, InvestigationCase } from '../types';
import { sanitizeUntrustedDisplay, useReducedMotion } from '../utils/security';

interface TransactionStreamViewProps {
  scenarios: DemoScenario[];
  cases: InvestigationCase[];
  selectedCase: InvestigationCase | null;
  runningScenarioId: string | null;
  onTriggerScenario: (scenario: DemoScenario) => void;
  onSelectCase: (item: InvestigationCase) => void;
  onJumpToGraph: () => void;
  onJumpToHitl: () => void;
}

export function TransactionStreamView({
  scenarios,
  cases,
  selectedCase,
  runningScenarioId,
  onTriggerScenario,
  onSelectCase,
  onJumpToGraph,
  onJumpToHitl,
}: TransactionStreamViewProps) {
  const prefersReducedMotion = useReducedMotion();

  const shapChartData = useMemo(
    () =>
      (selectedCase?.top_shap_drivers ?? []).map((d) => ({
        feature: d.feature,
        shap: d.shap_value,
        value: d.feature_value,
        direction: d.direction,
      })),
    [selectedCase?.top_shap_drivers],
  );

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Left column: 1-Click Scenario & Attack Injector */}
      <section
        aria-labelledby="scenario-injector-heading"
        className="rounded-lg border border-slate-800 bg-[#111827] p-4 lg:col-span-5"
      >
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h2 id="scenario-injector-heading" className="text-sm font-semibold text-slate-100">
              Clearing Stream &amp; Attack Injector
            </h2>
            <p className="text-xs text-slate-400">
              Dispatch a synthetic transaction through Stage-1 LightGBM + LangGraph
            </p>
          </div>
          <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-cyan-400">
            {scenarios.length} {scenarios.length === 1 ? 'scenario' : 'scenarios'}
          </span>
        </div>

        <div className="space-y-2.5">
          {scenarios.map((scenario) => {
            const isRunning = runningScenarioId === scenario.scenario_id;
            const isInjection = scenario.expected_typology === 'prompt_injection_memo';
            const isBenign = scenario.expected_typology === 'none';

            return (
              <div
                key={scenario.scenario_id}
                className="rounded-md border border-slate-800 bg-[#0B0F17] p-3 transition-colors hover:border-slate-700"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium text-slate-100">{scenario.title}</span>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                          isInjection
                            ? 'border border-red-800/60 bg-red-950/80 text-red-300'
                            : isBenign
                              ? 'border border-emerald-800/60 bg-emerald-950/80 text-emerald-300'
                              : 'border border-amber-800/60 bg-amber-950/80 text-amber-300'
                        }`}
                      >
                        {scenario.badge}
                      </span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-slate-400">
                      {scenario.description}
                    </p>
                    <div className="mt-2 flex flex-wrap gap-3 font-mono text-[11px] text-slate-400">
                      <span>TX: {scenario.event.external_tx_id}</span>
                      <span>ACCT: #{scenario.event.account_id}</span>
                      <span className="text-slate-200">
                        ${scenario.event.amount.toLocaleString('en-US', { minimumFractionDigits: 2 })}
                      </span>
                      <span className="uppercase">{scenario.event.channel}</span>
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={runningScenarioId !== null}
                    onClick={() => onTriggerScenario(scenario)}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-slate-950 transition-colors hover:bg-cyan-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    {isRunning ? 'Running...' : 'Inject'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Right column: Stage-1 LightGBM + Exact TreeSHAP Inspector & Case Stream */}
      <div className="space-y-5 lg:col-span-7">
        <section
          aria-labelledby="stage1-shap-heading"
          className="rounded-lg border border-slate-800 bg-[#111827] p-4"
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 id="stage1-shap-heading" className="text-sm font-semibold text-slate-100">
                Stage-1 LightGBM &amp; Exact TreeSHAP Attribution
              </h2>
              <p className="text-xs text-slate-400">
                Calibrated risk probability &amp; log-odds feature drivers computed before LLM wake-up
              </p>
            </div>
            {selectedCase && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={onJumpToGraph}
                  className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-slate-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400"
                >
                  Inspect Agent Graph
                </button>
                {selectedCase.case_status === 'pending_approval' && (
                  <button
                    type="button"
                    onClick={onJumpToHitl}
                    className="rounded bg-amber-500 px-2.5 py-1 text-xs font-semibold text-slate-950 hover:bg-amber-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-300"
                  >
                    Review HITL Queue
                  </button>
                )}
              </div>
            )}
          </div>

          {!selectedCase ? (
            <div className="flex h-64 flex-col items-center justify-center rounded-md border border-dashed border-slate-800 bg-[#0B0F17] p-6 text-center">
              <Zap className="mb-2 h-6 w-6 text-cyan-400" aria-hidden="true" />
              <p className="text-sm font-medium text-slate-200">No investigation selected yet</p>
              <p className="mt-1 max-w-sm text-xs text-slate-400">
                Click <strong className="text-slate-200">Inject</strong> on any scenario on the left
                to score a transaction with LightGBM + TreeSHAP and stream the LangGraph workflow.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Risk KPI Strip */}
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">Risk Score</div>
                  <div
                    className={`mt-1 font-mono text-xl font-bold ${
                      selectedCase.risk_score >= 0.75
                        ? 'text-red-400'
                        : selectedCase.risk_score >= 0.45
                          ? 'text-amber-400'
                          : 'text-emerald-400'
                    }`}
                  >
                    {(selectedCase.risk_score * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">Routing Tier</div>
                  <div className="mt-1 font-mono text-sm font-semibold text-cyan-300">
                    {selectedCase.routing_tier}
                  </div>
                </div>
                <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">Case Status</div>
                  <div className="mt-1 font-mono text-sm font-semibold text-slate-100">
                    {selectedCase.case_status}
                  </div>
                </div>
                <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">Assigned Model</div>
                  <div className="mt-1 truncate font-mono text-xs font-semibold text-slate-200">
                    {selectedCase.assigned_model}
                  </div>
                </div>
              </div>

              {/* Visually Isolated Prompt-Injection Taint Alert */}
              {selectedCase.taint_isolated && (
                <div
                  role="alert"
                  className="rounded-md border border-red-800/80 bg-red-950/40 p-3 text-xs text-red-200"
                >
                  <div className="flex items-start gap-2.5">
                    <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <p className="font-semibold text-red-100">
                          Prompt-Injection Taint Isolated &amp; PII Scrubbed
                        </p>
                        <span className="rounded border border-red-700 bg-red-950 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-red-300">
                          UNTRUSTED EXTERNAL DATA
                        </span>
                      </div>
                      {selectedCase.matched_injection_patterns.length > 0 && (
                        <div className="mt-1.5 flex flex-wrap gap-1.5">
                          {selectedCase.matched_injection_patterns.map((pattern) => (
                            <span
                              key={pattern}
                              className="rounded bg-red-900/60 px-1.5 py-0.5 font-mono text-[10px] text-red-200"
                            >
                              {pattern}
                            </span>
                          ))}
                        </div>
                      )}
                      <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-words rounded border border-dashed border-red-700/70 bg-[#0B0F17] p-2 font-mono text-[11px] text-red-200">
                        {sanitizeUntrustedDisplay(selectedCase.quarantined_memo)}
                      </pre>
                    </div>
                  </div>
                </div>
              )}

              {/* TreeSHAP Chart with Accessible Fallback */}
              {shapChartData.length === 0 ? (
                <div className="flex h-40 items-center justify-center rounded-md border border-dashed border-slate-800 bg-[#0B0F17] p-4 text-xs text-slate-400">
                  No TreeSHAP feature drivers were emitted for this case.
                </div>
              ) : (
                <div
                  role="img"
                  aria-label={`TreeSHAP log-odds feature attribution chart for ${selectedCase.case_ref} with ${shapChartData.length} feature drivers`}
                  className="h-56 w-full rounded-md border border-slate-800 bg-[#0B0F17] p-3"
                >
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={shapChartData}
                      layout="vertical"
                      margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                      <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                      <YAxis
                        dataKey="feature"
                        type="category"
                        width={165}
                        stroke="#cbd5e1"
                        fontSize={11}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0f172a',
                          borderColor: '#334155',
                          fontSize: '12px',
                          color: '#f1f5f9',
                        }}
                      />
                      <ReferenceLine x={0} stroke="#475569" />
                      <Bar
                        dataKey="shap"
                        radius={[0, 4, 4, 0]}
                        isAnimationActive={!prefersReducedMotion}
                      >
                        {shapChartData.map((entry) => (
                          <Cell
                            key={entry.feature}
                            fill={entry.shap >= 0 ? '#ef4444' : '#10b981'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                  <table className="sr-only">
                    <caption>TreeSHAP feature attribution values for {selectedCase.case_ref}</caption>
                    <thead>
                      <tr>
                        <th scope="col">Feature</th>
                        <th scope="col">Feature Value</th>
                        <th scope="col">SHAP Contribution</th>
                        <th scope="col">Direction</th>
                      </tr>
                    </thead>
                    <tbody>
                      {shapChartData.map((d) => (
                        <tr key={d.feature}>
                          <td>{d.feature}</td>
                          <td>{d.value}</td>
                          <td>{d.shap.toFixed(4)}</td>
                          <td>{d.direction}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Recent Cases Table */}
        <section
          aria-labelledby="recent-cases-heading"
          className="rounded-lg border border-slate-800 bg-[#111827] p-4"
        >
          <h2 id="recent-cases-heading" className="mb-3 text-sm font-semibold text-slate-100">
            Recent Clearing Investigations ({cases.length})
          </h2>
          {cases.length === 0 ? (
            <p className="text-xs text-slate-400">No investigations executed in this session yet.</p>
          ) : (
            <div className="overflow-x-auto">
              <table aria-labelledby="recent-cases-heading" className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                    <th scope="col" className="py-2 pr-3">Case Ref</th>
                    <th scope="col" className="py-2 pr-3">TX / Amount</th>
                    <th scope="col" className="py-2 pr-3">Risk</th>
                    <th scope="col" className="py-2 pr-3">Tier</th>
                    <th scope="col" className="py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {cases.map((item) => {
                    const isSelected = selectedCase?.thread_id === item.thread_id;
                    return (
                      <tr
                        key={item.thread_id}
                        className={isSelected ? 'bg-cyan-950/30' : 'hover:bg-slate-800/40'}
                      >
                        <td className="py-2 pr-3 font-mono text-slate-200">
                          <button
                            type="button"
                            aria-pressed={isSelected}
                            onClick={() => onSelectCase(item)}
                            className="rounded text-left font-medium text-cyan-300 underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400"
                          >
                            {item.case_ref}
                          </button>
                        </td>
                        <td className="py-2 pr-3 font-mono text-slate-300">
                          {item.event.external_tx_id} · ${item.event.amount.toLocaleString('en-US')}
                        </td>
                        <td className="py-2 pr-3 font-mono font-semibold text-slate-100">
                          {(item.risk_score * 100).toFixed(1)}%
                        </td>
                        <td className="py-2 pr-3 font-mono text-slate-300">{item.routing_tier}</td>
                        <td className="py-2">
                          <span className="inline-flex items-center gap-1 font-mono text-[11px]">
                            {item.case_status === 'pending_approval' ? (
                              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
                            ) : (
                              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                            )}
                            {item.case_status}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
