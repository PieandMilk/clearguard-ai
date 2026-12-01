import '@xyflow/react/dist/style.css';
import { useMemo } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import { BookOpen, Clock, Lock, ShieldCheck, Terminal } from 'lucide-react';
import type { ActiveGraphNode, InvestigationCase } from '../types';
import { useReducedMotion } from '../utils/security';

interface AgentGraphViewProps {
  selectedCase: InvestigationCase | null;
  activeNode: ActiveGraphNode;
}

const NODE_META: Array<{
  id: Exclude<ActiveGraphNode, 'idle' | 'completed'>;
  title: string;
  subtitle: string;
  x: number;
  y: number;
}> = [
  { id: 'guardrail_triage', title: '1. Guardrail & Triage', subtitle: 'LightGBM + TreeSHAP', x: 20, y: 90 },
  { id: 'mcp_investigator', title: '2. MCP Investigator', subtitle: '4 Read-Only Tools (RO)', x: 240, y: 20 },
  { id: 'compliance_rag', title: '3. Compliance RAG', subtitle: 'BM25 + pgvector + Rerank', x: 460, y: 20 },
  { id: 'sar_drafter', title: '4. SAR Drafter', subtitle: 'SLM / Frontier Router', x: 240, y: 170 },
  { id: 'stage_actions', title: '5. Stage Actions', subtitle: 'MCP Stager (Pending)', x: 460, y: 170 },
  { id: 'hitl_approval_gate', title: '6. HITL Interrupt Gate', subtitle: 'Durable Checkpoint', x: 680, y: 95 },
];

const EDGE_PAIRS: ReadonlyArray<readonly [string, string]> = [
  ['guardrail_triage', 'mcp_investigator'],
  ['mcp_investigator', 'compliance_rag'],
  ['compliance_rag', 'sar_drafter'],
  ['sar_drafter', 'stage_actions'],
  ['stage_actions', 'hitl_approval_gate'],
];

const PRO_OPTIONS = { hideAttribution: true } as const;

export function AgentGraphView({ selectedCase, activeNode }: AgentGraphViewProps) {
  const prefersReducedMotion = useReducedMotion();

  const executedNodes = useMemo(
    () => new Set((selectedCase?.trace_spans ?? []).map((s) => s.node)),
    [selectedCase?.trace_spans],
  );

  const nodes: Node[] = useMemo(
    () =>
      NODE_META.map((meta) => {
        const isActive = activeNode === meta.id;
        const isDone = executedNodes.has(meta.id);
        const isPausedHitl =
          meta.id === 'hitl_approval_gate' && selectedCase?.case_status === 'pending_approval';

        const borderColor = isPausedHitl
          ? '#f59e0b'
          : isActive
            ? '#06b6d4'
            : isDone
              ? '#10b981'
              : '#334155';

        const bgColor = isPausedHitl
          ? '#451a03'
          : isActive
            ? '#083344'
            : isDone
              ? '#052e2b'
              : '#111827';

        return {
          id: meta.id,
          position: { x: meta.x, y: meta.y },
          data: {
            label: (
              <div className="px-1 py-0.5 text-left">
                <div className="text-[12px] font-semibold text-slate-100">{meta.title}</div>
                <div className="text-[10px] text-slate-300">{meta.subtitle}</div>
              </div>
            ),
          },
          style: {
            width: 185,
            borderRadius: 8,
            border: `1.5px solid ${borderColor}`,
            background: bgColor,
            color: '#f1f5f9',
            padding: 8,
          },
        };
      }),
    [activeNode, executedNodes, selectedCase?.case_status],
  );

  const edges: Edge[] = useMemo(
    () =>
      EDGE_PAIRS.map(([source, target]) => {
        const active =
          activeNode === target || (executedNodes.has(source) && executedNodes.has(target));
        return {
          id: `${source}->${target}`,
          source,
          target,
          animated: !prefersReducedMotion && activeNode === target,
          markerEnd: { type: MarkerType.ArrowClosed, color: active ? '#06b6d4' : '#475569' },
          style: { stroke: active ? '#06b6d4' : '#475569', strokeWidth: active ? 2 : 1.5 },
        };
      }),
    [activeNode, executedNodes, prefersReducedMotion],
  );

  return (
    <div className="space-y-5">
      {/* Live React Flow Graph */}
      <section
        aria-labelledby="langgraph-topology-heading"
        className="rounded-lg border border-slate-800 bg-[#111827] p-4"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 id="langgraph-topology-heading" className="text-sm font-semibold text-slate-100">
              Stateful LangGraph Multi-Agent Execution Topology
            </h2>
            <p className="text-xs text-slate-400">
              Bounded state machine (recursion_limit=10) with deterministic taint invariants &amp; durable interrupt() checkpoints
            </p>
          </div>
          {selectedCase && (
            <span className="rounded border border-slate-700 bg-[#0B0F17] px-2.5 py-1 font-mono text-xs text-cyan-300">
              {selectedCase.case_ref} · thread={selectedCase.thread_id}
            </span>
          )}
        </div>

        <div
          role="region"
          aria-label="LangGraph node execution diagram"
          className="h-72 w-full overflow-hidden rounded-md border border-slate-800 bg-[#0B0F17]"
        >
          <ReactFlow
            nodes={nodes}
            edges={edges}
            fitView
            nodesDraggable={false}
            nodesConnectable={false}
            proOptions={PRO_OPTIONS}
          >
            <Background color="#1e293b" gap={18} />
            <Controls showInteractive={false} />
          </ReactFlow>
        </div>

        {/* Screen-reader execution state summary */}
        <ol className="sr-only">
          {NODE_META.map((meta) => {
            const state =
              meta.id === 'hitl_approval_gate' && selectedCase?.case_status === 'pending_approval'
                ? 'paused awaiting HITL approval'
                : activeNode === meta.id
                  ? 'currently executing'
                  : executedNodes.has(meta.id)
                    ? 'completed'
                    : 'not executed';
            return (
              <li key={meta.id}>
                {meta.title} ({meta.subtitle}): {state}
              </li>
            );
          })}
        </ol>
      </section>

      {/* Bottom 2-column inspector: MCP Tool Calls + Grounded Compliance Citations */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section
          aria-labelledby="mcp-inspector-heading"
          className="rounded-lg border border-slate-800 bg-[#111827] p-4"
        >
          <div className="mb-3 flex items-center gap-2">
            <Terminal className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            <h2 id="mcp-inspector-heading" className="text-sm font-semibold text-slate-100">
              MCP Ledger Tool Audit Log ({selectedCase?.mcp_calls.length ?? 0})
            </h2>
          </div>

          {!selectedCase || selectedCase.mcp_calls.length === 0 ? (
            <p className="text-xs text-slate-400">
              {selectedCase?.routing_tier === 'auto_clear'
                ? 'Transaction auto-cleared at Stage-1 — zero MCP calls required.'
                : 'Trigger an escalated scenario to inspect live read-only & staged-write MCP tool calls.'}
            </p>
          ) : (
            <ul className="space-y-2">
              {selectedCase.mcp_calls.map((call, idx) => (
                <li
                  key={`${call.tool_name}-${idx}`}
                  className="rounded-md border border-slate-800 bg-[#0B0F17] p-2.5 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-slate-100">{call.tool_name}</span>
                    <div className="flex items-center gap-2">
                      <span
                        className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] ${
                          call.access_mode === 'read_only'
                            ? 'bg-cyan-950 text-cyan-300'
                            : 'bg-amber-950 text-amber-300'
                        }`}
                      >
                        <Lock className="h-2.5 w-2.5" aria-hidden="true" />
                        {call.access_mode}
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        {call.duration_ms.toFixed(1)} ms
                      </span>
                    </div>
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-slate-400">
                    {call.summary}
                    {call.sanitization_events > 0
                      ? ` · sanitized=${call.sanitization_events}`
                      : ''}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section
          aria-labelledby="rag-citations-heading"
          className="rounded-lg border border-slate-800 bg-[#111827] p-4"
        >
          <div className="mb-3 flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-emerald-400" aria-hidden="true" />
              <h2 id="rag-citations-heading" className="text-sm font-semibold text-slate-100">
                Hybrid RAG Compliance Citations ({selectedCase?.policy_citations.length ?? 0})
              </h2>
            </div>
            {selectedCase && (
              <span className="inline-flex items-center gap-1 rounded bg-emerald-950 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
                <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                Faithfulness: {(selectedCase.citation_faithfulness * 100).toFixed(0)}%
              </span>
            )}
          </div>

          {!selectedCase || selectedCase.policy_citations.length === 0 ? (
            <p className="text-xs text-slate-400">
              No Compliance SOP chunks retrieved for the current selection.
            </p>
          ) : (
            <ul className="space-y-2.5">
              {selectedCase.policy_citations.map((cite) => (
                <li
                  key={cite.citation_key}
                  className="rounded-md border border-slate-800 bg-[#0B0F17] p-2.5 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-emerald-300">
                      {cite.citation_key}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">
                      rerank={cite.rerank_score.toFixed(2)} · bm25={cite.bm25_score.toFixed(1)} · dense=
                      {cite.dense_score.toFixed(2)}
                    </span>
                  </div>
                  <p className="mt-1 font-medium text-slate-200">{cite.title}</p>
                  <p className="mt-1 line-clamp-2 text-[11px] text-slate-400">{cite.content}</p>
                </li>
              ))}
            </ul>
          )}

          {/* OTel Trace Span Waterfall */}
          {selectedCase && selectedCase.trace_spans.length > 0 && (
            <div className="mt-4 border-t border-slate-800 pt-3">
              <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-300">
                <Clock className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                OpenTelemetry Span Waterfall
              </div>
              <div className="space-y-1.5">
                {selectedCase.trace_spans.map((span, idx) => (
                  <div
                    key={`${span.span_name}-${idx}`}
                    className="flex items-center justify-between rounded bg-[#0B0F17] px-2 py-1 font-mono text-[11px]"
                  >
                    <span className="text-slate-300">{span.span_name}</span>
                    <span className="text-cyan-400">{span.duration_ms.toFixed(2)} ms</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
