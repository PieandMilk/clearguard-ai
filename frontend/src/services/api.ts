/** Typed HTTP & SSE client for the ClearGuard AI FastAPI Orchestrator. */

import type {
  ActiveGraphNode,
  DemoScenario,
  HitlDecisionType,
  InvestigationCase,
  TelemetrySummary,
  VerdictType,
} from '../types';
import { isInvestigationCase, isTelemetrySummary } from '../utils/security';

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, message: string, code = 'api_error') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

async function parseFastApiError(resp: Response): Promise<ApiError> {
  const raw = await resp.text().catch(() => '');
  let message = `HTTP ${resp.status}`;
  let code = `http_${resp.status}`;

  if (raw) {
    try {
      const parsed: unknown = JSON.parse(raw);
      if (typeof parsed === 'object' && parsed !== null) {
        const record = parsed as Record<string, unknown>;
        if (typeof record.message === 'string') {
          message = record.message;
        } else if (typeof record.detail === 'string') {
          message = record.detail;
        } else if (Array.isArray(record.detail) && record.detail.length > 0) {
          const first = record.detail[0] as Record<string, unknown> | undefined;
          const loc = Array.isArray(first?.loc) ? first.loc.join('.') : '';
          const msg = typeof first?.msg === 'string' ? first.msg : 'Validation failed';
          message = loc ? `${loc}: ${msg}` : msg;
          code = 'validation_error';
        }
        if (typeof record.error === 'string') {
          code = record.error;
        }
      }
    } catch {
      message = raw.slice(0, 160);
    }
  }

  return new ApiError(resp.status, message, code);
}

export async function checkApiHealth(signal?: AbortSignal): Promise<boolean> {
  try {
    const resp = await fetch(`${API_BASE}/healthz`, { signal });
    if (!resp.ok) return false;
    const data: unknown = await resp.json();
    return (
      typeof data === 'object' &&
      data !== null &&
      (data as Record<string, unknown>).status === 'ok'
    );
  } catch (err) {
    if (isAbortError(err) || signal?.aborted) {
      throw err;
    }
    return false;
  }
}

export async function fetchScenarios(signal?: AbortSignal): Promise<DemoScenario[]> {
  const resp = await fetch(`${API_BASE}/api/v1/scenarios`, { signal });
  if (!resp.ok) throw await parseFastApiError(resp);
  const data: unknown = await resp.json();
  if (!Array.isArray(data)) {
    throw new ApiError(500, 'Invalid scenarios payload from backend', 'invalid_payload');
  }
  return data as DemoScenario[];
}

export async function fetchCases(signal?: AbortSignal): Promise<InvestigationCase[]> {
  const resp = await fetch(`${API_BASE}/api/v1/cases`, { signal });
  if (!resp.ok) throw await parseFastApiError(resp);
  const data: unknown = await resp.json();
  if (!Array.isArray(data)) {
    throw new ApiError(500, 'Invalid cases payload from backend', 'invalid_payload');
  }
  return data.filter(isInvestigationCase);
}

export async function fetchTelemetry(signal?: AbortSignal): Promise<TelemetrySummary> {
  const resp = await fetch(`${API_BASE}/api/v1/telemetry/summary`, { signal });
  if (!resp.ok) throw await parseFastApiError(resp);
  const data: unknown = await resp.json();
  if (!isTelemetrySummary(data)) {
    throw new ApiError(500, 'Invalid telemetry payload from backend', 'invalid_payload');
  }
  return data;
}

export async function submitHitlDecision(
  params: {
    threadId: string;
    decision: HitlDecisionType;
    reviewerId: string;
    notes: string;
    overrideVerdict?: VerdictType;
    authToken?: string;
  },
  signal?: AbortSignal,
): Promise<InvestigationCase> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (params.authToken) {
    headers.Authorization = `Bearer ${params.authToken}`;
  }
  const resp = await fetch(
    `${API_BASE}/api/v1/cases/${encodeURIComponent(params.threadId)}/hitl`,
    {
      method: 'POST',
      headers,
      signal,
      body: JSON.stringify({
        decision: params.decision,
        reviewer_id: params.reviewerId,
        notes: params.notes,
        override_verdict: params.overrideVerdict ?? null,
      }),
    },
  );
  if (!resp.ok) {
    throw await parseFastApiError(resp);
  }
  const data: unknown = await resp.json();
  if (!isInvestigationCase(data)) {
    throw new ApiError(500, 'Invalid case response after HITL decision', 'invalid_payload');
  }
  return data;
}

export interface StreamHandlers {
  onNodeChange: (node: ActiveGraphNode) => void;
  onCaseComplete: (item: InvestigationCase) => void;
  onStatusText: (msg: string) => void;
}

function safeParseJson(raw: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed === 'object' && parsed !== null) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

export async function streamScenarioInvestigation(
  scenarioId: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
  threadId?: string,
): Promise<InvestigationCase> {
  handlers.onNodeChange('guardrail_triage');
  handlers.onStatusText(`Running Stage-1 LightGBM + TreeSHAP for ${scenarioId}…`);

  const resp = await fetch(`${API_BASE}/api/v1/investigations/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      scenario_id: scenarioId,
      ...(threadId ? { thread_id: threadId } : {}),
    }),
    signal,
  });

  if (!resp.ok || !resp.body) {
    throw await parseFastApiError(resp);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  signal?.addEventListener('abort', onAbort, { once: true });

  let buffer = '';
  let finalCase: InvestigationCase | null = null;

  const processFrame = (frame: string) => {
    const lines = frame.split(/\r?\n/);
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const dataStr = dataLines.join('\n');
    const payload = safeParseJson(dataStr);

    if (eventName === 'stage1_scored') {
      const routingTier = payload?.routing_tier;
      const taintIsolated = payload?.taint_isolated === true;
      if (routingTier === 'auto_clear' && !taintIsolated) {
        handlers.onNodeChange('completed');
        handlers.onStatusText('Stage-1 auto-cleared transaction with 0 LLM tokens.');
      } else {
        handlers.onNodeChange('mcp_investigator');
        handlers.onStatusText('Stage-1 scored. Calling MCP v2 Ledger & Hybrid RAG…');
      }
    } else if (eventName === 'mcp_evidence') {
      handlers.onNodeChange('compliance_rag');
      handlers.onStatusText('MCP v2 ledger evidence captured. Grounding Compliance SOPs…');
    } else if (eventName === 'rag_citations') {
      handlers.onNodeChange('sar_drafter');
      handlers.onStatusText('Compliance SOP citations verified. Drafting structured SAR…');
    } else if (eventName === 'llm_draft') {
      const verdict = payload?.verdict;
      if (verdict === 'legitimate') {
        handlers.onNodeChange('completed');
        handlers.onStatusText('SAR drafter verified legitimate activity. Closing case…');
      } else {
        handlers.onNodeChange('stage_actions');
        handlers.onStatusText('SAR drafted. Staging HITL enforcement actions via MCP…');
      }
    } else if (eventName === 'staged_actions') {
      handlers.onNodeChange('hitl_approval_gate');
      handlers.onStatusText('Staged actions queued. Pausing at LangGraph HITL checkpoint…');
    } else if (eventName === 'completed') {
      if (!isInvestigationCase(payload)) {
        throw new ApiError(500, 'Malformed completed case payload in SSE stream', 'invalid_payload');
      }
      finalCase = payload;
      handlers.onNodeChange(
        payload.case_status === 'pending_approval' ? 'hitl_approval_gate' : 'completed',
      );
      handlers.onCaseComplete(payload);
    } else if (eventName === 'error') {
      const errCode = typeof payload?.error === 'string' ? payload.error : 'stream_error';
      const errMsg =
        typeof payload?.message === 'string'
          ? payload.message
          : 'Orchestrator returned an error event during investigation';
      const status = errCode === 'conflict' ? 409 : 500;
      throw new ApiError(status, errMsg, errCode);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });

      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = done ? '' : (frames.pop() ?? '');

      for (const frame of frames) {
        if (frame.trim()) {
          processFrame(frame);
        }
      }

      if (done) break;
    }
  } finally {
    signal?.removeEventListener('abort', onAbort);
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }

  if (!finalCase) {
    throw new ApiError(500, 'SSE stream closed without completed case payload', 'incomplete_stream');
  }
  return finalCase;
}
