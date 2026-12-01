import {
  Component,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ErrorInfo,
  type KeyboardEvent,
  type ReactNode,
} from 'react';
import {
  Activity,
  BarChart3,
  GitBranch,
  RefreshCw,
  Shield,
  UserCheck,
} from 'lucide-react';
import { TransactionStreamView } from './components/TransactionStreamView';
import {
  ApiError,
  checkApiHealth,
  fetchCases,
  fetchScenarios,
  fetchTelemetry,
  isAbortError,
  streamScenarioInvestigation,
  submitHitlDecision,
} from './services/api';
import {
  FALLBACK_SCENARIOS,
  applyOfflineHitl,
  buildOfflineCase,
  computeOfflineTelemetry,
} from './services/offlineSandbox';
import type {
  ActiveGraphNode,
  DemoScenario,
  HitlDecisionType,
  InvestigationCase,
  TelemetrySummary,
  VerdictType,
  WorkbenchTab,
} from './types';

const AgentGraphView = lazy(() =>
  import('./components/AgentGraphView').then((m) => ({ default: m.AgentGraphView })),
);
const HitlQueueView = lazy(() =>
  import('./components/HitlQueueView').then((m) => ({ default: m.HitlQueueView })),
);
const TelemetryView = lazy(() =>
  import('./components/TelemetryView').then((m) => ({ default: m.TelemetryView })),
);

function PanelSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex h-64 items-center justify-center rounded-lg border border-slate-800 bg-[#111827] text-xs font-mono text-slate-400"
    >
      Loading Mission-Control panel…
    </div>
  );
}

interface ErrorBoundaryProps {
  children: ReactNode;
  resetKey?: string;
  compact?: boolean;
}

class WorkbenchErrorBoundary extends Component<
  ErrorBoundaryProps,
  { hasError: boolean; errorMessage: string }
> {
  state = { hasError: false, errorMessage: '' };

  static getDerivedStateFromError(error: Error): { hasError: boolean; errorMessage: string } {
    return { hasError: true, errorMessage: error.message };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: '' });
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Workbench render error:', error.message, info.componentStack);
  }

  render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className={`${this.props.compact ? 'p-5' : 'm-8 p-6'} rounded-lg border border-red-800 bg-red-950/40 text-sm text-red-200`}
        >
          <p className="font-semibold text-red-100">
            ClearGuard AI Workbench encountered a rendering error.
          </p>
          {this.state.errorMessage && (
            <p className="mt-1 font-mono text-xs text-red-300">{this.state.errorMessage}</p>
          )}
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, errorMessage: '' })}
            className="mt-3 rounded bg-red-800 px-3 py-1.5 text-xs font-semibold text-slate-100 hover:bg-red-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-400"
          >
            Retry View
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

const TABS: Array<{ id: WorkbenchTab; label: string; icon: typeof Activity }> = [
  { id: 'stream', label: 'Stream & SHAP', icon: Activity },
  { id: 'graph', label: 'Agent Graph & MCP', icon: GitBranch },
  { id: 'hitl', label: 'HITL Queue', icon: UserCheck },
  { id: 'telemetry', label: 'Telemetry & Evals', icon: BarChart3 },
];

function abortableDelay(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export function App() {
  const [activeTab, setActiveTab] = useState<WorkbenchTab>('stream');
  const [apiOnline, setApiOnline] = useState(false);
  const [scenarios, setScenarios] = useState<DemoScenario[]>(FALLBACK_SCENARIOS);
  const [cases, setCases] = useState<InvestigationCase[]>([]);
  const [selectedThreadId, setSelectedThreadId] = useState<string | null>(null);
  const [liveTelemetry, setLiveTelemetry] = useState<TelemetrySummary>(() =>
    computeOfflineTelemetry([]),
  );
  const [runningScenarioId, setRunningScenarioId] = useState<string | null>(null);
  const [activeNode, setActiveNode] = useState<ActiveGraphNode>('idle');
  const [statusMessage, setStatusMessage] = useState('Ready — inject a clearing scenario to begin.');

  const hydrateAbortRef = useRef<AbortController | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const hitlAbortRef = useRef<AbortController | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  // Pure derived telemetry: offline mode never mutates state inside setCases updaters
  const telemetry = useMemo(
    () => (apiOnline ? liveTelemetry : computeOfflineTelemetry(cases)),
    [apiOnline, liveTelemetry, cases],
  );

  const hydrateFromBackend = useCallback(async () => {
    hydrateAbortRef.current?.abort();
    const controller = new AbortController();
    hydrateAbortRef.current = controller;
    const { signal } = controller;

    try {
      const online = await checkApiHealth(signal);
      if (signal.aborted) return;
      setApiOnline(online);
      if (!online) {
        setStatusMessage('Offline Sandbox Mode active — start FastAPI orchestrator for live SSE.');
        return;
      }

      const [scens, liveCases, telem] = await Promise.all([
        fetchScenarios(signal),
        fetchCases(signal),
        fetchTelemetry(signal),
      ]);
      if (signal.aborted) return;

      setScenarios(scens);
      setCases(liveCases);
      setLiveTelemetry(telem);
      if (liveCases[0]) {
        setSelectedThreadId((prev) => prev ?? liveCases[0]?.thread_id ?? null);
      }
      setStatusMessage('Connected to live ClearGuard AI FastAPI Orchestrator.');
    } catch (err) {
      if (isAbortError(err) || signal.aborted) return;
      setApiOnline(false);
      setStatusMessage('Offline Sandbox Mode active — backend unreachable.');
    }
  }, []);

  useEffect(() => {
    void hydrateFromBackend();
    return () => {
      hydrateAbortRef.current?.abort();
      streamAbortRef.current?.abort();
      hitlAbortRef.current?.abort();
    };
  }, [hydrateFromBackend]);

  const selectedCase =
    cases.find((c) => c.thread_id === selectedThreadId) ?? cases[0] ?? null;

  const pendingHitlCount = cases.filter((c) => c.case_status === 'pending_approval').length;

  const handleTabKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const len = TABS.length;
    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % len;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + len) % len;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = len - 1;

    if (nextIdx !== null) {
      e.preventDefault();
      const nextTab = TABS[nextIdx];
      if (nextTab) {
        setActiveTab(nextTab.id);
        tabRefs.current[nextIdx]?.focus();
      }
    }
  };

  const handleTriggerScenario = async (scenario: DemoScenario) => {
    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;

    setRunningScenarioId(scenario.scenario_id);
    setActiveNode('guardrail_triage');
    setStatusMessage(`Running LangGraph investigation for ${scenario.title}...`);

    if (apiOnline) {
      try {
        await streamScenarioInvestigation(
          scenario.scenario_id,
          {
            onNodeChange: (node) => setActiveNode(node),
            onStatusText: (msg) => setStatusMessage(msg),
            onCaseComplete: (finalCase) => {
              setCases((prev) => [
                finalCase,
                ...prev.filter((c) => c.thread_id !== finalCase.thread_id),
              ]);
              setSelectedThreadId(finalCase.thread_id);
              setStatusMessage(
                `${finalCase.case_ref} finished with status=${finalCase.case_status} (${finalCase.verdict}).`,
              );
            },
          },
          controller.signal,
        );
        // Isolate telemetry refresh so a transient metric error never masks a completed case
        try {
          const telem = await fetchTelemetry(controller.signal);
          if (!controller.signal.aborted) {
            setLiveTelemetry(telem);
          }
        } catch {
          // Non-fatal: case is already stored in state
        }
      } catch (err) {
        if (!isAbortError(err) && !controller.signal.aborted) {
          setStatusMessage(
            err instanceof Error ? `Error: ${err.message}` : 'Investigation stream failed.',
          );
        }
      } finally {
        if (streamAbortRef.current === controller) {
          setRunningScenarioId(null);
        }
      }
      return;
    }

    // Offline interactive sandbox simulation with abort-safe realistic node progression
    try {
      const isBenign = scenario.expected_typology === 'none';
      await abortableDelay(160, controller.signal);
      if (!isBenign) {
        setActiveNode('mcp_investigator');
        await abortableDelay(180, controller.signal);
        setActiveNode('compliance_rag');
        await abortableDelay(180, controller.signal);
        setActiveNode('sar_drafter');
        await abortableDelay(180, controller.signal);
        setActiveNode('stage_actions');
        await abortableDelay(160, controller.signal);
        setActiveNode('hitl_approval_gate');
      } else {
        setActiveNode('completed');
      }

      if (controller.signal.aborted) return;
      const simulated = buildOfflineCase(scenario);
      setCases((prev) => [simulated, ...prev]);
      setSelectedThreadId(simulated.thread_id);
      setStatusMessage(
        `[Sandbox] ${simulated.case_ref} reached status=${simulated.case_status} (${simulated.verdict}).`,
      );
    } catch (err) {
      if (!isAbortError(err)) {
        setStatusMessage('Sandbox simulation interrupted.');
      }
    } finally {
      if (streamAbortRef.current === controller) {
        setRunningScenarioId(null);
      }
    }
  };

  const handleHitlDecision = async (params: {
    threadId: string;
    decision: HitlDecisionType;
    reviewerId: string;
    notes: string;
    overrideVerdict?: VerdictType;
    authToken?: string;
  }) => {
    if (apiOnline) {
      hitlAbortRef.current?.abort();
      const controller = new AbortController();
      hitlAbortRef.current = controller;

      try {
        const updated = await submitHitlDecision(params, controller.signal);
        setCases((prev) => prev.map((c) => (c.thread_id === updated.thread_id ? updated : c)));
        setActiveNode('completed');
        setStatusMessage(
          `Checkpoint ${updated.case_ref} resumed: ${params.decision} -> ${updated.case_status}.`,
        );
        try {
          const telem = await fetchTelemetry(controller.signal);
          if (!controller.signal.aborted) {
            setLiveTelemetry(telem);
          }
        } catch {
          // Non-fatal: HITL checkpoint already committed
        }
      } catch (err) {
        // On 409 Conflict (already resumed), resync cases so stale pending controls clear
        if (err instanceof ApiError && err.status === 409) {
          try {
            const refreshed = await fetchCases(controller.signal);
            setCases(refreshed);
          } catch {
            // Ignore secondary refresh error
          }
        }
        throw err;
      }
      return;
    }

    setCases((prev) =>
      prev.map((c) =>
        c.thread_id === params.threadId
          ? applyOfflineHitl(c, params.decision, params.reviewerId, params.notes, params.overrideVerdict)
          : c,
      ),
    );
    setActiveNode('completed');
    setStatusMessage(`[Sandbox] Resumed checkpoint (${params.decision}).`);
  };

  return (
    <WorkbenchErrorBoundary>
      <div className="min-h-screen bg-[#0B0F17] text-slate-100">
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:bg-cyan-500 focus:px-3 focus:py-2 focus:text-xs focus:font-semibold focus:text-slate-950"
        >
          Skip to main content
        </a>

        {/* Top Operations Header */}
        <header className="border-b border-slate-800 bg-[#111827]">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-md bg-cyan-500/15 text-cyan-400">
                <Shield className="h-5 w-5" aria-hidden="true" />
              </div>
              <div>
                <h1 className="text-base font-bold tracking-tight text-slate-100">
                  ClearGuard AI <span className="font-normal text-slate-400">/ Mission Control</span>
                </h1>
                <p className="text-[11px] text-slate-400">
                  LightGBM + TreeSHAP · MCP v2 Ledger · Hybrid pgvector RAG · LangGraph HITL
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] ${
                  apiOnline
                    ? 'border-emerald-700 bg-emerald-950/60 text-emerald-300'
                    : 'border-amber-700 bg-amber-950/60 text-amber-300'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${apiOnline ? 'bg-emerald-400' : 'bg-amber-400'}`}
                  aria-hidden="true"
                />
                {apiOnline ? 'LIVE API' : 'OFFLINE SANDBOX'}
              </span>
              <button
                type="button"
                onClick={() => void hydrateFromBackend()}
                aria-label="Sync and reconnect to orchestrator backend"
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Sync
              </button>
            </div>
          </div>

          {/* Accessible Tablist Navigation with WCAG 2.2 Roving Tabindex */}
          <nav
            aria-label="Mission-Control navigation"
            className="mx-auto flex max-w-7xl items-center justify-between gap-4 overflow-x-auto px-4 sm:px-6"
          >
            <div role="tablist" aria-label="Mission-Control views" className="flex gap-1">
              {TABS.map((tab, idx) => {
                const Icon = tab.icon;
                const isActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    ref={(el) => {
                      tabRefs.current[idx] = el;
                    }}
                    id={`tab-${tab.id}`}
                    role="tab"
                    type="button"
                    tabIndex={isActive ? 0 : -1}
                    aria-selected={isActive}
                    aria-controls={`panel-${tab.id}`}
                    onClick={() => setActiveTab(tab.id)}
                    onKeyDown={(e) => handleTabKeyDown(e, idx)}
                    className={`inline-flex items-center gap-1.5 border-b-2 px-3 py-2.5 text-xs font-medium whitespace-nowrap transition-colors focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-cyan-400 ${
                      isActive
                        ? 'border-cyan-400 text-cyan-300'
                        : 'border-transparent text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                    {tab.label}
                    {tab.id === 'hitl' && pendingHitlCount > 0 && (
                      <span className="ml-1 rounded-full bg-amber-500 px-1.5 py-0.2 font-mono text-[10px] font-bold text-slate-950">
                        {pendingHitlCount}
                        <span className="sr-only"> pending approvals</span>
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div
              role="status"
              aria-live="polite"
              aria-atomic="true"
              className="sr-only font-mono text-[11px] text-slate-400 md:not-sr-only md:truncate"
            >
              {statusMessage}
            </div>
          </nav>
        </header>

        {/* Active View Tabpanel with Panel-Scoped Error Boundary & Lazy Code-Splitting */}
        <main id="main-content" className="mx-auto max-w-7xl px-4 py-5 sm:px-6">
          <div
            id={`panel-${activeTab}`}
            role="tabpanel"
            aria-labelledby={`tab-${activeTab}`}
            tabIndex={0}
            className="focus-visible:outline-none"
          >
            <WorkbenchErrorBoundary resetKey={activeTab} compact>
              <Suspense fallback={<PanelSkeleton />}>
                {activeTab === 'stream' && (
                  <TransactionStreamView
                    scenarios={scenarios}
                    cases={cases}
                    selectedCase={selectedCase}
                    runningScenarioId={runningScenarioId}
                    onTriggerScenario={(s) => void handleTriggerScenario(s)}
                    onSelectCase={(item) => setSelectedThreadId(item.thread_id)}
                    onJumpToGraph={() => setActiveTab('graph')}
                    onJumpToHitl={() => setActiveTab('hitl')}
                  />
                )}
                {activeTab === 'graph' && (
                  <AgentGraphView selectedCase={selectedCase} activeNode={activeNode} />
                )}
                {activeTab === 'hitl' && (
                  <HitlQueueView
                    cases={cases}
                    selectedCase={selectedCase}
                    apiOnline={apiOnline}
                    onSelectCase={(item) => setSelectedThreadId(item.thread_id)}
                    onSubmitDecision={handleHitlDecision}
                  />
                )}
                {activeTab === 'telemetry' && <TelemetryView telemetry={telemetry} />}
              </Suspense>
            </WorkbenchErrorBoundary>
          </div>
        </main>
      </div>
    </WorkbenchErrorBoundary>
  );
}

export default App;
