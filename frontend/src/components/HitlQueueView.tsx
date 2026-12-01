import { useEffect, useState, type FormEvent } from 'react';
import { AlertTriangle, CheckCircle2, KeyRound, ShieldAlert, UserCheck, XCircle } from 'lucide-react';
import { ApiError } from '../services/api';
import type { HitlDecisionType, InvestigationCase, VerdictType } from '../types';
import { isVerdictType, sanitizeUntrustedDisplay } from '../utils/security';

const REVIEWER_ID_PATTERN = /^[A-Za-z0-9_.-]{2,64}$/;
const DEFAULT_AUDIT_NOTES =
  'Verified SHAP drivers, MCP telemetry, and regulatory citations; approving staged controls.';

interface HitlQueueViewProps {
  cases: InvestigationCase[];
  selectedCase: InvestigationCase | null;
  apiOnline: boolean;
  onSelectCase: (item: InvestigationCase) => void;
  onSubmitDecision: (params: {
    threadId: string;
    decision: HitlDecisionType;
    reviewerId: string;
    notes: string;
    overrideVerdict?: VerdictType;
    authToken?: string;
  }) => Promise<void>;
}

interface FieldErrors {
  reviewerId?: string;
  notes?: string;
}

export function HitlQueueView({
  cases,
  selectedCase,
  apiOnline,
  onSelectCase,
  onSubmitDecision,
}: HitlQueueViewProps) {
  const pendingCases = cases.filter((c) => c.case_status === 'pending_approval');
  const activeCase =
    selectedCase && selectedCase.case_status === 'pending_approval'
      ? selectedCase
      : (pendingCases[0] ?? selectedCase);

  const [reviewerId, setReviewerId] = useState('analyst_kynn');
  const [notes, setNotes] = useState(DEFAULT_AUDIT_NOTES);
  const [overrideVerdict, setOverrideVerdict] = useState<VerdictType>('legitimate');
  // Memory-only compliance bearer token (never stored in localStorage/sessionStorage)
  const [authToken, setAuthToken] = useState('');
  const [showAuthField, setShowAuthField] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [submitError, setSubmitError] = useState<string | null>(null);

  // Reset case-specific validation and form state whenever analyst switches cases
  useEffect(() => {
    setFieldErrors({});
    setSubmitError(null);
    setOverrideVerdict('legitimate');
    setNotes(DEFAULT_AUDIT_NOTES);
  }, [activeCase?.thread_id]);

  const validateFields = (): FieldErrors => {
    const errors: FieldErrors = {};
    const trimmedReviewer = reviewerId.trim();
    const trimmedNotes = notes.trim();
    if (!REVIEWER_ID_PATTERN.test(trimmedReviewer)) {
      errors.reviewerId =
        'Reviewer ID must be 2–64 characters using only letters, digits, "_", ".", or "-".';
    }
    if (trimmedNotes.length < 5 || trimmedNotes.length > 1000) {
      errors.notes = 'Audit rationale notes must be between 5 and 1,000 characters.';
    }
    return errors;
  };

  const handleAction = async (e: FormEvent, decision: HitlDecisionType) => {
    e.preventDefault();
    if (!activeCase || submitting) return;

    const errors = validateFields();
    if (errors.reviewerId || errors.notes) {
      setFieldErrors(errors);
      setSubmitError(null);
      return;
    }

    setFieldErrors({});
    setSubmitError(null);
    setSubmitting(true);
    try {
      await onSubmitDecision({
        threadId: activeCase.thread_id,
        decision,
        reviewerId: reviewerId.trim(),
        notes: notes.trim(),
        overrideVerdict: decision === 'override' ? overrideVerdict : undefined,
        authToken: authToken.trim() || undefined,
      });
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        setShowAuthField(true);
        setSubmitError(
          `Authorization required (HTTP ${err.status}): provide the HITL_AUTH_TOKEN Bearer credential below to execute compliance sign-off.`,
        );
      } else {
        setSubmitError(err instanceof Error ? err.message : 'Failed to resume HITL checkpoint.');
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Queue List */}
      <section
        aria-labelledby="hitl-queue-list-heading"
        className="rounded-lg border border-slate-800 bg-[#111827] p-4 lg:col-span-4"
      >
        <div className="mb-3 flex items-center justify-between">
          <h2 id="hitl-queue-list-heading" className="text-sm font-semibold text-slate-100">
            Paused HITL Checkpoints
          </h2>
          <span className="rounded bg-amber-950 px-2 py-0.5 font-mono text-xs text-amber-300">
            {pendingCases.length} pending
          </span>
        </div>

        {pendingCases.length === 0 ? (
          <div className="rounded-md border border-dashed border-slate-800 bg-[#0B0F17] p-4 text-xs text-slate-400">
            Zero checkpoints currently paused for approval. Inject a fraud, AML, or prompt-injection
            scenario from the Stream tab to test durable HITL sign-off.
          </div>
        ) : (
          <ul className="space-y-2">
            {pendingCases.map((item) => {
              const selected = activeCase?.thread_id === item.thread_id;
              return (
                <li key={item.thread_id}>
                  <button
                    type="button"
                    aria-pressed={selected}
                    onClick={() => onSelectCase(item)}
                    className={`w-full rounded-md border p-3 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400 ${
                      selected
                        ? 'border-amber-500/80 bg-amber-950/25'
                        : 'border-slate-800 bg-[#0B0F17] hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-slate-100">
                        {item.case_ref}
                      </span>
                      <span className="font-mono text-xs font-bold text-red-400">
                        {(item.risk_score * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-slate-300">
                      {item.suspected_typology} · ${item.event.amount.toLocaleString('en-US')}
                    </p>
                    <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                      {item.staged_actions.length} staged action(s) awaiting sign-off
                    </p>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      {/* Active Case Decision Workbench */}
      <section
        aria-labelledby="hitl-workbench-heading"
        className="rounded-lg border border-slate-800 bg-[#111827] p-4 lg:col-span-8"
      >
        <h2 id="hitl-workbench-heading" className="mb-3 text-sm font-semibold text-slate-100">
          Compliance Analyst Sign-Off Workbench
        </h2>

        {!activeCase ? (
          <p className="text-xs text-slate-400">Select a case to inspect its grounded SAR draft.</p>
        ) : (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-slate-800 bg-[#0B0F17] p-3">
              <div>
                <div className="font-mono text-xs font-semibold text-cyan-300">
                  {activeCase.case_ref} · Account #{activeCase.event.account_id} ·{' '}
                  {activeCase.event.external_tx_id}
                </div>
                <div className="mt-0.5 text-xs text-slate-400">
                  Verdict: <strong className="text-slate-100">{activeCase.verdict}</strong> ·
                  Typology: <strong className="text-slate-100">{activeCase.suspected_typology}</strong>
                </div>
              </div>
              <span
                className={`rounded px-2 py-1 font-mono text-xs font-semibold ${
                  activeCase.case_status === 'pending_approval'
                    ? 'bg-amber-950 text-amber-300'
                    : 'bg-emerald-950 text-emerald-300'
                }`}
              >
                {activeCase.case_status}
              </span>
            </div>

            {/* Prompt-Injection Taint Isolation Alert (shown whenever taint_isolated is true) */}
            {activeCase.taint_isolated && (
              <div
                role="alert"
                className="rounded-md border border-red-800 bg-red-950/40 p-3 text-xs text-red-200"
              >
                <div className="flex items-start gap-2">
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="font-semibold text-red-100">
                        Prompt-Injection Taint Isolated
                        {activeCase.guardrail_override_applied
                          ? ' — Deterministic Guardrail Overrode Compromised LLM Output'
                          : ''}
                      </p>
                      <span className="rounded border border-red-700 bg-red-950 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-red-300">
                        UNTRUSTED EXTERNAL DATA
                      </span>
                    </div>
                    {activeCase.matched_injection_patterns.length > 0 && (
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {activeCase.matched_injection_patterns.map((pattern) => (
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
                      {sanitizeUntrustedDisplay(activeCase.quarantined_memo)}
                    </pre>
                  </div>
                </div>
              </div>
            )}

            {/* Staging Errors Alert (prevents blind sign-off when MCP staging partially failed) */}
            {activeCase.staging_errors.length > 0 && (
              <div
                role="alert"
                className="rounded-md border border-amber-700 bg-amber-950/40 p-3 text-xs text-amber-200"
              >
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
                  <div>
                    <p className="font-semibold text-amber-100">
                      MCP Staging Warnings ({activeCase.staging_errors.length})
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4 font-mono text-[11px] text-amber-200">
                      {activeCase.staging_errors.map((errMsg, idx) => (
                        <li key={idx}>{errMsg}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            )}

            <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
              <div className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Grounded SAR / Investigation Narrative
              </div>
              <p className="text-xs leading-relaxed text-slate-200">{activeCase.sar_narrative}</p>
            </div>

            <div className="rounded-md border border-slate-800 bg-[#0B0F17] p-3">
              <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Staged Ledger Mutations (Never Executed Without Sign-Off)
              </div>
              {activeCase.staged_actions.length === 0 ? (
                <p className="font-mono text-xs text-slate-400">No ledger actions staged.</p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {activeCase.staged_actions.map((act) => (
                    <span
                      key={act.staged_action_id}
                      className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 font-mono text-xs text-slate-200"
                    >
                      #{act.staged_action_id} {act.action_type} [{act.approval_status}]
                    </span>
                  ))}
                </div>
              )}
            </div>

            {activeCase.case_status === 'pending_approval' ? (
              <form
                onSubmit={(e) => void handleAction(e, 'approve')}
                aria-busy={submitting}
                className="space-y-3 rounded-md border border-slate-800 bg-[#0B0F17] p-4"
                noValidate
              >
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="hitl-reviewer-id"
                      className="block text-xs font-medium text-slate-300"
                    >
                      Analyst Reviewer ID <span aria-hidden="true">*</span>
                    </label>
                    <input
                      id="hitl-reviewer-id"
                      type="text"
                      maxLength={64}
                      value={reviewerId}
                      onChange={(e) => {
                        setReviewerId(e.target.value);
                        if (fieldErrors.reviewerId) {
                          setFieldErrors((prev) => ({ ...prev, reviewerId: undefined }));
                        }
                      }}
                      required
                      aria-required="true"
                      aria-invalid={Boolean(fieldErrors.reviewerId)}
                      aria-describedby={fieldErrors.reviewerId ? 'hitl-reviewer-error' : undefined}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-cyan-400"
                    />
                    {fieldErrors.reviewerId && (
                      <p id="hitl-reviewer-error" role="alert" className="mt-1 text-[11px] text-red-400">
                        {fieldErrors.reviewerId}
                      </p>
                    )}
                  </div>
                  <div>
                    <label
                      htmlFor="hitl-override-verdict"
                      className="block text-xs font-medium text-slate-300"
                    >
                      Override Verdict (if using Override)
                    </label>
                    <select
                      id="hitl-override-verdict"
                      value={overrideVerdict}
                      onChange={(e) => {
                        if (isVerdictType(e.target.value)) {
                          setOverrideVerdict(e.target.value);
                        }
                      }}
                      className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-cyan-400"
                    >
                      <option value="legitimate">legitimate (release holds)</option>
                      <option value="suspicious_hold">suspicious_hold</option>
                      <option value="confirmed_fraud">confirmed_fraud</option>
                      <option value="sar_required">sar_required</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label htmlFor="hitl-notes" className="block text-xs font-medium text-slate-300">
                    Compliance Audit Rationale <span aria-hidden="true">*</span>
                  </label>
                  <textarea
                    id="hitl-notes"
                    rows={2}
                    maxLength={1000}
                    value={notes}
                    onChange={(e) => {
                      setNotes(e.target.value);
                      if (fieldErrors.notes) {
                        setFieldErrors((prev) => ({ ...prev, notes: undefined }));
                      }
                    }}
                    required
                    aria-required="true"
                    aria-invalid={Boolean(fieldErrors.notes)}
                    aria-describedby={fieldErrors.notes ? 'hitl-notes-error' : undefined}
                    className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-cyan-400"
                  />
                  {fieldErrors.notes && (
                    <p id="hitl-notes-error" role="alert" className="mt-1 text-[11px] text-red-400">
                      {fieldErrors.notes}
                    </p>
                  )}
                </div>

                {/* Optional Memory-Only HITL Bearer Token for Hardened Deployments */}
                {apiOnline && (
                  <div>
                    <button
                      type="button"
                      onClick={() => setShowAuthField((prev) => !prev)}
                      aria-expanded={showAuthField}
                      className="inline-flex items-center gap-1.5 rounded text-[11px] font-medium text-slate-400 hover:text-cyan-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400"
                    >
                      <KeyRound className="h-3 w-3" aria-hidden="true" />
                      {showAuthField
                        ? 'Hide Compliance Bearer Token'
                        : 'Configure HITL Bearer Token (optional)'}
                    </button>
                    {showAuthField && (
                      <div className="mt-2">
                        <label
                          htmlFor="hitl-bearer-token"
                          className="block text-[11px] font-medium text-slate-300"
                        >
                          HITL_AUTH_TOKEN (held in memory only, never persisted)
                        </label>
                        <input
                          id="hitl-bearer-token"
                          type="password"
                          autoComplete="off"
                          value={authToken}
                          onChange={(e) => setAuthToken(e.target.value)}
                          placeholder="Bearer token when backend enforces HITL_AUTH_TOKEN"
                          className="mt-1 w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-cyan-400"
                        />
                      </div>
                    )}
                  </div>
                )}

                {submitError && (
                  <p id="hitl-submit-error" role="alert" className="text-xs text-red-400">
                    {submitError}
                  </p>
                )}

                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="submit"
                    disabled={submitting}
                    className="inline-flex items-center gap-1.5 rounded bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-300 disabled:opacity-50"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    Approve &amp; Execute Hold/SAR
                  </button>
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={(e) => void handleAction(e, 'reject')}
                    className="inline-flex items-center gap-1.5 rounded border border-red-700 bg-red-950/60 px-3.5 py-1.5 text-xs font-semibold text-red-200 hover:bg-red-900/60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-red-400 disabled:opacity-50"
                  >
                    <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                    Reject &amp; Dismiss
                  </button>
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={(e) => void handleAction(e, 'override')}
                    className="inline-flex items-center gap-1.5 rounded border border-amber-600 bg-amber-950/50 px-3.5 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-900/50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-amber-300 disabled:opacity-50"
                  >
                    <UserCheck className="h-3.5 w-3.5" aria-hidden="true" />
                    Override Verdict
                  </button>
                </div>
              </form>
            ) : (
              activeCase.hitl_decision && (
                <div className="rounded-md border border-emerald-800/60 bg-emerald-950/25 p-3 text-xs text-emerald-200">
                  <strong>Signed off by {activeCase.hitl_decision.reviewer_id}</strong> (
                  {activeCase.hitl_decision.decision}): {activeCase.hitl_decision.notes}
                </div>
              )
            )}
          </div>
        )}
      </section>
    </div>
  );
}
