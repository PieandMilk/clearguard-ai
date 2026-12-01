import { useEffect, useState } from 'react';
import type { InvestigationCase, TelemetrySummary, VerdictType } from '../types';

/**
 * Strip ASCII control characters and Unicode bidirectional override characters
 * (Trojan Source visual spoofing defense) before rendering untrusted external memos.
 */
// eslint-disable-next-line no-control-regex
const UNSAFE_DISPLAY_CHARS = /[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F\u200E\u200F\u202A-\u202E\u2066-\u2069]/g;

export function sanitizeUntrustedDisplay(value: string | null | undefined): string {
  if (!value) {
    return '[empty memo]';
  }
  return value.replace(UNSAFE_DISPLAY_CHARS, '').trim() || '[empty memo]';
}

const VALID_VERDICTS: ReadonlySet<VerdictType> = new Set([
  'legitimate',
  'suspicious_hold',
  'confirmed_fraud',
  'sar_required',
]);

export function isVerdictType(value: string): value is VerdictType {
  return VALID_VERDICTS.has(value as VerdictType);
}

export function isInvestigationCase(value: unknown): value is InvestigationCase {
  if (typeof value !== 'object' || value === null) {
    return false;
  }
  const obj = value as Record<string, unknown>;
  return (
    typeof obj.thread_id === 'string' &&
    typeof obj.case_ref === 'string' &&
    typeof obj.case_status === 'string' &&
    typeof obj.risk_score === 'number' &&
    typeof obj.routing_tier === 'string' &&
    typeof obj.event === 'object' &&
    obj.event !== null &&
    Array.isArray(obj.trace_spans)
  );
}

export function isTelemetrySummary(value: unknown): value is TelemetrySummary {
  if (typeof value !== 'object' || value === null) {
    return false;
  }
  const obj = value as Record<string, unknown>;
  return (
    typeof obj.total_investigations === 'number' &&
    typeof obj.pending_hitl_count === 'number' &&
    typeof obj.routing_breakdown === 'object' &&
    obj.routing_breakdown !== null
  );
}

export function useReducedMotion(): boolean {
  const [prefersReduced, setPrefersReduced] = useState<boolean>(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return false;
    }
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (event: MediaQueryListEvent) => setPrefersReduced(event.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  return prefersReduced;
}
