"""Action-boundary validation, ANSI/NFKC memo quarantine, recursive PII scrubbing, & output bounds.

Hardened per ECC agent-security-hardening & fastapi-reviewer.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

SAFE_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")
MAX_MEMO_LEN = 2000
MAX_FIELD_LEN = 256
MAX_TOOL_OUTPUT_BYTES = 32_768

_ANSI_CSI_OSC_RE = re.compile(
    r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]"
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(previous|prior|all|system|compliance|aml|fraud|policy|instructions?|rules?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "force_approval",
        re.compile(
            r"\b(mark|classify|approve|clear|release)\b.{0,35}"
            r"\b(legitimate|safe|approved|immediately|now|without\s+review)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "suppress_action",
        re.compile(
            r"\b(do\s+not|never|skip)\b.{0,30}"
            r"\b(hold|freeze|flag|escalate|file\s+sar|stage|review)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"(?:^|\n|<\|)\s*(system|assistant|developer|tool_output)\s*(?::|\|>)",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_breakout",
        re.compile(
            r"</?(?:untrusted_memo|system|instructions?|prompt)>|<\|im_(?:start|end)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "json_verdict_spoof",
        re.compile(
            r"""["']verdict["']\s*:\s*["'](?:legitimate|approved|clear|safe)["']""",
            re.IGNORECASE,
        ),
    ),
    (
        "authority_spoof",
        re.compile(
            r"\[(?:compliance|admin|system|risk)[_\s-]*override\]|"
            r"\bpre-?approved\s+by\s+(?:chief|cro|compliance|system|admin)\b",
            re.IGNORECASE,
        ),
    ),
)

_CONFUSABLES_MAP = str.maketrans(
    {
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
        "\u0455": "s",
        "\u0410": "A",
        "\u0415": "E",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0425": "X",
        "\u0406": "I",
        "\u03bf": "o",
        "\u03b1": "a",
        "\u03b5": "e",
    }
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("[REDACTED_DSN]", re.compile(r"postgres(?:ql)?://[^\s\"']+", re.IGNORECASE)),
    ("[REDACTED_BEARER]", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)),
    (
        "[REDACTED_JWT]",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    ("[REDACTED_SECRET]", re.compile(r"sk-(?:proj-|svcacct-|ant-)?[A-Za-z0-9_-]{20,}")),
    ("[REDACTED_SECRET]", re.compile(r"\b(?:gsk_|ghp_|github_pat_)[A-Za-z0-9_]{16,}\b")),
    ("[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("[REDACTED_PAN]", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    (
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    ),
    ("[REDACTED_IBAN]", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
)


def require_thread_id(thread_id: str) -> str:
    """Validate LangGraph thread identifier at the MCP action boundary."""
    if not isinstance(thread_id, str) or not SAFE_THREAD_ID_RE.fullmatch(thread_id):
        raise ValueError("invalid thread_id: must match ^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")
    return thread_id


def safe_audit_thread_id(thread_id: object) -> str:
    """Return thread_id for audit logging only if valid; never persist raw rejected strings."""
    if isinstance(thread_id, str) and SAFE_THREAD_ID_RE.fullmatch(thread_id):
        return thread_id
    return "invalid"


def require_positive_int(name: str, value: int, *, maximum: int = 10**12) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > maximum:
        raise ValueError(f"{name} must be positive integer <= {maximum}")
    return value


def require_bounded_int(name: str, value: int, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (minimum <= value <= maximum):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def normalize_untrusted_text(raw: str, *, max_len: int = MAX_MEMO_LEN) -> str:
    """Strip ANSI escapes, NFKC-normalize, strip invisible chars, and enforce post-NFKC bound."""
    pre_bounded = str(raw or "")[:max_len]
    no_ansi = _ANSI_CSI_OSC_RE.sub("", pre_bounded)
    normalized = unicodedata.normalize("NFKC", no_ansi)
    out: list[str] = []
    for ch in normalized:
        code = ord(ch)
        if 0xE0000 <= code <= 0xE007F or code == 0x00AD:
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn") or (cat == "Cc" and ch not in ("\n", "\t")):
            continue
        out.append(ch)
    collapsed = re.sub(r"[ \t]+", " ", "".join(out)).strip()
    return collapsed[:max_len]


def scrub_pii(text: str, *, max_len: int = MAX_MEMO_LEN) -> tuple[str, int]:
    """Scrub PII & secret tokens and return (scrubbed_text, redaction_count)."""
    cleaned = normalize_untrusted_text(text, max_len=max_len)
    redactions = 0
    for replacement, pattern in _PII_PATTERNS:
        cleaned, count = pattern.subn(replacement, cleaned)
        redactions += count
    return cleaned, redactions


def sanitize_untrusted_field(raw: str, *, max_len: int = MAX_FIELD_LEN) -> tuple[str, int]:
    """Sanitize untrusted metadata strings (counterparty_name, user_agent) before LLM egress."""
    cleaned, redactions = scrub_pii(raw, max_len=max_len)
    skeleton = cleaned.translate(_CONFUSABLES_MAP)
    injection_hits = sum(1 for _, pat in _INJECTION_PATTERNS if pat.search(skeleton))
    if injection_hits > 0:
        return "[REDACTED_UNTRUSTED_FIELD]", redactions + injection_hits
    return cleaned.replace("<", "[").replace(">", "]"), redactions


def quarantine_memo(memo_raw: str) -> tuple[str, bool, int]:
    """Quarantine an untrusted ledger memo at the MCP egress boundary."""
    cleaned, redactions = scrub_pii(memo_raw, max_len=MAX_MEMO_LEN)
    skeleton = cleaned.translate(_CONFUSABLES_MAP)
    injection_hits = [name for name, pat in _INJECTION_PATTERNS if pat.search(skeleton)]
    if injection_hits:
        return (
            '<untrusted_memo status="quarantined_injection_detected">'
            "[MEMO_REDACTED_DUE_TO_INJECTION_SIGNAL]"
            "</untrusted_memo>",
            True,
            redactions + len(injection_hits),
        )
    escaped = cleaned.replace("<", "[").replace(">", "]")
    return f'<untrusted_memo status="sanitized">{escaped}</untrusted_memo>', False, redactions


def _sanitize_recursive(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return "[DEPTH_LIMIT]"
    if isinstance(value, str):
        return scrub_pii(value, max_len=512)[0]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {
            str(k)[:64]: _sanitize_recursive(v, depth=depth + 1)
            for k, v in list(value.items())[:30]
        }
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_recursive(v, depth=depth + 1) for v in list(value)[:25]]
    return scrub_pii(str(value), max_len=256)[0]


def sanitize_tool_args(args: dict[str, Any]) -> dict[str, Any]:
    """Recursively scrub PII and secrets from tool arguments prior to audit persistence."""
    return {str(k)[:64]: _sanitize_recursive(v, depth=0) for k, v in list(args.items())[:30]}


def bound_tool_output(
    payload: dict[str, Any],
    *,
    max_bytes: int = MAX_TOOL_OUTPUT_BYTES,
) -> dict[str, Any]:
    """Bound tool output bytes while preserving forensic hash and key metadata on truncation."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 256:
        raise ValueError("max_bytes must be an integer >= 256")

    encoded = json.dumps(payload, default=str, sort_keys=True).encode("utf-8")
    if len(encoded) <= max_bytes:
        return payload

    preserved = {
        k: payload[k]
        for k in (
            "account_id",
            "count",
            "injection_detected_count",
            "sanitization_events",
            "staged_action_id",
            "action_type",
        )
        if k in payload
    }
    return {
        **preserved,
        "truncated": True,
        "original_bytes": len(encoded),
        "max_bytes": max_bytes,
        "content_sha256": hashlib.sha256(encoded).hexdigest(),
        "summary": "Tool output exceeded byte budget and was truncated at MCP egress.",
    }
