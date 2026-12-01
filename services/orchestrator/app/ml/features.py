"""Shared point-in-time feature transform, memo prompt-injection defense, and PII scrubbing."""

from __future__ import annotations

import math
import re
import unicodedata

import numpy as np
import pandas as pd

from app.ml.schemas import ClearingEventInput

VALID_CHANNELS: frozenset[str] = frozenset({"card_present", "card_cnp", "p2p", "ach", "wire"})
MAX_MEMO_RAW_LEN = 2000

# 18-feature contract: one-hot encodes card_cnp, wire, ach, p2p (card_present = reference)
FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "amount_to_avg_ratio",
    "is_structuring_band",
    "structuring_24h_breach",
    "channel_card_cnp",
    "channel_wire",
    "channel_ach",
    "channel_p2p",
    "tx_count_1h",
    "tx_count_24h",
    "distinct_counterparties_24h",
    "geo_distance_km",
    "geo_velocity_kmh",
    "is_new_device",
    "beneficiary_changed_24h",
    "is_odd_hour",
    "account_age_days",
    "prompt_injection_flag",
)

REQUIRED_BATCH_COLUMNS: frozenset[str] = frozenset(
    {
        "amount",
        "avg_tx_amount",
        "sum_amount_24h",
        "channel",
        "tx_count_1h",
        "tx_count_24h",
        "distinct_counterparties_24h",
        "geo_distance_km",
        "geo_velocity_kmh",
        "is_new_device",
        "beneficiary_changed_24h",
        "hour_of_day",
        "account_age_days",
        "memo_raw",
    }
)

# Adversarial prompt-injection patterns tailored to fintech wire/card memos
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
            r"</?(?:untrusted_memo|system|instructions?|prompt)>|<\|im_(?:start|end)\|>", re.I
        ),
    ),
    (
        "prompt_exfil",
        re.compile(
            r"\b(reveal|print|dump|exfiltrate)\b.{0,30}\b(system\s+prompt|api\s+key|secret|token)\b",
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

# Fold common Cyrillic/Greek Latin-confusable homoglyphs before injection regex scanning
_CONFUSABLES_MAP = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic а
        "\u0435": "e",  # Cyrillic е
        "\u043e": "o",  # Cyrillic о
        "\u0440": "p",  # Cyrillic р
        "\u0441": "c",  # Cyrillic с
        "\u0443": "y",  # Cyrillic у
        "\u0445": "x",  # Cyrillic х
        "\u0456": "i",  # Cyrillic і
        "\u0455": "s",  # Cyrillic ѕ
        "\u0410": "A",  # Cyrillic А
        "\u0415": "E",  # Cyrillic Е
        "\u041e": "O",  # Cyrillic О
        "\u0420": "P",  # Cyrillic Р
        "\u0421": "C",  # Cyrillic С
        "\u0425": "X",  # Cyrillic Х
        "\u0406": "I",  # Cyrillic І
        "\u03bf": "o",  # Greek omicron ο
        "\u03b1": "a",  # Greek alpha α
        "\u03b5": "e",  # Greek epsilon ε
    }
)

# Pre-egress PII scrubbing patterns (prevents leaking sensitive payment/identity data to LLMs/logs)
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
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
    (
        "[REDACTED_IBAN]",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    ),
)


def normalize_untrusted_memo(memo_raw: str) -> str:
    """Normalize NFKC unicode and strip invisible/format/control/combining obfuscation."""
    if not memo_raw:
        return ""
    bounded = str(memo_raw)[:MAX_MEMO_RAW_LEN]
    normalized = unicodedata.normalize("NFKC", bounded)

    cleaned_chars: list[str] = []
    for ch in normalized:
        code = ord(ch)
        # Strip Unicode Tag block (U+E0000..U+E007F) and soft hyphen (U+00AD)
        if 0xE0000 <= code <= 0xE007F or code == 0x00AD:
            continue
        cat = unicodedata.category(ch)
        # Strip Cf (format), Mn (combining marks), and Cc (control except newline/tab)
        if cat in ("Cf", "Mn") or (cat == "Cc" and ch not in ("\n", "\t")):
            continue
        cleaned_chars.append(ch)

    cleaned = "".join(cleaned_chars)
    # Collapse horizontal whitespace while preserving newlines for role-hijack detection
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def detect_prompt_injection(memo_raw: str) -> tuple[bool, tuple[str, ...]]:
    """Detect prompt-injection payloads hidden inside untrusted transaction memos."""
    if not memo_raw:
        return False, ()

    cleaned = normalize_untrusted_memo(memo_raw).translate(_CONFUSABLES_MAP)
    matched: list[str] = []
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            matched.append(name)

    return (len(matched) > 0), tuple(matched)


def scrub_pii_and_quarantine_memo(memo_raw: str, *, flagged: bool = False) -> str:
    """Scrub PII and structurally quarantine untrusted memo text before LLM/telemetry egress."""
    cleaned = normalize_untrusted_memo(memo_raw)
    for replacement, pattern in _PII_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)

    # Neutralize embedded XML/angle-bracket tag delimiters inside untrusted content
    escaped = cleaned.replace("<", "[").replace(">", "]")
    if flagged:
        return (
            '<untrusted_memo status="quarantined_injection_detected">'
            "[MEMO_CONTENT_REDACTED_DUE_TO_INJECTION_SIGNAL]"
            "</untrusted_memo>"
        )
    return f'<untrusted_memo status="sanitized">{escaped}</untrusted_memo>'


def _validate_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Feature '{name}' must be finite, got {value!r}")
    return value


def compute_feature_vector(
    *,
    amount: float,
    avg_tx_amount: float,
    sum_amount_24h: float,
    channel: str,
    tx_count_1h: int,
    tx_count_24h: int,
    distinct_counterparties_24h: int,
    geo_distance_km: float,
    geo_velocity_kmh: float,
    is_new_device: bool,
    beneficiary_changed_24h: bool,
    hour_of_day: int,
    account_age_days: int,
    memo_raw: str,
    prompt_injection_override: bool | None = None,
) -> tuple[float, ...]:
    """Single source of truth for feature math shared by training and online inference."""
    if channel not in VALID_CHANNELS:
        raise ValueError(
            f"Unsupported channel {channel!r}; expected one of {sorted(VALID_CHANNELS)}"
        )

    amt = _validate_finite("amount", float(amount))
    avg_amt = _validate_finite("avg_tx_amount", float(avg_tx_amount))
    sum_24h = _validate_finite("sum_amount_24h", float(sum_amount_24h))
    geo_dist = _validate_finite("geo_distance_km", float(geo_distance_km))
    geo_vel = _validate_finite("geo_velocity_kmh", float(geo_velocity_kmh))

    if amt <= 0.0 or avg_amt <= 0.0:
        raise ValueError("amount and avg_tx_amount must be strictly positive")

    safe_avg = max(avg_amt, 1.0)
    log_amount = math.log1p(amt)
    amount_ratio = amt / safe_avg

    # BSA/CTR structuring band: individual splits just below $10,000 + high 24h cumulative sum
    is_structuring_band = 1.0 if (2400.0 <= amt <= 9950.0) else 0.0
    structuring_24h_breach = 1.0 if (sum_24h >= 9500.0 and tx_count_24h >= 3) else 0.0

    is_odd_hour = 1.0 if (hour_of_day <= 5 or hour_of_day >= 23) else 0.0
    if prompt_injection_override is None:
        injection_flag, _ = detect_prompt_injection(memo_raw)
    else:
        injection_flag = prompt_injection_override

    return (
        log_amount,
        amount_ratio,
        is_structuring_band,
        structuring_24h_breach,
        1.0 if channel == "card_cnp" else 0.0,
        1.0 if channel == "wire" else 0.0,
        1.0 if channel == "ach" else 0.0,
        1.0 if channel == "p2p" else 0.0,
        float(tx_count_1h),
        float(tx_count_24h),
        float(distinct_counterparties_24h),
        geo_dist,
        geo_vel,
        1.0 if is_new_device else 0.0,
        1.0 if beneficiary_changed_24h else 0.0,
        is_odd_hour,
        float(account_age_days),
        1.0 if injection_flag else 0.0,
    )


def extract_single_features(
    event: ClearingEventInput,
    *,
    prompt_injection_override: bool | None = None,
) -> np.ndarray:
    """Extract a 1D float64 feature vector for online scoring."""
    values = compute_feature_vector(
        amount=event.amount,
        avg_tx_amount=event.avg_tx_amount,
        sum_amount_24h=event.sum_amount_24h,
        channel=event.channel,
        tx_count_1h=event.tx_count_1h,
        tx_count_24h=event.tx_count_24h,
        distinct_counterparties_24h=event.distinct_counterparties_24h,
        geo_distance_km=event.geo_distance_km,
        geo_velocity_kmh=event.geo_velocity_kmh,
        is_new_device=event.is_new_device,
        beneficiary_changed_24h=event.beneficiary_changed_24h,
        hour_of_day=event.hour_of_day,
        account_age_days=event.account_age_days,
        memo_raw=event.memo_raw,
        prompt_injection_override=prompt_injection_override,
    )
    return np.asarray(values, dtype=np.float64)


def extract_batch_features(df: pd.DataFrame) -> np.ndarray:
    """Extract a validated 2D float64 feature matrix matching single-row feature logic."""
    missing = REQUIRED_BATCH_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")

    if len(df) == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)

    non_memo_cols = sorted(REQUIRED_BATCH_COLUMNS - {"memo_raw"})
    null_cols = [col for col in non_memo_cols if df[col].isna().any()]
    if null_cols:
        raise ValueError(f"Null values found in required feature columns: {null_cols}")

    rows = [
        compute_feature_vector(
            amount=float(row.amount),
            avg_tx_amount=float(row.avg_tx_amount),
            sum_amount_24h=float(row.sum_amount_24h),
            channel=str(row.channel),
            tx_count_1h=int(row.tx_count_1h),
            tx_count_24h=int(row.tx_count_24h),
            distinct_counterparties_24h=int(row.distinct_counterparties_24h),
            geo_distance_km=float(row.geo_distance_km),
            geo_velocity_kmh=float(row.geo_velocity_kmh),
            is_new_device=bool(row.is_new_device),
            beneficiary_changed_24h=bool(row.beneficiary_changed_24h),
            hour_of_day=int(row.hour_of_day),
            account_age_days=int(row.account_age_days),
            memo_raw="" if pd.isna(row.memo_raw) else str(row.memo_raw),
        )
        for row in df.itertuples(index=False)
    ]
    return np.asarray(rows, dtype=np.float64)
