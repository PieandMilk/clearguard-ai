"""384-dimensional embedding providers and hardened PostgreSQL pgvector hybrid SQL."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

EMBEDDING_DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9§$]+")
_PG_WORD_RE = re.compile(r"[a-z0-9]{2,}")

# Domain semantic synonym expansion for deterministic offline dense recall
_DOMAIN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "smurfing": ("structuring", "splits", "sub10k", "ctr", "bsa", "fincen"),
    "smurfed": ("structuring", "smurfing", "splits", "ctr", "bsa"),
    "structuring": ("smurfing", "splits", "ctr", "bsa", "fincen", "tranche"),
    "mule": ("counterparty", "fanout", "passthrough", "structuring"),
    "ato": ("takeover", "beneficiary", "untrusted", "device", "wire", "fedwire"),
    "takeover": ("ato", "beneficiary", "untrusted", "device", "wire"),
    "hijacked": ("compromise", "takeover", "ato", "untrusted", "credential"),
    "wire": ("fedwire", "outbound", "irrevocable", "settlement", "hold"),
    "cnp": ("card", "velocity", "burst", "merchant", "digital", "ecommerce"),
    "velocity": ("burst", "cnp", "card", "rapid", "merchants"),
    "travel": ("geo", "impossibility", "geolocation", "distance", "kmh"),
    "injection": ("prompt", "adversarial", "memo", "quarantine", "taint", "override"),
    "prompt": ("injection", "adversarial", "memo", "quarantine", "taint"),
    "hitl": ("human", "approval", "signoff", "staged", "pending", "freeze"),
    "freezing": ("freeze", "hold", "staged", "hitl", "approval"),
    "sar": ("suspicious", "fincen", "bsa", "narrative", "filing", "1020"),
    "pii": ("redaction", "ssn", "pan", "iban", "egress", "privacy"),
    "traveler": ("corporate", "treasury", "legitimate", "trusted", "false"),
    "chargeback": ("dispute", "provisional", "unauthorized", "regulation"),
    "overnight": ("offhours", "callback", "treasury", "verification"),
    "routing": ("tiered", "slm", "frontier", "autoclear", "escalation"),
}


class EmbeddingProvider(Protocol):
    """Protocol for 384-dim dense embedding encoders (pgvector vector(384) compatible)."""

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class LocalDenseEmbedder:
    """Fast deterministic 384-dim L2-normalized semantic hashed n-gram embedder."""

    dimension: int = EMBEDDING_DIM

    def _hash_bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "little")
        idx = raw % self.dimension
        sign = 1.0 if ((raw >> 63) == 0) else -1.0
        return idx, sign

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec

        for tok in tokens:
            if len(tok) <= 1:
                continue
            idx, sign = self._hash_bucket(f"w:{tok}")
            vec[idx] += sign * 1.4
            for syn in _DOMAIN_SYNONYMS.get(tok, ()):
                s_idx, s_sign = self._hash_bucket(f"w:{syn}")
                vec[s_idx] += s_sign * 0.75

            if len(tok) >= 4:
                padded = f"<{tok}>"
                for n in (3, 4):
                    for i in range(len(padded) - n + 1):
                        g_idx, g_sign = self._hash_bucket(f"c{n}:{padded[i : i + n]}")
                        vec[g_idx] += g_sign * 0.35

        for i in range(len(tokens) - 1):
            b_idx, b_sign = self._hash_bucket(f"b:{tokens[i]}_{tokens[i + 1]}")
            vec[b_idx] += b_sign * 1.2

        norm = float(np.linalg.norm(vec))
        if norm > 0.0 and math.isfinite(norm):
            vec /= norm
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._embed_single(t) for t in texts])


def build_pg_or_tsquery(query: str, *, max_terms: int = 16) -> str:
    """Build a safe OR-disjunctive PostgreSQL tsquery string (avoids 0-hit AND collapse)."""
    terms = list(dict.fromkeys(_PG_WORD_RE.findall(query.lower())))[:max_terms]
    return " | ".join(terms) if terms else ""


# Hardened PostgreSQL 16 + pgvector Hybrid RRF SQL:
#   * Uses OR-disjunctive to_tsquery('english', %s) via build_pg_or_tsquery()
#   * Explicit ORDER BY bm25_score DESC before LIMIT in lexical CTE
#   * Optional typology_tag pre-filtering inside both lexical and semantic CTEs
PGVECTOR_HYBRID_RRF_SQL = """
WITH lexical AS (
    SELECT id,
           row_number() OVER (
               ORDER BY ts_rank_cd(content_tsv, to_tsquery('english', %s)) DESC, id ASC
           ) AS lex_rank,
           ts_rank_cd(content_tsv, to_tsquery('english', %s))::float8 AS bm25_score
    FROM compliance_policy_chunks
    WHERE (%s::text IS NULL OR typology_tag = %s::text)
      AND content_tsv @@ to_tsquery('english', %s)
    ORDER BY bm25_score DESC, id ASC
    LIMIT %s
),
semantic AS (
    SELECT id,
           row_number() OVER (ORDER BY embedding <=> %s::vector ASC, id ASC) AS vec_rank,
           (1.0 - (embedding <=> %s::vector))::float8 AS dense_score
    FROM compliance_policy_chunks
    WHERE (%s::text IS NULL OR typology_tag = %s::text)
      AND embedding IS NOT NULL
    ORDER BY embedding <=> %s::vector ASC, id ASC
    LIMIT %s
)
SELECT c.policy_code,
       c.section_ref,
       c.title,
       c.typology_tag,
       c.content,
       coalesce(l.bm25_score, 0.0) AS bm25_score,
       coalesce(s.dense_score, 0.0) AS dense_score,
       (
           coalesce(1.0 / (60.0 + l.lex_rank), 0.0) +
           coalesce(1.0 / (60.0 + s.vec_rank), 0.0)
       )::float8 AS rrf_score
FROM compliance_policy_chunks c
LEFT JOIN lexical l ON l.id = c.id
LEFT JOIN semantic s ON s.id = c.id
WHERE l.id IS NOT NULL OR s.id IS NOT NULL
ORDER BY rrf_score DESC, c.id ASC
LIMIT %s;
"""
