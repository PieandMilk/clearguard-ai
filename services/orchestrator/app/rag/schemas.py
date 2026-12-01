"""Immutable Pydantic v2 schemas for Compliance Hybrid RAG and production-path RAG evals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PolicyTypologyTag = Literal[
    "aml_structuring",
    "card_velocity",
    "ato_wire",
    "prompt_injection_memo",
    "general_clearing",
]


class PolicyChunk(BaseModel):
    """Canonical compliance SOP chunk matching compliance_policy_chunks schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_code: str = Field(..., min_length=2, max_length=64)
    section_ref: str = Field(..., min_length=2, max_length=32)
    title: str = Field(..., min_length=4, max_length=200)
    typology_tag: PolicyTypologyTag
    content: str = Field(..., min_length=20, max_length=4000)

    @property
    def citation_key(self) -> str:
        return f"{self.policy_code} {self.section_ref}"

    @property
    def formatted_block(self) -> str:
        return f"[{self.citation_key}] {self.title}: {self.content}"


class RetrievedChunk(BaseModel):
    """Ranked and pruned compliance chunk returned to the LangGraph Compliance RAG node."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    policy_code: str
    section_ref: str
    title: str
    typology_tag: PolicyTypologyTag
    content: str
    bm25_score: float
    dense_score: float
    rrf_score: float
    rerank_score: float

    @property
    def citation_key(self) -> str:
        return f"{self.policy_code} {self.section_ref}"

    @property
    def formatted_block(self) -> str:
        return f"[{self.citation_key}] {self.title}: {self.content}"


class RetrievalResult(BaseModel):
    """Final assembled RAG context envelope with explicit insufficient-context signaling."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    query: str
    sub_queries: tuple[str, ...]
    chunks: tuple[RetrievedChunk, ...]
    insufficient_context: bool
    refinement_attempts: int = Field(default=0, ge=0)
    fallback_reason: str | None = None
    context_chars: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)


class CitationVerificationResult(BaseModel):
    """Deterministic faithfulness check verifying all cited sections exist in retrieved chunks."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    all_grounded: bool
    grounded_citations: tuple[str, ...]
    ungrounded_citations: tuple[str, ...]
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)


class RagEvalCase(BaseModel):
    """Versioned golden benchmark case for production-path RAG evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    query: str
    expected_citation_keys: tuple[str, ...]
    expected_typologies: tuple[str, ...]
    is_multi_topic: bool = False
    expect_insufficient_context: bool = False
    is_near_domain_ood: bool = False


class RagEvalReport(BaseModel):
    """Production-path RAG evaluation report (ECC rag-pipeline-reviewer contract)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    dataset_version: str
    total_cases: int
    context_recall: float
    context_precision: float
    faithfulness: float
    mrr: float
    multi_topic_recall: float
    per_topic_recall: dict[str, float]
    final_context_typology_mix: dict[str, float]
    insufficient_context_accuracy: float
    near_domain_ood_accuracy: float
    dense_only_recall: float
    reranker_top1_reorder_rate: float
    reranker_improved_or_matched_dense: bool
    p95_latency_ms: float
    allowed_regression_delta: float
    passed_all_gates: bool
