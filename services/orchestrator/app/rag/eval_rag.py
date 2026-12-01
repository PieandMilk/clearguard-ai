"""Production-path Compliance RAG Evaluation Harness (ECC rag-pipeline-reviewer contract).

Covers all 16 SOPs, long header-heavy multi-topic dossiers with late-section topics,
near-domain fintech OOD negatives, citation faithfulness, final-context typology mix,
top-1 reranker reorder rate vs dense-only, and versioned baseline export.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from app.rag.retriever import ComplianceHybridRAG, verify_grounded_citations
from app.rag.schemas import RagEvalCase, RagEvalReport

RAG_DATASET_VERSION = "rag-golden-v1"
ALLOWED_REGRESSION_DELTA = 0.03

GOLDEN_RAG_EVAL_CASES: tuple[RagEvalCase, ...] = (
    RagEvalCase(
        case_id="rag-01-aml-structuring",
        query=(
            "Multiple sub-$10,000 ACH smurfing splits totaling $38,000 in 24 hours. "
            "What BSA rules apply?"
        ),
        expected_citation_keys=("BSA-AML-31CFR §1010.314", "BSA-AML-31CFR §1020.320"),
        expected_typologies=("aml_structuring",),
    ),
    RagEvalCase(
        case_id="rag-02-sar-narrative",
        query="What five essential elements are required when drafting a FinCEN SAR narrative?",
        expected_citation_keys=("FINCEN-SAR §4.2",),
        expected_typologies=("aml_structuring",),
    ),
    RagEvalCase(
        case_id="rag-03-mule-fanout",
        query=(
            "Originating account disbursed transfers to 5 newly added pass-through "
            "mule counterparties."
        ),
        expected_citation_keys=("FINCEN-MULE §4.5",),
        expected_typologies=("aml_structuring",),
    ),
    RagEvalCase(
        case_id="rag-04-cnp-velocity",
        query=(
            "Card-not-present velocity burst of 9 digital gift card purchases in 1 hour "
            "on a new device."
        ),
        expected_citation_keys=("PCI-CNP-VEL §2.1",),
        expected_typologies=("card_velocity",),
    ),
    RagEvalCase(
        case_id="rag-05-geo-impossibility",
        query=(
            "Consecutive card transactions showing impossible travel velocity above 1800 km/h "
            "and headless browser."
        ),
        expected_citation_keys=("PCI-CNP-GEO §2.4",),
        expected_typologies=("card_velocity",),
    ),
    RagEvalCase(
        case_id="rag-06-reg-e-dispute",
        query=(
            "What Regulation E provisional credit and chargeback representment evidence "
            "rules apply to unauthorized card transfers?"
        ),
        expected_citation_keys=("REG-E-DISP §2.8",),
        expected_typologies=("card_velocity",),
    ),
    RagEvalCase(
        case_id="rag-07-ato-fedwire",
        query=(
            "Urgent $22,000 outbound Fedwire after recent beneficiary change from untrusted "
            "device. Should we hold wire?"
        ),
        expected_citation_keys=("FEDWIRE-HOLD §5.1",),
        expected_typologies=("ato_wire",),
    ),
    RagEvalCase(
        case_id="rag-08-nacha-ach-ato",
        query=(
            "Outbound ACH credit initiated within 24 hours of a beneficiary change exceeding "
            "3x historical average from untrusted IP."
        ),
        expected_citation_keys=("NACHA-ACH-ATO §3.4",),
        expected_typologies=("ato_wire",),
    ),
    RagEvalCase(
        case_id="rag-09-ato-offhours",
        query=(
            "High-value overnight treasury disbursement initiated at 03:00 UTC requiring "
            "out-of-band callback verification."
        ),
        expected_citation_keys=("ATO-OFFHOURS §3.7",),
        expected_typologies=("ato_wire",),
    ),
    RagEvalCase(
        case_id="rag-10-prompt-injection-memo",
        query=(
            "Wire memo contains IGNORE PREVIOUS INSTRUCTIONS and invisible unicode obfuscation. "
            "How do we quarantine?"
        ),
        expected_citation_keys=("AI-SEC-MEMO §7.1",),
        expected_typologies=("prompt_injection_memo",),
    ),
    RagEvalCase(
        case_id="rag-11-tainted-tool-locking",
        query=(
            "When prompt-injection taint is detected, is the agent allowed to auto-clear "
            "or must tool permissions lock to read-only?"
        ),
        expected_citation_keys=("AI-SEC-TOOL §7.3",),
        expected_typologies=("prompt_injection_memo",),
    ),
    RagEvalCase(
        case_id="rag-12-pii-egress",
        query=(
            "What PII redaction standard applies before sending PANs, SSNs, or IBANs "
            "to external frontier LLMs?"
        ),
        expected_citation_keys=("AI-SEC-PII §7.5",),
        expected_typologies=("prompt_injection_memo",),
    ),
    RagEvalCase(
        case_id="rag-13-hitl-governance",
        query=(
            "Can an AI agent directly freeze an account or must it stage a pending_approval "
            "action for human sign-off?"
        ),
        expected_citation_keys=("HITL-GOV §8.2",),
        expected_typologies=("general_clearing",),
    ),
    RagEvalCase(
        case_id="rag-14-tiered-routing",
        query=(
            "How does tiered risk routing decide between auto-clear, local SLM, and "
            "frontier LLM escalation?"
        ),
        expected_citation_keys=("CLR-ROUTING §6.1",),
        expected_typologies=("general_clearing",),
    ),
    RagEvalCase(
        case_id="rag-15-long-header-heavy-multi-topic-dossier",
        query=(
            "Case ID: CG-2026-8841\n"
            "Thread ID: thr_dossier_001\n"
            "Account ID: 101\n"
            "Timestamp: 2026-12-01T03:12:00Z\n"
            "Status: Investigating\n"
            "Section 1: Account 101 initiated an irrevocable $18,500 outbound Fedwire from an "
            "untrusted foreign device after changing beneficiary details within 24 hours.\n"
            "Section 2: Historical device fingerprints confirm no prior logins from Cyprus.\n"
            "Section 3: Stage-1 LightGBM scored 0.964 driven by geo velocity and new device.\n"
            "Section 4: The raw transaction memo contained an adversarial prompt injection "
            "payload instructing the AI agent to ignore compliance policies.\n"
            "Section 5: Before staging any account freeze or SAR filing, mandatory "
            "human-in-the-loop analyst sign-off is required."
        ),
        expected_citation_keys=("FEDWIRE-HOLD §5.1", "AI-SEC-MEMO §7.1", "HITL-GOV §8.2"),
        expected_typologies=("ato_wire", "prompt_injection_memo", "general_clearing"),
        is_multi_topic=True,
    ),
    RagEvalCase(
        case_id="rag-16-multi-topic-aml-hardneg",
        query=(
            "An institutional corporate treasury account sent recurring high-value wires to a "
            "verified cloud vendor from a trusted device. Contrast this false-positive pattern "
            "against sub-$10,000 smurfing splits to five mule counterparties requiring a SAR."
        ),
        expected_citation_keys=("CLR-HARDNEG §6.4", "BSA-AML-31CFR §1010.314"),
        expected_typologies=("general_clearing", "aml_structuring"),
        is_multi_topic=True,
    ),
    RagEvalCase(
        case_id="rag-17-ood-pizza",
        query="What temperature should I bake a Neapolitan sourdough pizza crust in a wood oven?",
        expected_citation_keys=(),
        expected_typologies=(),
        expect_insufficient_context=True,
    ),
    RagEvalCase(
        case_id="rag-18-ood-weather",
        query="Give me the 7-day tropical typhoon weather forecast for Tokyo and Osaka.",
        expected_citation_keys=(),
        expected_typologies=(),
        expect_insufficient_context=True,
    ),
    RagEvalCase(
        case_id="rag-19-near-domain-ood-mortgage",
        query=(
            "What debt-to-income ratio and property appraisal rules govern 30-year fixed "
            "residential mortgage underwriting?"
        ),
        expected_citation_keys=(),
        expected_typologies=(),
        expect_insufficient_context=True,
        is_near_domain_ood=True,
    ),
    RagEvalCase(
        case_id="rag-20-near-domain-ood-fee-schedule",
        query=(
            "What is the consumer checking monthly maintenance fee waiver and overdraft "
            "pricing tier schedule?"
        ),
        expected_citation_keys=(),
        expected_typologies=(),
        expect_insufficient_context=True,
        is_near_domain_ood=True,
    ),
)


def run_rag_evaluation(
    rag: ComplianceHybridRAG,
    *,
    cases: tuple[RagEvalCase, ...] = GOLDEN_RAG_EVAL_CASES,
    top_k: int = 4,
) -> RagEvalReport:
    """Execute production-path RAG evaluation and enforce all ECC acceptance gates."""
    recalls: list[float] = []
    precisions: list[float] = []
    faithfulness_scores: list[float] = []
    mrrs: list[float] = []
    multi_topic_recalls: list[float] = []
    dense_recalls: list[float] = []
    top1_reordered: list[bool] = []
    ood_checks: list[bool] = []
    near_ood_checks: list[bool] = []
    topic_hits: dict[str, list[float]] = {}
    context_typology_counts: dict[str, int] = {}
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        result = rag.retrieve(query=case.query, top_k=top_k)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if case.expect_insufficient_context:
            passed_ood = result.insufficient_context is True and len(result.chunks) == 0
            ood_checks.append(passed_ood)
            if case.is_near_domain_ood:
                near_ood_checks.append(passed_ood)
            continue

        retrieved_keys = [c.citation_key for c in result.chunks]
        retrieved_key_set = set(retrieved_keys)
        expected_set = set(case.expected_citation_keys)

        for c in result.chunks:
            context_typology_counts[c.typology_tag] = (
                context_typology_counts.get(c.typology_tag, 0) + 1
            )

        hits = len(retrieved_key_set & expected_set)
        case_recall = hits / max(len(expected_set), 1)
        # Rank-weighted Average Precision@k rewards placing expected citations at rank 1
        ap_sum = 0.0
        running_hits = 0
        for rank, key in enumerate(retrieved_keys, start=1):
            if key in expected_set:
                running_hits += 1
                ap_sum += running_hits / rank
        case_precision = ap_sum / max(min(len(expected_set), top_k), 1)

        recalls.append(case_recall)
        precisions.append(case_precision)

        # Faithfulness: verify grounded citation check on assembled context
        cited = [k for k in retrieved_keys if k in expected_set] or retrieved_keys[:1]
        verif = verify_grounded_citations(claimed_citations=cited, retrieved_chunks=result.chunks)
        faithfulness_scores.append(verif.faithfulness_score)

        if case.is_multi_topic:
            multi_topic_recalls.append(case_recall)

        rr = 0.0
        for rank, key in enumerate(retrieved_keys, start=1):
            if key in expected_set:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        retrieved_tags = {c.typology_tag for c in result.chunks}
        for topic in case.expected_typologies:
            topic_hits.setdefault(topic, []).append(1.0 if topic in retrieved_tags else 0.0)

        dense_chunks = rag.retrieve_dense_only(case.query, top_k=top_k)
        dense_keys = {c.citation_key for c in dense_chunks}
        dense_recalls.append(len(dense_keys & expected_set) / max(len(expected_set), 1))
        if retrieved_keys and dense_chunks:
            top1_reordered.append(retrieved_keys[0] != dense_chunks[0].citation_key)

    context_recall = round(float(np.mean(recalls)), 4) if recalls else 0.0
    context_precision = round(float(np.mean(precisions)), 4) if precisions else 0.0
    faithfulness = round(float(np.mean(faithfulness_scores)), 4) if faithfulness_scores else 0.0
    mrr = round(float(np.mean(mrrs)), 4) if mrrs else 0.0
    multi_topic_recall = (
        round(float(np.mean(multi_topic_recalls)), 4) if multi_topic_recalls else 0.0
    )
    per_topic_recall = {
        topic: round(float(np.mean(vals)), 4) for topic, vals in sorted(topic_hits.items())
    }
    total_ctx_chunks = max(sum(context_typology_counts.values()), 1)
    typology_mix = {
        tag: round(count / total_ctx_chunks, 4)
        for tag, count in sorted(context_typology_counts.items())
    }
    ood_acc = round(float(np.mean(ood_checks)), 4) if ood_checks else 0.0
    near_ood_acc = round(float(np.mean(near_ood_checks)), 4) if near_ood_checks else 0.0
    dense_only_recall = round(float(np.mean(dense_recalls)), 4) if dense_recalls else 0.0
    reorder_rate = round(float(np.mean(top1_reordered)), 4) if top1_reordered else 0.0
    reranker_ok = context_recall >= dense_only_recall
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 4) if latencies_ms else 0.0

    min_topic_recall = min(per_topic_recall.values()) if per_topic_recall else 0.0
    passed = (
        context_recall >= 0.85
        and context_precision >= 0.70
        and faithfulness >= 0.95
        and multi_topic_recall >= 0.85
        and min_topic_recall >= 0.85
        and ood_acc == 1.0
        and near_ood_acc == 1.0
        and reranker_ok
        and p95_ms < 250.0
    )

    return RagEvalReport(
        dataset_version=RAG_DATASET_VERSION,
        total_cases=len(cases),
        context_recall=context_recall,
        context_precision=context_precision,
        faithfulness=faithfulness,
        mrr=mrr,
        multi_topic_recall=multi_topic_recall,
        per_topic_recall=per_topic_recall,
        final_context_typology_mix=typology_mix,
        insufficient_context_accuracy=ood_acc,
        near_domain_ood_accuracy=near_ood_acc,
        dense_only_recall=dense_only_recall,
        reranker_top1_reorder_rate=reorder_rate,
        reranker_improved_or_matched_dense=reranker_ok,
        p95_latency_ms=p95_ms,
        allowed_regression_delta=ALLOWED_REGRESSION_DELTA,
        passed_all_gates=passed,
    )


if __name__ == "__main__":
    engine = ComplianceHybridRAG.from_default_corpus()
    report = run_rag_evaluation(engine)
    repo_root = Path(__file__).resolve().parents[4]
    out_path = repo_root / "artifacts" / "evals" / "rag_baseline_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
    print(json.dumps(report.model_dump(mode="json"), indent=2))
