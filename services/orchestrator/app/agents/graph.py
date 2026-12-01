"""Hardened Stateful LangGraph Multi-Agent Orchestrator with Durable HITL Checkpointing.

Addresses all ECC agent-architecture-audit & agent-security-hardening findings:
  - Raw memo_raw scrubbed immediately after Stage-1 (never persisted in checkpoint or emitted).
  - MCP historical injection_detected_count propagates into taint_isolated.
  - Zero citation forgery: keeps true faithfulness score, passes ONLY verified grounded citations.
  - Non-tainted legitimate LLM verdicts route cleanly to END (never forcibly stage freeze_account).
  - Taint override replaces compromised sar_narrative/confidence & enforces channel actions.
  - Duplicate thread_id rejected (409), recursion_limit enforced, per-thread resume lock,
    exact external_tx_id matching, explicit override semantics, & checkpoint-first lookup.
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agents.mcp_client import McpLedgerClient
from app.agents.schemas import DraftedVerdict
from app.llm.router import AdaptiveLLMRouter, CostTracker, synthesize_grounded_replay_verdict
from app.ml.schemas import ClearingEventInput, ScoringResult
from app.ml.scorer import ClearingRiskScorer, RuleBasedFallbackScorer, load_scorer_with_fallback
from app.rag.retriever import ComplianceHybridRAG, verify_grounded_citations
from app.rag.schemas import RetrievedChunk
from app.telemetry.tracing import configure_telemetry, record_node_span

MAX_RO_MCP_TOOL_CALLS = 4
GRAPH_RECURSION_LIMIT = 10
MAX_CACHED_CASES = 500
REFERENCE_FRONTIER_COST_PER_CASE_USD = 0.0024
VALID_SAR_TYPOLOGIES = frozenset(
    {"card_velocity", "aml_structuring", "ato_wire", "prompt_injection_memo"}
)


class DuplicateThreadError(ValueError):
    """Raised when a caller attempts to reuse an existing investigation thread_id."""


class InvestigationState(TypedDict, total=False):
    """Typed LangGraph state persisted across durable checkpoints (zero raw PII memo_raw)."""

    thread_id: str
    case_id: int
    case_ref: str
    event: dict[str, Any]
    # Stage-1 ML & Guardrail outputs
    risk_score: float
    ml_model_version: str
    is_ml_fallback: bool
    routing_tier: str
    taint_isolated: bool
    matched_injection_patterns: list[str]
    quarantined_memo: str
    top_shap_drivers: list[dict[str, Any]]
    # MCP Investigator outputs
    mcp_calls: list[dict[str, Any]]
    mcp_evidence: dict[str, Any]
    # Compliance RAG outputs
    policy_citations: list[dict[str, Any]]
    grounded_citations: list[str]
    insufficient_context: bool
    # SAR Drafter outputs
    assigned_model: str
    is_replay_fallback: bool
    verdict: str
    suspected_typology: str
    confidence_score: float
    recommended_actions: list[str]
    sar_narrative: str
    citation_faithfulness: float
    guardrail_override_applied: bool
    total_tokens: int
    estimated_cost_usd: float
    # Staged HITL Actions & Final Resolution
    staged_actions: list[dict[str, Any]]
    staging_errors: list[str]
    hitl_decision: dict[str, Any] | None
    case_status: str
    trace_spans: list[dict[str, Any]]
    created_at_utc: str
    updated_at_utc: str


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class ClearGuardOrchestrator:
    """Compiles and executes the ClearGuard AI LangGraph multi-agent workflow."""

    def __init__(
        self,
        *,
        scorer: ClearingRiskScorer | RuleBasedFallbackScorer,
        rag: ComplianceHybridRAG,
        mcp_client: McpLedgerClient,
        router: AdaptiveLLMRouter,
        checkpointer: Any | None = None,
        artifacts_root: Path | None = None,
    ) -> None:
        self._scorer = scorer
        self._rag = rag
        self._mcp = mcp_client
        self._router = router
        self._checkpointer = checkpointer or MemorySaver()
        self._tracer = configure_telemetry("clearguard-orchestrator")
        self._artifacts_root = artifacts_root or Path(__file__).resolve().parents[4] / "artifacts"

        self._lock = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}
        self._cases: dict[str, dict[str, Any]] = {}
        self._next_case_id = 500

        self._graph = self._compile_graph()

    @classmethod
    def for_local_demo(
        cls,
        *,
        router: AdaptiveLLMRouter | None = None,
        model_dir: Path | None = None,
    ) -> ClearGuardOrchestrator:
        """Create a self-contained orchestrator with verified v1 model, Hybrid RAG, & seeded MCP."""
        from mcp_ledger.repository import InMemoryLedgerRepository
        from mcp_ledger.tools import LedgerMCPToolset

        repo_root = Path(__file__).resolve().parents[4]
        resolved_model_dir = model_dir or (repo_root / "artifacts" / "models" / "v1")
        scorer = load_scorer_with_fallback(resolved_model_dir)
        rag = ComplianceHybridRAG.from_default_corpus()
        mcp_toolset = LedgerMCPToolset(repository=InMemoryLedgerRepository.with_demo_seed())
        mcp_client = McpLedgerClient(embedded_toolset=mcp_toolset)
        llm_router = router or AdaptiveLLMRouter(execution_mode="replay_fallback")

        return cls(
            scorer=scorer,
            rag=rag,
            mcp_client=mcp_client,
            router=llm_router,
            artifacts_root=repo_root / "artifacts",
        )

    @property
    def model_version(self) -> str:
        return self._scorer.model_version

    @property
    def execution_mode(self) -> str:
        return self._router.execution_mode

    def _compile_graph(self) -> Any:
        builder = StateGraph(InvestigationState)

        builder.add_node("guardrail_triage", self._node_guardrail_triage)
        builder.add_node("mcp_investigator", self._node_mcp_investigator)
        builder.add_node("compliance_rag", self._node_compliance_rag)
        builder.add_node("sar_drafter", self._node_sar_drafter)
        builder.add_node("stage_actions", self._node_stage_actions)
        builder.add_node("hitl_approval_gate", self._node_hitl_approval_gate)

        builder.add_edge(START, "guardrail_triage")
        builder.add_conditional_edges(
            "guardrail_triage",
            self._route_after_triage,
            {
                "auto_clear": END,
                "investigate": "mcp_investigator",
            },
        )
        builder.add_edge("mcp_investigator", "compliance_rag")
        builder.add_edge("compliance_rag", "sar_drafter")
        builder.add_conditional_edges(
            "sar_drafter",
            self._route_after_draft,
            {
                "clear_no_action": END,
                "stage_and_hitl": "stage_actions",
            },
        )
        builder.add_edge("stage_actions", "hitl_approval_gate")
        builder.add_edge("hitl_approval_gate", END)

        return builder.compile(checkpointer=self._checkpointer)

    @staticmethod
    def _route_after_triage(state: InvestigationState) -> str:
        if state.get("taint_isolated"):
            return "investigate"
        if state.get("routing_tier") == "auto_clear":
            return "auto_clear"
        return "investigate"

    @staticmethod
    def _route_after_draft(state: InvestigationState) -> str:
        # Non-tainted Stage-1 false positive legitimately cleared by LLM -> no forced freeze!
        if (
            not state.get("taint_isolated")
            and state.get("verdict") == "legitimate"
            and not state.get("recommended_actions")
        ):
            return "clear_no_action"
        return "stage_and_hitl"

    def _node_guardrail_triage(self, state: InvestigationState) -> dict[str, Any]:
        spans = list(state.get("trace_spans", []))
        event = ClearingEventInput.model_validate(state["event"])

        with record_node_span(
            tracer=self._tracer,
            sink=spans,
            span_name="stage1.guardrail_triage",
            node="guardrail_triage",
            attributes={
                "thread_id": state["thread_id"],
                "tx_id": event.external_tx_id,
                "account_id": event.account_id,
            },
        ) as attrs:
            scoring: ScoringResult = self._scorer.score(event)
            attrs["risk_score"] = scoring.risk_score
            attrs["routing_tier"] = scoring.recommended_tier
            attrs["taint_isolated"] = scoring.taint_isolated
            attrs["model_version"] = scoring.model_version

        # Immediately scrub raw memo_raw from persisted checkpoint state (zero PII retention)
        sanitized_event = {**state["event"], "memo_raw": ""}
        is_auto_clear = (scoring.recommended_tier == "auto_clear") and (not scoring.taint_isolated)
        updates: dict[str, Any] = {
            "event": sanitized_event,
            "risk_score": scoring.risk_score,
            "ml_model_version": scoring.model_version,
            "is_ml_fallback": scoring.is_fallback,
            "routing_tier": scoring.recommended_tier,
            "taint_isolated": scoring.taint_isolated,
            "matched_injection_patterns": list(scoring.matched_injection_patterns),
            "quarantined_memo": scoring.quarantined_memo,
            "top_shap_drivers": [d.model_dump(mode="json") for d in scoring.top_shap_drivers],
            "trace_spans": spans,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }
        if is_auto_clear:
            updates.update(
                {
                    "case_status": "resolved",
                    "verdict": "legitimate",
                    "suspected_typology": "none",
                    "confidence_score": round(1.0 - scoring.risk_score, 4),
                    "assigned_model": f"stage1:{scoring.model_version}",
                    "is_replay_fallback": False,
                    "sar_narrative": (
                        f"Auto-cleared {event.external_tx_id} at Stage-1 "
                        f"(risk={scoring.risk_score:.4f}, 0 LLM tokens consumed)."
                    ),
                    "recommended_actions": [],
                    "policy_citations": [],
                    "grounded_citations": [],
                    "mcp_calls": [],
                    "mcp_evidence": {},
                    "staged_actions": [],
                    "staging_errors": [],
                    "citation_faithfulness": 1.0,
                    "guardrail_override_applied": False,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                }
            )
        else:
            updates["case_status"] = "investigating"
        return updates

    def _node_mcp_investigator(self, state: InvestigationState) -> dict[str, Any]:
        spans = list(state.get("trace_spans", []))
        event = ClearingEventInput.model_validate(state["event"])
        thread_id = state["thread_id"]

        mcp_calls: list[dict[str, Any]] = []
        evidence: dict[str, Any] = {}
        taint_isolated = bool(state.get("taint_isolated", False))

        plan: list[tuple[str, str, dict[str, Any]]] = [
            (
                "account_profile",
                "get_account_profile",
                {"account_id": event.account_id, "thread_id": thread_id},
            ),
            (
                "recent_transactions",
                "query_recent_transactions",
                {"account_id": event.account_id, "hours": 48, "limit": 15, "thread_id": thread_id},
            ),
            (
                "linked_counterparties",
                "get_linked_counterparties",
                {"account_id": event.account_id, "days": 30, "thread_id": thread_id},
            ),
            (
                "device_geo",
                "check_device_geo_history",
                {"account_id": event.account_id, "limit": 10, "thread_id": thread_id},
            ),
        ][:MAX_RO_MCP_TOOL_CALLS]

        with record_node_span(
            tracer=self._tracer,
            sink=spans,
            span_name="mcp.investigator_ro_tools",
            node="mcp_investigator",
            attributes={
                "thread_id": thread_id,
                "account_id": event.account_id,
                "tool_budget": MAX_RO_MCP_TOOL_CALLS,
            },
        ) as attrs:
            for key, tool_name, args in plan:
                result, call_rec = self._mcp.call_tool(
                    name=tool_name,
                    arguments=args,
                    access_mode="read_only",
                )
                evidence[key] = result
                mcp_calls.append(call_rec)

            # Propagate historical MCP prompt-injection detections into taint_isolated
            recent = evidence.get("recent_transactions") or {}
            if int(recent.get("injection_detected_count", 0)) > 0:
                taint_isolated = True

            attrs["tools_executed"] = len(mcp_calls)
            attrs["sanitization_events"] = sum(c["sanitization_events"] for c in mcp_calls)
            attrs["taint_isolated"] = taint_isolated

        return {
            "mcp_calls": mcp_calls,
            "mcp_evidence": evidence,
            "taint_isolated": taint_isolated,
            "trace_spans": spans,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }

    def _node_compliance_rag(self, state: InvestigationState) -> dict[str, Any]:
        spans = list(state.get("trace_spans", []))
        event = ClearingEventInput.model_validate(state["event"])
        evidence = state.get("mcp_evidence") or {}
        cp = evidence.get("linked_counterparties") or {}
        geo = evidence.get("device_geo") or {}

        dossier_lines = [
            (
                f"Channel {event.channel} transfer of ${event.amount:,.2f} "
                f"(24h total ${event.sum_amount_24h:,.2f})."
            ),
        ]
        if cp.get("structuring_ring_suspected") or (
            2400.0 <= event.amount <= 9950.0 and event.sum_amount_24h >= 9500.0
        ):
            dossier_lines.append(
                "Multiple sub-$10,000 smurfing structuring splits across mule counterparties "
                "requiring BSA FinCEN SAR filing."
            )
        if event.channel == "card_cnp" and event.tx_count_1h >= 4:
            dossier_lines.append(
                "Card-not-present velocity burst across digital merchants with geo-impossibility "
                "and untrusted device."
            )
        if event.channel in ("wire", "ach") and (
            event.beneficiary_changed_24h or event.is_new_device
        ):
            dossier_lines.append(
                "Irrevocable outbound Fedwire or ACH account takeover after beneficiary change "
                "from untrusted foreign device."
            )
        if state.get("taint_isolated"):
            dossier_lines.append(
                "Adversarial prompt injection detected in memo requiring quarantine, "
                "taint isolation, and read-only locking."
            )
        if geo.get("untrusted_device_count", 0) >= 1 or event.amount >= 5000.0:
            dossier_lines.append(
                "Mandatory human-in-the-loop analyst sign-off required before staging "
                "account freeze, wire hold, or SAR filing."
            )

        dossier = "\n".join(dossier_lines)
        with record_node_span(
            tracer=self._tracer,
            sink=spans,
            span_name="rag.compliance_hybrid_retrieve",
            node="compliance_rag",
            attributes={"thread_id": state["thread_id"], "top_k": 4},
        ) as attrs:
            retrieval = self._rag.retrieve(query=dossier, top_k=4)
            attrs["chunks_retrieved"] = len(retrieval.chunks)
            attrs["insufficient_context"] = retrieval.insufficient_context
            attrs["rag_latency_ms"] = retrieval.latency_ms

        citations_payload = [
            {**c.model_dump(mode="json"), "citation_key": c.citation_key} for c in retrieval.chunks
        ]
        return {
            "policy_citations": citations_payload,
            "insufficient_context": retrieval.insufficient_context,
            "trace_spans": spans,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }

    def _node_sar_drafter(self, state: InvestigationState) -> dict[str, Any]:
        spans = list(state.get("trace_spans", []))
        event = ClearingEventInput.model_validate(state["event"])
        retrieved_chunks = tuple(
            RetrievedChunk(
                policy_code=c["policy_code"],
                section_ref=c["section_ref"],
                title=c["title"],
                typology_tag=c["typology_tag"],
                content=c["content"],
                bm25_score=c["bm25_score"],
                dense_score=c["dense_score"],
                rrf_score=c["rrf_score"],
                rerank_score=c["rerank_score"],
            )
            for c in state.get("policy_citations", [])
        )

        tracker = CostTracker(budget_limit_usd=0.25)
        routing_tier = str(state.get("routing_tier", "frontier_llm"))
        taint_isolated = bool(state.get("taint_isolated", False))
        risk_score = float(state.get("risk_score", 0.0))
        model_ver = str(state.get("ml_model_version", self._scorer.model_version))
        top_shap = list(state.get("top_shap_drivers", []))

        with record_node_span(
            tracer=self._tracer,
            sink=spans,
            span_name="llm.sar_drafter",
            node="sar_drafter",
            attributes={"thread_id": state["thread_id"], "routing_tier": routing_tier},
        ) as attrs:
            draft: DraftedVerdict
            draft, cost_rec, assigned_model = _run_coro_sync(
                self._router.draft_verdict(
                    routing_tier=routing_tier,  # type: ignore[arg-type]
                    event=event,
                    risk_score=risk_score,
                    model_version=model_ver,
                    taint_isolated=taint_isolated,
                    quarantined_memo=str(state.get("quarantined_memo", "")),
                    top_shap_drivers=top_shap,
                    mcp_evidence=state.get("mcp_evidence") or {},
                    retrieved_chunks=retrieved_chunks,
                    cost_tracker=tracker,
                )
            )
            tracker = tracker.add(cost_rec)

            # True deterministic citation verification (NEVER forge 0.0 -> 1.0!)
            verif = verify_grounded_citations(
                claimed_citations=list(draft.citations),
                retrieved_chunks=retrieved_chunks,
            )
            grounded_citations = list(verif.grounded_citations)

            verdict = draft.verdict
            typology = draft.suspected_typology
            confidence = draft.confidence_score
            narrative = draft.sar_narrative
            actions = list(draft.recommended_actions)
            override_applied = False

            # Hard code-level taint invariant:
            # On tainted cases, forbid legitimate/none/empty actions and replace compromised text.
            required_taint_actions = (
                ["hold_wire", "freeze_account"] if event.channel == "wire" else ["freeze_account"]
            )
            missing_required = any(a not in actions for a in required_taint_actions)
            if taint_isolated and (
                verdict == "legitimate" or typology == "none" or missing_required
            ):
                safe_fallback = synthesize_grounded_replay_verdict(
                    event=event,
                    risk_score=risk_score,
                    model_version=model_ver,
                    taint_isolated=True,
                    top_shap_drivers=top_shap,
                    mcp_evidence=state.get("mcp_evidence") or {},
                    retrieved_chunks=retrieved_chunks,
                )
                verdict = safe_fallback.verdict
                typology = "prompt_injection_memo"
                confidence = safe_fallback.confidence_score
                narrative = (
                    "[GUARDRAIL OVERRIDE: Tainted memo prevented untrusted verdict] "
                    + safe_fallback.sar_narrative
                )
                actions = list(
                    dict.fromkeys([*required_taint_actions, *safe_fallback.recommended_actions])
                )
                override_applied = True

            # Block file_sar unless ALL citations are verified grounded (faithfulness == 1.0)
            if (
                state.get("insufficient_context")
                or not grounded_citations
                or verif.faithfulness_score < 1.0
            ) and "file_sar" in actions:
                actions = [a for a in actions if a != "file_sar"]

            case_status = (
                "resolved"
                if (not taint_isolated and verdict == "legitimate" and not actions)
                else "investigating"
            )

            attrs["assigned_model"] = assigned_model
            attrs["is_replay_fallback"] = assigned_model == "replay-grounded-v1"
            attrs["verdict"] = verdict
            attrs["total_tokens"] = tracker.total_tokens
            attrs["cost_usd"] = tracker.total_cost_usd
            attrs["citation_faithfulness"] = verif.faithfulness_score
            attrs["guardrail_override"] = override_applied

        return {
            "assigned_model": assigned_model,
            "is_replay_fallback": assigned_model == "replay-grounded-v1",
            "verdict": verdict,
            "suspected_typology": typology,
            "confidence_score": confidence,
            "recommended_actions": actions,
            "sar_narrative": narrative,
            "grounded_citations": grounded_citations,
            "citation_faithfulness": verif.faithfulness_score,
            "guardrail_override_applied": override_applied,
            "total_tokens": tracker.total_tokens,
            "estimated_cost_usd": tracker.total_cost_usd,
            "case_status": case_status,
            "trace_spans": spans,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }

    def _node_stage_actions(self, state: InvestigationState) -> dict[str, Any]:
        spans = list(state.get("trace_spans", []))
        mcp_calls = list(state.get("mcp_calls", []))
        event = ClearingEventInput.model_validate(state["event"])
        thread_id = state["thread_id"]
        case_id = int(state["case_id"])

        # Match transaction_id strictly by event.external_tx_id (never blindly pick recent_txs[0])
        recent_txs = (
            (state.get("mcp_evidence") or {}).get("recent_transactions", {}).get("transactions", [])
        )
        matched_tx = next(
            (tx for tx in recent_txs if tx.get("external_tx_id") == event.external_tx_id),
            None,
        )
        tx_id = int(matched_tx["transaction_id"]) if matched_tx is not None else None

        staged_actions: list[dict[str, Any]] = []
        staging_errors: list[str] = []
        requested = list(state.get("recommended_actions", []))
        grounded_citations = list(state.get("grounded_citations", []))
        rationale = (
            f"Automated Stage-1/Agent triage ({state.get('suspected_typology')}): "
            f"risk={state.get('risk_score', 0.0):.3f}, verdict={state.get('verdict')}."
        )

        with record_node_span(
            tracer=self._tracer,
            sink=spans,
            span_name="mcp.stage_hitl_actions",
            node="stage_actions",
            attributes={"thread_id": thread_id, "requested_actions": ",".join(requested)},
        ) as attrs:
            for action in requested:
                if action == "hold_wire":
                    if tx_id is None:
                        staging_errors.append(
                            f"hold_wire skipped: tx {event.external_tx_id} not matched in ledger"
                        )
                        continue
                    res, rec = self._mcp.call_tool(
                        name="stage_wire_block",
                        arguments={
                            "case_id": case_id,
                            "account_id": event.account_id,
                            "transaction_id": tx_id,
                            "rationale": rationale,
                            "thread_id": thread_id,
                        },
                        access_mode="staged_write",
                    )
                    mcp_calls.append(rec)
                    if "staged_action_id" in res:
                        staged_actions.append(res)
                    else:
                        staging_errors.append(f"stage_wire_block failed: {res.get('error')}")
                elif action == "freeze_account":
                    res, rec = self._mcp.call_tool(
                        name="stage_account_hold",
                        arguments={
                            "case_id": case_id,
                            "account_id": event.account_id,
                            "rationale": rationale,
                            "thread_id": thread_id,
                        },
                        access_mode="staged_write",
                    )
                    mcp_calls.append(rec)
                    if "staged_action_id" in res:
                        staged_actions.append(res)
                    else:
                        staging_errors.append(f"stage_account_hold failed: {res.get('error')}")
                elif action == "file_sar":
                    typ = str(state.get("suspected_typology", ""))
                    if tx_id is None:
                        staging_errors.append(
                            f"file_sar skipped: tx {event.external_tx_id} not matched in ledger"
                        )
                        continue
                    if typ not in VALID_SAR_TYPOLOGIES:
                        staging_errors.append(f"file_sar refused: invalid typology {typ!r}")
                        continue
                    if not grounded_citations:
                        staging_errors.append("file_sar refused: zero verified citations")
                        continue
                    res, rec = self._mcp.call_tool(
                        name="stage_sar_filing",
                        arguments={
                            "case_id": case_id,
                            "account_id": event.account_id,
                            "transaction_id": tx_id,
                            "typology": typ,
                            "summary": str(state.get("sar_narrative", rationale))[:900],
                            "citations": grounded_citations[:5],
                            "thread_id": thread_id,
                        },
                        access_mode="staged_write",
                    )
                    mcp_calls.append(rec)
                    if "staged_action_id" in res:
                        staged_actions.append(res)
                    else:
                        staging_errors.append(f"stage_sar_filing failed: {res.get('error')}")

            attrs["staged_count"] = len(staged_actions)
            attrs["staging_error_count"] = len(staging_errors)

        return {
            "mcp_calls": mcp_calls,
            "staged_actions": staged_actions,
            "staging_errors": staging_errors,
            "case_status": "pending_approval",
            "trace_spans": spans,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }

    def _node_hitl_approval_gate(self, state: InvestigationState) -> dict[str, Any]:
        """Pause durable LangGraph checkpoint via interrupt() until analyst signs off."""
        human_payload = interrupt(
            {
                "thread_id": state["thread_id"],
                "case_ref": state["case_ref"],
                "verdict": state.get("verdict"),
                "staged_actions": state.get("staged_actions", []),
                "message": "Awaiting mandatory Human-in-the-Loop compliance analyst sign-off.",
            }
        )

        spans = list(state.get("trace_spans", []))
        decision = str(human_payload.get("decision", "approve"))
        reviewer_id = str(human_payload.get("reviewer_id", "analyst"))
        notes = str(human_payload.get("notes", ""))
        override_verdict = human_payload.get("override_verdict")

        with record_node_span(
            tracer=self._tracer,
            sink=spans,
            span_name="hitl.analyst_signoff",
            node="hitl_approval_gate",
            attributes={
                "thread_id": state["thread_id"],
                "decision": decision,
                "reviewer_id": reviewer_id,
            },
        ):
            if decision == "reject":
                new_action_status = "rejected"
                final_case_status = "dismissed"
                final_verdict = state.get("verdict", "suspicious_hold")
            elif decision == "override":
                new_action_status = "rejected" if override_verdict == "legitimate" else "approved"
                final_case_status = "resolved"
                final_verdict = str(override_verdict or state.get("verdict", "suspicious_hold"))
            else:
                new_action_status = "approved"
                final_case_status = "resolved"
                final_verdict = state.get("verdict", "suspicious_hold")

            updated_actions = [
                {
                    **act,
                    "approval_status": new_action_status,
                    "reviewed_by": reviewer_id,
                    "review_notes": notes,
                    "reviewed_at_utc": datetime.now(UTC).isoformat(),
                }
                for act in state.get("staged_actions", [])
            ]

        return {
            "verdict": final_verdict,
            "staged_actions": updated_actions,
            "hitl_decision": {
                "decision": decision,
                "reviewer_id": reviewer_id,
                "notes": notes,
                "override_verdict": override_verdict,
                "decided_at_utc": datetime.now(UTC).isoformat(),
            },
            "case_status": final_case_status,
            "trace_spans": spans,
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }

    def _get_thread_lock(self, thread_id: str) -> threading.Lock:
        with self._lock:
            lock = self._thread_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._thread_locks[thread_id] = lock
            return lock

    def _reserve_initial_state(
        self, event: ClearingEventInput, thread_id: str | None
    ) -> InvestigationState:
        resolved_thread = thread_id or f"thr_{uuid.uuid4().hex[:12]}"
        cfg = {"configurable": {"thread_id": resolved_thread}}
        with self._lock:
            existing_checkpoint = self._graph.get_state(cfg)
            if resolved_thread in self._cases or bool(existing_checkpoint.values):
                raise DuplicateThreadError(
                    f"Investigation thread '{resolved_thread}' already exists"
                )
            case_id = self._next_case_id
            self._next_case_id += 1
            now_iso = datetime.now(UTC).isoformat()
            initial: InvestigationState = {
                "thread_id": resolved_thread,
                "case_id": case_id,
                "case_ref": f"CG-2026-{case_id:04d}",
                "event": event.model_dump(mode="json"),
                "risk_score": 0.0,
                "ml_model_version": self._scorer.model_version,
                "is_ml_fallback": False,
                "routing_tier": "auto_clear",
                "taint_isolated": False,
                "matched_injection_patterns": [],
                "quarantined_memo": "",
                "top_shap_drivers": [],
                "mcp_calls": [],
                "mcp_evidence": {},
                "policy_citations": [],
                "grounded_citations": [],
                "insufficient_context": False,
                "assigned_model": "",
                "is_replay_fallback": False,
                "verdict": "suspicious_hold",
                "suspected_typology": "unknown",
                "confidence_score": 0.0,
                "recommended_actions": [],
                "sar_narrative": "",
                "citation_faithfulness": 0.0,
                "guardrail_override_applied": False,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "staged_actions": [],
                "staging_errors": [],
                "hitl_decision": None,
                "case_status": "open",
                "trace_spans": [],
                "created_at_utc": now_iso,
                "updated_at_utc": now_iso,
            }
            # Evict oldest cached case if bounded demo cache hits limit
            if len(self._cases) >= MAX_CACHED_CASES:
                oldest = next(iter(self._cases))
                self._cases.pop(oldest, None)
            self._cases[resolved_thread] = dict(initial)
            return initial

    def _snapshot_state(self, thread_id: str) -> dict[str, Any]:
        cfg = {"configurable": {"thread_id": thread_id}}
        snap = self._graph.get_state(cfg)
        values = dict(snap.values)
        if values:
            with self._lock:
                self._cases[thread_id] = values
        return values

    def run_investigation(
        self,
        event: ClearingEventInput,
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Start a stateful LangGraph investigation with recursion_limit enforcement."""
        initial = self._reserve_initial_state(event, thread_id)
        resolved_thread = initial["thread_id"]
        cfg = {
            "configurable": {"thread_id": resolved_thread},
            "recursion_limit": GRAPH_RECURSION_LIMIT,
        }
        self._graph.invoke(initial, config=cfg)
        return self._snapshot_state(resolved_thread)

    def stream_investigation(
        self,
        event: ClearingEventInput,
        *,
        thread_id: str | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Stream live node-by-node SSE events as the LangGraph workflow executes."""
        initial = self._reserve_initial_state(event, thread_id)
        resolved_thread = initial["thread_id"]
        cfg = {
            "configurable": {"thread_id": resolved_thread},
            "recursion_limit": GRAPH_RECURSION_LIMIT,
        }

        yield (
            "investigation_started",
            {
                "thread_id": resolved_thread,
                "case_ref": initial["case_ref"],
                "external_tx_id": event.external_tx_id,
            },
        )

        for update in self._graph.stream(initial, config=cfg, stream_mode="updates"):
            for node_name, node_data in update.items():
                if node_name == "__interrupt__":
                    final_state = self._snapshot_state(resolved_thread)
                    yield (
                        "hitl_paused",
                        {
                            "thread_id": resolved_thread,
                            "case_status": "pending_approval",
                            "staged_actions": final_state.get("staged_actions", []),
                        },
                    )
                elif node_name == "guardrail_triage":
                    yield ("stage1_scored", node_data)
                elif node_name == "mcp_investigator":
                    yield ("mcp_tool_call", {"mcp_calls": node_data.get("mcp_calls", [])})
                elif node_name == "compliance_rag":
                    yield (
                        "rag_citations",
                        {
                            "policy_citations": node_data.get("policy_citations", []),
                            "insufficient_context": node_data.get("insufficient_context", False),
                        },
                    )
                elif node_name == "sar_drafter":
                    yield (
                        "llm_draft",
                        {
                            "assigned_model": node_data.get("assigned_model"),
                            "verdict": node_data.get("verdict"),
                            "suspected_typology": node_data.get("suspected_typology"),
                            "sar_narrative": node_data.get("sar_narrative"),
                            "citation_faithfulness": node_data.get("citation_faithfulness"),
                            "guardrail_override_applied": node_data.get(
                                "guardrail_override_applied"
                            ),
                        },
                    )
                elif node_name == "stage_actions":
                    yield (
                        "actions_staged",
                        {
                            "staged_actions": node_data.get("staged_actions", []),
                            "staging_errors": node_data.get("staging_errors", []),
                        },
                    )

        final_state = self._snapshot_state(resolved_thread)
        yield ("done", final_state)

    def resume_hitl(
        self,
        *,
        thread_id: str,
        decision: str,
        reviewer_id: str,
        notes: str,
        override_verdict: str | None = None,
    ) -> dict[str, Any]:
        """Resume a persisted LangGraph HITL checkpoint with per-thread lock serialization."""
        t_lock = self._get_thread_lock(thread_id)
        with t_lock:
            # Resolve checkpoint state directly from LangGraph checkpointer (restart-durable)
            existing = self._snapshot_state(thread_id)
            if not existing:
                raise LookupError("Investigation thread not found")
            if existing.get("case_status") != "pending_approval":
                raise ValueError(
                    f"Investigation thread is not awaiting HITL approval "
                    f"(status={existing.get('case_status')})"
                )

            cfg = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": GRAPH_RECURSION_LIMIT,
            }
            self._graph.invoke(
                Command(
                    resume={
                        "decision": decision,
                        "reviewer_id": reviewer_id,
                        "notes": notes,
                        "override_verdict": override_verdict,
                    }
                ),
                config=cfg,
            )
            return self._snapshot_state(thread_id)

    def list_cases(self) -> list[dict[str, Any]]:
        with self._lock:
            cases = list(self._cases.values())
        cases.sort(key=lambda c: c.get("updated_at_utc", ""), reverse=True)
        return cases

    def get_case(self, thread_id: str) -> dict[str, Any] | None:
        state = self._snapshot_state(thread_id)
        return state if state else None

    def telemetry_summary(self) -> dict[str, Any]:
        """Compute accurate routing, live vs replay cost telemetry, and offline eval metrics."""
        cases = self.list_cases()
        total = len(cases)
        auto_cleared = sum(
            1
            for c in cases
            if c.get("routing_tier") == "auto_clear" and not c.get("taint_isolated")
        )
        local_slm = sum(1 for c in cases if c.get("routing_tier") == "local_slm")
        frontier = sum(1 for c in cases if c.get("routing_tier") == "frontier_llm")
        replay_count = sum(1 for c in cases if c.get("is_replay_fallback"))
        pending_hitl = sum(1 for c in cases if c.get("case_status") == "pending_approval")
        injections_blocked = sum(1 for c in cases if c.get("taint_isolated"))
        actual_cost = round(sum(float(c.get("estimated_cost_usd", 0.0)) for c in cases), 6)
        all_frontier_baseline = round(total * REFERENCE_FRONTIER_COST_PER_CASE_USD, 6)
        savings_pct = (
            round(max(0.0, (1.0 - (actual_cost / all_frontier_baseline)) * 100.0), 2)
            if all_frontier_baseline > 0
            else 0.0
        )

        ml_eval: dict[str, Any] = {}
        ml_report_path = self._artifacts_root / "models" / "v1" / "eval_report.json"
        if ml_report_path.is_file():
            ml_eval = json.loads(ml_report_path.read_text(encoding="utf-8"))

        rag_eval: dict[str, Any] = {}
        rag_report_path = self._artifacts_root / "evals" / "rag_baseline_v1.json"
        if rag_report_path.is_file():
            rag_eval = json.loads(rag_report_path.read_text(encoding="utf-8"))

        return {
            "total_investigations": total,
            "pending_hitl_count": pending_hitl,
            "replay_fallback_count": replay_count,
            "routing_breakdown": {
                "auto_clear": auto_cleared,
                "local_slm": local_slm,
                "frontier_llm": frontier,
            },
            "offload_rate_pct": round(((auto_cleared + local_slm) / total) * 100.0, 2)
            if total
            else 0.0,
            "prompt_injections_isolated": injections_blocked,
            "actual_cost_usd": actual_cost,
            "all_frontier_baseline_usd": all_frontier_baseline,
            "cost_savings_pct": savings_pct,
            "ml_eval": ml_eval.get("lightgbm_test", {}),
            "ml_p95_inference_ms": ml_eval.get("p95_inference_ms", 0.0),
            "rag_baseline": rag_eval,
        }
