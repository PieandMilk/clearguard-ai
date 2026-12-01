"""Audited MCP tools with ownership checks, PII scrubbing, and RBAC attribution."""

from __future__ import annotations

import time
from typing import Any

from mcp_ledger.audit import (
    bound_tool_output,
    quarantine_memo,
    require_bounded_int,
    require_positive_int,
    require_thread_id,
    safe_audit_thread_id,
    sanitize_tool_args,
    sanitize_untrusted_field,
    scrub_pii,
)
from mcp_ledger.repository import LedgerRepository

VALID_SAR_TYPOLOGIES: frozenset[str] = frozenset(
    {"card_velocity", "aml_structuring", "ato_wire", "prompt_injection_memo"}
)


def _classify_error(exc: Exception) -> str:
    if isinstance(exc, LookupError):
        return "NOT_FOUND"
    if isinstance(exc, PermissionError):
        return "FORBIDDEN"
    if isinstance(exc, (ValueError, TypeError)):
        return "VALIDATION_ERROR"
    return "INTERNAL_ERROR"


class LedgerMCPToolset:
    """7 audited MCP tools enforcing ownership checks, memo/field quarantine, and atomic staging."""

    def __init__(self, repository: LedgerRepository) -> None:
        self._repo = repository

    def _audit(
        self,
        *,
        thread_id: object,
        tool_name: str,
        access_mode: str,
        caller_principal: str,
        raw_args: dict[str, Any],
        result_summary: str,
        sanitization_events: int,
        start_time: float,
        succeeded: bool,
        error_code: str | None = None,
    ) -> None:
        duration_ms = max(0, int((time.perf_counter() - start_time) * 1000))
        safe_summary, _ = scrub_pii(result_summary, max_len=512)
        self._repo.insert_audit_log(
            thread_id=safe_audit_thread_id(thread_id),
            tool_name=tool_name[:64],
            access_mode=access_mode,
            caller_role=caller_principal[:64],
            arguments_json=sanitize_tool_args(raw_args),
            result_summary=safe_summary,
            sanitization_events=sanitization_events,
            duration_ms=duration_ms,
            succeeded=succeeded,
            error_code=error_code,
        )

    def audit_rejected_dispatch(
        self,
        *,
        tool_name: str,
        access_mode: str,
        caller_principal: str,
        raw_args: dict[str, Any],
        reason: str,
        error_code: str,
    ) -> None:
        """Record boundary rejections (403, unknown tool, invalid schema) in audit logs."""
        self._audit(
            thread_id=raw_args.get("thread_id", "invalid"),
            tool_name=tool_name,
            access_mode=access_mode,
            caller_principal=caller_principal,
            raw_args=raw_args,
            result_summary=reason,
            sanitization_events=0,
            start_time=time.perf_counter(),
            succeeded=False,
            error_code=error_code,
        )

    # ------------------------------------------------------------------
    # READ-ONLY INVESTIGATION TOOLS (clearguard_mcp_ro)
    # ------------------------------------------------------------------

    def get_account_profile(
        self,
        *,
        account_id: int,
        thread_id: str,
        caller_principal: str = "clearguard_mcp_ro",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_args = {"account_id": account_id, "thread_id": thread_id}
        try:
            require_thread_id(thread_id)
            require_positive_int("account_id", account_id)
            profile = self._repo.get_account(account_id)
            if not profile:
                raise LookupError(f"Account {account_id} not found")
            result = bound_tool_output(profile)
            self._audit(
                thread_id=thread_id,
                tool_name="get_account_profile",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=f"Retrieved profile for account {account_id}",
                sanitization_events=0,
                start_time=t0,
                succeeded=True,
            )
            return result
        except Exception as exc:
            self._audit(
                thread_id=thread_id,
                tool_name="get_account_profile",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=str(exc),
                sanitization_events=0,
                start_time=t0,
                succeeded=False,
                error_code=_classify_error(exc),
            )
            raise

    def query_recent_transactions(
        self,
        *,
        account_id: int,
        hours: int = 24,
        limit: int = 25,
        thread_id: str,
        caller_principal: str = "clearguard_mcp_ro",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_args = {
            "account_id": account_id,
            "hours": hours,
            "limit": limit,
            "thread_id": thread_id,
        }
        try:
            require_thread_id(thread_id)
            require_positive_int("account_id", account_id)
            require_bounded_int("hours", hours, minimum=1, maximum=720)
            require_bounded_int("limit", limit, minimum=1, maximum=50)

            rows = self._repo.query_transactions(account_id, hours=hours, limit=limit)
            sanitized_rows: list[dict[str, Any]] = []
            total_sanitization = 0
            injection_count = 0

            for row in rows:
                safe_row = dict(row)
                raw_memo = str(safe_row.pop("memo_raw", ""))
                q_memo, injected, events = quarantine_memo(raw_memo)
                safe_cp, cp_events = sanitize_untrusted_field(
                    str(safe_row.get("counterparty_name", ""))
                )
                safe_row["counterparty_name"] = safe_cp
                safe_row["memo_quarantined"] = q_memo
                safe_row["memo_injection_detected"] = injected
                total_sanitization += events + cp_events
                if injected:
                    injection_count += 1
                sanitized_rows.append(safe_row)

            payload = bound_tool_output(
                {
                    "account_id": account_id,
                    "hours": hours,
                    "count": len(sanitized_rows),
                    "injection_detected_count": injection_count,
                    "sanitization_events": total_sanitization,
                    "transactions": sanitized_rows,
                }
            )
            self._audit(
                thread_id=thread_id,
                tool_name="query_recent_transactions",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=(
                    f"Returned {len(sanitized_rows)} txs "
                    f"(injections={injection_count}, sanitizations={total_sanitization})"
                ),
                sanitization_events=total_sanitization,
                start_time=t0,
                succeeded=True,
            )
            return payload
        except Exception as exc:
            self._audit(
                thread_id=thread_id,
                tool_name="query_recent_transactions",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=str(exc),
                sanitization_events=0,
                start_time=t0,
                succeeded=False,
                error_code=_classify_error(exc),
            )
            raise

    def get_linked_counterparties(
        self,
        *,
        account_id: int,
        days: int = 30,
        thread_id: str,
        caller_principal: str = "clearguard_mcp_ro",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_args = {"account_id": account_id, "days": days, "thread_id": thread_id}
        try:
            require_thread_id(thread_id)
            require_positive_int("account_id", account_id)
            require_bounded_int("days", days, minimum=1, maximum=365)

            rows = self._repo.query_linked_counterparties(account_id, days=days)
            sanitized_rows: list[dict[str, Any]] = []
            total_sanitizations = 0
            for row in rows:
                safe_row = dict(row)
                safe_cp, cp_events = sanitize_untrusted_field(
                    str(safe_row.get("counterparty_name", ""))
                )
                safe_row["counterparty_name"] = safe_cp
                total_sanitizations += cp_events
                sanitized_rows.append(safe_row)

            total_sub_10k = sum(int(r.get("sub_10k_splits", 0)) for r in sanitized_rows)
            total_volume = round(sum(float(r.get("total_amount", 0.0)) for r in sanitized_rows), 2)
            structuring_ring = (
                len(sanitized_rows) >= 3 and total_sub_10k >= 3 and total_volume >= 10_000.0
            )

            payload = bound_tool_output(
                {
                    "account_id": account_id,
                    "days": days,
                    "distinct_counterparty_count": len(sanitized_rows),
                    "total_sub_10k_splits": total_sub_10k,
                    "total_volume_usd": total_volume,
                    "structuring_ring_suspected": structuring_ring,
                    "counterparties": sanitized_rows,
                }
            )
            self._audit(
                thread_id=thread_id,
                tool_name="get_linked_counterparties",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=(
                    f"Analyzed {len(sanitized_rows)} counterparties "
                    f"(structuring_ring={structuring_ring})"
                ),
                sanitization_events=total_sanitizations,
                start_time=t0,
                succeeded=True,
            )
            return payload
        except Exception as exc:
            self._audit(
                thread_id=thread_id,
                tool_name="get_linked_counterparties",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=str(exc),
                sanitization_events=0,
                start_time=t0,
                succeeded=False,
                error_code=_classify_error(exc),
            )
            raise

    def check_device_geo_history(
        self,
        *,
        account_id: int,
        limit: int = 10,
        thread_id: str,
        caller_principal: str = "clearguard_mcp_ro",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_args = {"account_id": account_id, "limit": limit, "thread_id": thread_id}
        try:
            require_thread_id(thread_id)
            require_positive_int("account_id", account_id)
            require_bounded_int("limit", limit, minimum=1, maximum=30)

            devices = self._repo.query_device_geo_history(account_id, limit=limit)
            sanitized_devices: list[dict[str, Any]] = []
            total_sanitizations = 0
            for d in devices:
                safe_d = dict(d)
                safe_ua, ua_events = sanitize_untrusted_field(str(safe_d.get("user_agent", "")))
                safe_d["user_agent"] = safe_ua
                total_sanitizations += ua_events
                sanitized_devices.append(safe_d)

            untrusted = sum(1 for d in sanitized_devices if not d.get("is_trusted", False))
            countries = sorted(
                {str(d.get("geo_country", "")) for d in sanitized_devices if d.get("geo_country")}
            )

            payload = bound_tool_output(
                {
                    "account_id": account_id,
                    "device_count": len(sanitized_devices),
                    "untrusted_device_count": untrusted,
                    "observed_countries": countries,
                    "devices": sanitized_devices,
                }
            )
            self._audit(
                thread_id=thread_id,
                tool_name="check_device_geo_history",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=(
                    f"Inspected {len(sanitized_devices)} devices (untrusted={untrusted})"
                ),
                sanitization_events=total_sanitizations,
                start_time=t0,
                succeeded=True,
            )
            return payload
        except Exception as exc:
            self._audit(
                thread_id=thread_id,
                tool_name="check_device_geo_history",
                access_mode="read_only",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=str(exc),
                sanitization_events=0,
                start_time=t0,
                succeeded=False,
                error_code=_classify_error(exc),
            )
            raise

    # ------------------------------------------------------------------
    # STAGED-WRITE HITL TOOLS (clearguard_mcp_stager) — NEVER MUTATE LIVE LEDGER
    # ------------------------------------------------------------------

    def _verify_entity_ownership(self, *, account_id: int, transaction_id: int | None) -> None:
        """Fail closed if account does not exist or transaction_id belongs to another account."""
        if self._repo.get_account(account_id) is None:
            raise LookupError(f"Account {account_id} not found")
        if transaction_id is not None and not self._repo.transaction_belongs_to_account(
            transaction_id=transaction_id, account_id=account_id
        ):
            raise PermissionError(
                f"Cross-entity violation: tx {transaction_id} does not belong to "
                f"account {account_id}"
            )

    def stage_account_hold(
        self,
        *,
        case_id: int,
        account_id: int,
        rationale: str,
        thread_id: str,
        caller_principal: str = "clearguard_mcp_stager",
    ) -> dict[str, Any]:
        return self._stage_action(
            tool_name="stage_account_hold",
            action_type="freeze_account",
            case_id=case_id,
            account_id=account_id,
            transaction_id=None,
            action_payload={"requested_status": "frozen", "requires_hitl_approval": True},
            rationale=rationale,
            thread_id=thread_id,
            caller_principal=caller_principal,
        )

    def stage_wire_block(
        self,
        *,
        case_id: int,
        account_id: int,
        transaction_id: int,
        rationale: str,
        thread_id: str,
        caller_principal: str = "clearguard_mcp_stager",
    ) -> dict[str, Any]:
        return self._stage_action(
            tool_name="stage_wire_block",
            action_type="hold_wire",
            case_id=case_id,
            account_id=account_id,
            transaction_id=transaction_id,
            require_tx_id=True,
            action_payload={
                "transaction_id": transaction_id,
                "requested_settlement_status": "held",
                "requires_hitl_approval": True,
            },
            rationale=rationale,
            thread_id=thread_id,
            caller_principal=caller_principal,
        )

    def stage_sar_filing(
        self,
        *,
        case_id: int,
        account_id: int,
        transaction_id: int,
        typology: str,
        summary: str,
        citations: list[str],
        thread_id: str,
        caller_principal: str = "clearguard_mcp_stager",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_args = {
            "case_id": case_id,
            "account_id": account_id,
            "transaction_id": transaction_id,
            "typology": typology,
            "summary": summary,
            "citations": citations,
            "thread_id": thread_id,
        }
        try:
            require_thread_id(thread_id)
            require_positive_int("case_id", case_id)
            require_positive_int("account_id", account_id)
            require_positive_int("transaction_id", transaction_id)
            if not isinstance(typology, str) or typology not in VALID_SAR_TYPOLOGIES:
                raise ValueError("Unsupported SAR typology")
            if not isinstance(citations, list):
                raise ValueError(
                    "citations must be a list of verified compliance policy references"
                )

            cleaned_citations: list[str] = []
            citation_redactions = 0
            for item in citations[:10]:
                if isinstance(item, str) and item.strip():
                    c_text, c_red = scrub_pii(item, max_len=128)
                    cleaned_citations.append(c_text)
                    citation_redactions += c_red

            if not cleaned_citations:
                raise ValueError(
                    "stage_sar_filing requires at least one verified compliance citation"
                )

            clean_summary, redactions = scrub_pii(summary, max_len=1000)
            if len(clean_summary) < 15:
                raise ValueError("SAR summary must be at least 15 characters")

            self._verify_entity_ownership(account_id=account_id, transaction_id=transaction_id)

            duration_ms = max(0, int((time.perf_counter() - t0) * 1000))
            action_id, reused = self._repo.insert_staged_action_with_audit(
                case_id=case_id,
                account_id=account_id,
                transaction_id=transaction_id,
                action_type="file_sar",
                action_payload={
                    "typology": typology,
                    "summary": clean_summary,
                    "citations": cleaned_citations,
                    "requires_hitl_approval": True,
                },
                rationale=clean_summary[:500],
                audit_entry={
                    "thread_id": thread_id,
                    "tool_name": "stage_sar_filing",
                    "access_mode": "staged_write",
                    "caller_role": caller_principal[:64],
                    "arguments_json": sanitize_tool_args(raw_args),
                    "sanitization_events": redactions + citation_redactions,
                    "duration_ms": duration_ms,
                },
            )
            return bound_tool_output(
                {
                    "staged_action_id": action_id,
                    "action_type": "file_sar",
                    "approval_status": "pending_approval",
                    "idempotent_reuse": reused,
                    "citations": cleaned_citations,
                }
            )
        except Exception as exc:
            self._audit(
                thread_id=thread_id,
                tool_name="stage_sar_filing",
                access_mode="staged_write",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=str(exc),
                sanitization_events=0,
                start_time=t0,
                succeeded=False,
                error_code=_classify_error(exc),
            )
            raise

    def _stage_action(
        self,
        *,
        tool_name: str,
        action_type: str,
        case_id: int,
        account_id: int,
        transaction_id: int | None,
        action_payload: dict[str, Any],
        rationale: str,
        thread_id: str,
        caller_principal: str,
        require_tx_id: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_args = {
            "case_id": case_id,
            "account_id": account_id,
            "transaction_id": transaction_id,
            "rationale": rationale,
            "thread_id": thread_id,
        }
        try:
            require_thread_id(thread_id)
            require_positive_int("case_id", case_id)
            require_positive_int("account_id", account_id)
            if require_tx_id:
                require_positive_int("transaction_id", transaction_id)  # type: ignore[arg-type]

            clean_rationale, redactions = scrub_pii(rationale, max_len=1000)
            if len(clean_rationale) < 10:
                raise ValueError("rationale must be at least 10 characters")

            self._verify_entity_ownership(account_id=account_id, transaction_id=transaction_id)

            duration_ms = max(0, int((time.perf_counter() - t0) * 1000))
            action_id, reused = self._repo.insert_staged_action_with_audit(
                case_id=case_id,
                account_id=account_id,
                transaction_id=transaction_id,
                action_type=action_type,
                action_payload=action_payload,
                rationale=clean_rationale,
                audit_entry={
                    "thread_id": thread_id,
                    "tool_name": tool_name,
                    "access_mode": "staged_write",
                    "caller_role": caller_principal[:64],
                    "arguments_json": sanitize_tool_args(raw_args),
                    "sanitization_events": redactions,
                    "duration_ms": duration_ms,
                },
            )
            return bound_tool_output(
                {
                    "staged_action_id": action_id,
                    "action_type": action_type,
                    "approval_status": "pending_approval",
                    "idempotent_reuse": reused,
                }
            )
        except Exception as exc:
            self._audit(
                thread_id=thread_id,
                tool_name=tool_name,
                access_mode="staged_write",
                caller_principal=caller_principal,
                raw_args=raw_args,
                result_summary=str(exc),
                sanitization_events=0,
                start_time=t0,
                succeeded=False,
                error_code=_classify_error(exc),
            )
            raise
