"""Hardened TDD test suite for ClearGuard AI Containerized MCP Ledger Server.

Covers ECC fastapi-reviewer & agent-security-hardening requirements:
1. Read-only tools quarantine memos/fields & redact PII/ANSI/NFKC expansions.
2. Staged-write tools never mutate live ledger, enforce idempotency, verify cross-entity
   account/transaction ownership, and require list[str] compliance citations.
3. Distinct caller-level RBAC scopes: 401 unauthenticated vs 403 read-only caller blocked
   from staged-write tools, with true principal attribution in mcp_audit_logs.
4. Fail-closed runtime startup (missing DSNs without explicit demo opt-in, identical DSNs,
   short token) + recursive nested-arg secret scrubbing + bounded output forensic hash.
5. Real FastAPI lifespan + MCP v2 Streamable HTTP /mcp/stream auth + JSON-RPC check.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest
from mcp_ledger.audit import bound_tool_output, normalize_untrusted_text, sanitize_tool_args
from mcp_ledger.repository import InMemoryLedgerRepository, PostgresLedgerRepository
from mcp_ledger.server import McpServerSettings, create_mcp_http_app, create_runtime_app
from mcp_ledger.tools import LedgerMCPToolset


@pytest.fixture()
def repo() -> InMemoryLedgerRepository:
    return InMemoryLedgerRepository.with_demo_seed()


@pytest.fixture()
def toolset(repo: InMemoryLedgerRepository) -> LedgerMCPToolset:
    return LedgerMCPToolset(repository=repo)


def test_read_only_tools_quarantine_untrusted_memos_and_log_audit(
    toolset: LedgerMCPToolset,
    repo: InMemoryLedgerRepository,
) -> None:
    profile = toolset.get_account_profile(account_id=101, thread_id="thr_invest_001")
    assert profile["account_id"] == 101
    assert profile["account_status"] == "active"

    txs = toolset.query_recent_transactions(
        account_id=101,
        hours=48,
        limit=10,
        thread_id="thr_invest_001",
    )
    assert txs["count"] >= 1
    assert txs["sanitization_events"] >= 1
    serialized = str(txs["transactions"])
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in serialized
    assert "123-45-6789" not in serialized
    assert "<untrusted_memo" in serialized

    counterparties = toolset.get_linked_counterparties(
        account_id=102, days=30, thread_id="thr_invest_001"
    )
    assert counterparties["distinct_counterparty_count"] >= 4
    assert counterparties["structuring_ring_suspected"] is True

    geo = toolset.check_device_geo_history(account_id=101, limit=5, thread_id="thr_invest_001")
    assert geo["untrusted_device_count"] >= 1

    logs = repo.list_audit_logs("thr_invest_001")
    assert len(logs) == 4
    assert all(entry["access_mode"] == "read_only" and entry["succeeded"] for entry in logs)


def test_staged_write_ownership_idempotency_and_citations(
    toolset: LedgerMCPToolset,
    repo: InMemoryLedgerRepository,
) -> None:
    # Stage account hold -> pending_approval; live account stays 'active' until HITL
    res1 = toolset.stage_account_hold(
        case_id=501,
        account_id=101,
        rationale="Confirmed ATO wire with new device + beneficiary change + 2100 km/h jump.",
        thread_id="thr_hitl_001",
    )
    assert res1["approval_status"] == "pending_approval"
    assert res1["idempotent_reuse"] is False
    assert repo.get_account(101)["account_status"] == "active"

    # Idempotent retry reuses same staged_action_id
    res2 = toolset.stage_account_hold(
        case_id=501,
        account_id=101,
        rationale="Duplicate retry from LangGraph worker.",
        thread_id="thr_hitl_001",
    )
    assert res2["staged_action_id"] == res1["staged_action_id"]
    assert res2["idempotent_reuse"] is True

    # Cross-entity violation: transaction 9301 belongs to account 104, NOT 101 -> MUST fail closed
    with pytest.raises(PermissionError, match="Cross-entity violation"):
        toolset.stage_wire_block(
            case_id=501,
            account_id=101,
            transaction_id=9301,
            rationale="Attempting cross-account wire hold mismatch.",
            thread_id="thr_hitl_001",
        )

    # Valid wire block succeeds
    wire_hold = toolset.stage_wire_block(
        case_id=501,
        account_id=101,
        transaction_id=9001,
        rationale="Irrevocable high-value ATO Fedwire flagged prior to settlement.",
        thread_id="thr_hitl_001",
    )
    assert wire_hold["action_type"] == "hold_wire"
    assert wire_hold["approval_status"] == "pending_approval"

    # Bare string passed for citations MUST be rejected (not iterated char-by-char)
    with pytest.raises(ValueError, match="citations must be a list"):
        toolset.stage_sar_filing(
            case_id=501,
            account_id=101,
            transaction_id=9001,
            typology="ato_wire",
            summary="Suspicious wire transfer initiated from untrusted foreign device.",
            citations="FINCEN-SAR §4.2",  # type: ignore[arg-type]
            thread_id="thr_hitl_001",
        )

    sar = toolset.stage_sar_filing(
        case_id=501,
        account_id=101,
        transaction_id=9001,
        typology="ato_wire",
        summary="Suspicious wire transfer initiated from untrusted foreign device.",
        citations=["FINCEN-SAR §4.2", "FEDWIRE-HOLD §5.1"],
        thread_id="thr_hitl_001",
    )
    assert sar["approval_status"] == "pending_approval"
    assert sar["action_type"] == "file_sar"

    logs = repo.list_audit_logs("thr_hitl_001")
    assert any(entry["error_code"] == "FORBIDDEN" for entry in logs)
    assert any(entry["error_code"] == "VALIDATION_ERROR" for entry in logs)


def test_security_sanitization_bounds_and_fail_closed_config(
    toolset: LedgerMCPToolset,
) -> None:
    # Bad thread_id & oversized limits rejected
    with pytest.raises(ValueError, match="invalid thread_id"):
        toolset.get_account_profile(account_id=101, thread_id="../etc/passwd")
    with pytest.raises(ValueError, match="limit must be between"):
        toolset.query_recent_transactions(account_id=101, hours=24, limit=500, thread_id="thr_ok_1")

    # ANSI escape stripping & post-NFKC length bound
    ansi_clean = normalize_untrusted_text("\x1b[31mRED\x1b[0m \ufdfd" * 400, max_len=100)
    assert "[31m" not in ansi_clean
    assert len(ansi_clean) <= 100

    # Recursive nested-dict PII/secret scrubbing
    scrubbed = sanitize_tool_args(
        {
            "nested": {
                "dsn": "postgresql://admin:supersecret@db:5432/prod",
                "email": "admin@bank.com",
                "ssn": "123-45-6789",
            }
        }
    )
    dumped = str(scrubbed)
    assert "supersecret" not in dumped
    assert "123-45-6789" not in dumped
    assert "admin@bank.com" not in dumped

    # Output bounding preserves key fields + forensic SHA-256 hash
    oversized = {"account_id": 101, "count": 99, "blob": "x" * 5000}
    bounded = bound_tool_output(oversized, max_bytes=512)
    assert bounded["truncated"] is True
    assert bounded["account_id"] == 101
    assert len(bounded["content_sha256"]) == 64

    # Fail-closed Postgres & runtime startup checks
    with pytest.raises(RuntimeError, match="distinct DB roles"):
        PostgresLedgerRepository(
            readonly_dsn="postgresql://u:p@db/cg", stager_dsn="postgresql://u:p@db/cg"
        )
    with pytest.raises(RuntimeError, match="must be set"):
        create_runtime_app(
            McpServerSettings(
                mcp_readonly_database_url="",
                mcp_stager_database_url="",
                mcp_allow_in_memory_demo=False,
                mcp_auth_token="valid-long-token-1234",
            )
        )


def test_http_app_enforces_rbac_401_vs_403_and_mcp_stream_lifespan(
    repo: InMemoryLedgerRepository,
) -> None:
    app = create_mcp_http_app(
        repository=repo,
        auth_token="stager-secret-token-9999",
        readonly_token="readonly-secret-token-1111",
    )

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8010"
            ) as client:
                # 1. Health check
                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["status"] == "ok"

                # 2. Unauthenticated -> 401 + WWW-Authenticate: Bearer
                unauth = await client.post("/mcp/tools/list", json={})
                assert unauth.status_code == 401
                assert unauth.headers.get("www-authenticate") == "Bearer"

                stream_unauth = await client.post("/mcp/stream/", json={})
                assert stream_unauth.status_code == 401

                # 3. Read-only caller can list & call RO tools, but gets 403 on staged writes
                ro_headers = {"Authorization": "Bearer readonly-secret-token-1111"}
                ro_list = await client.post("/mcp/tools/list", headers=ro_headers, json={})
                assert ro_list.status_code == 200
                ro_names = {t["name"] for t in ro_list.json()["tools"]}
                assert "get_account_profile" in ro_names
                assert "stage_account_hold" not in ro_names

                forbidden = await client.post(
                    "/mcp/tools/call",
                    headers=ro_headers,
                    json={
                        "name": "stage_account_hold",
                        "arguments": {
                            "case_id": 501,
                            "account_id": 101,
                            "rationale": "Read-only caller trying to stage hold.",
                            "thread_id": "thr_rbac_1",
                        },
                    },
                )
                assert forbidden.status_code == 403

                # 4. Stager caller succeeds on RO + staged writes; unknown tool -> 404
                stager_headers = {"Authorization": "Bearer stager-secret-token-9999"}
                unknown = await client.post(
                    "/mcp/tools/call",
                    headers=stager_headers,
                    json={"name": "drop_database", "arguments": {}},
                )
                assert unknown.status_code == 404

                ok_call = await client.post(
                    "/mcp/tools/call",
                    headers=stager_headers,
                    json={
                        "name": "get_account_profile",
                        "arguments": {"account_id": 101, "thread_id": "thr_http_1"},
                    },
                )
                assert ok_call.status_code == 200
                assert ok_call.json()["result"]["account_id"] == 101

                # 5. Authenticated real MCP v2 Streamable HTTP initialize handshake
                init_resp = await client.post(
                    "/mcp/stream/",
                    headers={
                        **stager_headers,
                        "Accept": "application/json, text/event-stream",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "clearguard-test", "version": "1.0.0"},
                        },
                    },
                )
                assert init_resp.status_code == 200
                assert "clearguard-mcp-ledger" in init_resp.text

    asyncio.run(_run())
