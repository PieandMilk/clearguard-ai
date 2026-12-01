"""Hardened MCP Ledger Client enforcing tool allowlists, dual RO/stager tokens, & byte caps."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlparse

import httpx

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_account_profile",
        "query_recent_transactions",
        "get_linked_counterparties",
        "check_device_geo_history",
    }
)
STAGED_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "stage_account_hold",
        "stage_wire_block",
        "stage_sar_filing",
    }
)
MAX_MCP_RESPONSE_BYTES = 65_536


def _validate_mcp_url(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid MCP server URL: scheme and host required")
    if parsed.username or parsed.password:
        raise ValueError("MCP server URL must not contain embedded credentials")
    return raw_url.strip().rstrip("/")


class McpLedgerClient:
    """Calls audited MCP Ledger tools with strict allowlists and RO vs stager token separation."""

    def __init__(
        self,
        *,
        server_url: str | None = None,
        stager_token: str | None = None,
        readonly_token: str | None = None,
        embedded_toolset: Any | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        if embedded_toolset is None and not (server_url and stager_token):
            raise RuntimeError(
                "McpLedgerClient requires embedded_toolset or (server_url, stager_token)"
            )
        self._server_url = _validate_mcp_url(server_url) if server_url else None
        self._stager_token = (stager_token or "").strip()
        self._readonly_token = (readonly_token or self._stager_token).strip()
        self._embedded = embedded_toolset
        self._timeout = timeout_seconds

    @staticmethod
    def _validate_tool_access(name: str, access_mode: str) -> None:
        if access_mode == "read_only":
            if name not in READ_ONLY_TOOLS:
                raise PermissionError(f"Tool '{name}' is not allowed under read_only access")
        elif access_mode == "staged_write":
            if name not in STAGED_WRITE_TOOLS:
                raise PermissionError(f"Tool '{name}' is not allowed under staged_write access")
        else:
            raise ValueError(f"Unsupported access_mode: {access_mode!r}")

    def call_tool(
        self,
        *,
        name: str,
        arguments: dict[str, Any],
        access_mode: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Invoke an allowlisted MCP tool and return (result_dict, redacted_audit_record)."""
        self._validate_tool_access(name, access_mode)
        t0 = time.perf_counter()

        if self._embedded is not None:
            handler = getattr(self._embedded, name)
            try:
                result = handler(**arguments)
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                record = {
                    "tool_name": name,
                    "access_mode": access_mode,
                    "duration_ms": duration_ms,
                    "succeeded": True,
                    "sanitization_events": int(result.get("sanitization_events", 0)),
                    "summary": self._summarize(name, result),
                }
                return result, record
            except Exception as exc:
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                code = type(exc).__name__
                record = {
                    "tool_name": name,
                    "access_mode": access_mode,
                    "duration_ms": duration_ms,
                    "succeeded": False,
                    "sanitization_events": 0,
                    "summary": code,
                }
                return {"error": code}, record

        # Remote HTTP Bearer call using scoped RO vs Stager token & hard byte cap
        assert self._server_url is not None
        token = self._readonly_token if access_mode == "read_only" else self._stager_token
        base = self._server_url
        endpoint = f"{base}/tools/call" if base.endswith("/mcp") else f"{base}/mcp/tools/call"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(
                timeout=httpx.Timeout(self._timeout), follow_redirects=False
            ) as client:
                resp = client.post(
                    endpoint, headers=headers, json={"name": name, "arguments": arguments}
                )
                resp.raise_for_status()
                raw = resp.content
                if len(raw) > MAX_MCP_RESPONSE_BYTES:
                    raise ValueError("MCP response exceeded hard byte cap")
                payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            code = type(exc).__name__
            record = {
                "tool_name": name,
                "access_mode": access_mode,
                "duration_ms": duration_ms,
                "succeeded": False,
                "sanitization_events": 0,
                "summary": code,
            }
            return {"error": code}, record

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if payload.get("is_error"):
            code = str(payload.get("error_code", "MCP_ERROR"))
            record = {
                "tool_name": name,
                "access_mode": access_mode,
                "duration_ms": duration_ms,
                "succeeded": False,
                "sanitization_events": 0,
                "summary": code,
            }
            return {"error": code}, record

        result = payload.get("result") or {}
        record = {
            "tool_name": name,
            "access_mode": access_mode,
            "duration_ms": duration_ms,
            "succeeded": True,
            "sanitization_events": int(result.get("sanitization_events", 0)),
            "summary": self._summarize(name, result),
        }
        return result, record

    @staticmethod
    def _summarize(name: str, result: dict[str, Any]) -> str:
        if name == "get_account_profile":
            return f"kyc={result.get('kyc_tier')} status={result.get('account_status')}"
        if name == "query_recent_transactions":
            return (
                f"txs={result.get('count', 0)} "
                f"injections={result.get('injection_detected_count', 0)}"
            )
        if name == "get_linked_counterparties":
            return (
                f"counterparties={result.get('distinct_counterparty_count', 0)} "
                f"ring={result.get('structuring_ring_suspected', False)}"
            )
        if name == "check_device_geo_history":
            return (
                f"devices={result.get('device_count', 0)} "
                f"untrusted={result.get('untrusted_device_count', 0)}"
            )
        if name.startswith("stage_"):
            return (
                f"action_id={result.get('staged_action_id')} status={result.get('approval_status')}"
            )
        return "ok"
