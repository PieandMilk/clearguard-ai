"""Hardened Containerized MCP Ledger Server (MCP v2 Streamable HTTP + Scoped RBAC Auth).

Addresses every ECC fastapi-reviewer & agent-security-hardening finding:
  - Distinct caller-level RBAC scopes: read_only vs staged_write (emits 401 vs 403).
  - Real FastAPI lifespan wiring MCPServer.session_manager.run().
  - Non-HTTP ASGI scopes fail closed on /mcp/stream.
  - Typed Pydantic v2 request/response models & bounded asyncio.to_thread execution timeout.
  - Fail-closed runtime DB configuration (requires explicit MCP_ALLOW_IN_MEMORY_DEMO=true).
"""

from __future__ import annotations

import asyncio
import hmac
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, status
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from mcp_ledger.audit import scrub_pii
from mcp_ledger.repository import (
    InMemoryLedgerRepository,
    LedgerRepository,
    PostgresLedgerRepository,
)
from mcp_ledger.tools import LedgerMCPToolset

ScopeType = Literal["read_only", "staged_write"]


class McpServerSettings(BaseSettings):
    """Typed pydantic-settings configuration for the MCP Ledger Server."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    mcp_readonly_database_url: str = ""
    mcp_stager_database_url: str = ""
    mcp_allow_in_memory_demo: bool = False
    mcp_auth_token: str = ""
    mcp_readonly_token: str = ""
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=8010, ge=1, le=65535)
    tool_timeout_seconds: float = Field(default=10.0, gt=0.1, le=60.0)


class CallerPrincipal(BaseModel):
    """Authenticated caller identity and RBAC tool scopes."""

    model_config = ConfigDict(frozen=True)

    principal_id: str
    scopes: frozenset[ScopeType]


class ToolCallRequest(BaseModel):
    """Strict schema for invoking an MCP ledger tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., min_length=1, max_length=64)
    arguments: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str
    service: str
    protocol: str


class ToolDescriptor(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    access_mode: ScopeType
    description: str
    required_args: list[str]
    optional_args: list[str] = Field(default_factory=list)


class ToolListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    server: str
    caller_scopes: list[str]
    tools: list[ToolDescriptor]


class ToolCallResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool: str
    is_error: bool
    result: dict[str, Any] | None = None
    error: str | None = None
    error_code: str | None = None


TOOL_DESCRIPTORS: tuple[ToolDescriptor, ...] = (
    ToolDescriptor(
        name="get_account_profile",
        access_mode="read_only",
        description="Fetch account KYC tier, status, home geography, and average volumes.",
        required_args=["account_id", "thread_id"],
    ),
    ToolDescriptor(
        name="query_recent_transactions",
        access_mode="read_only",
        description="Query recent clearing transactions with PII-scrubbed, quarantined memos.",
        required_args=["account_id", "thread_id"],
        optional_args=["hours", "limit"],
    ),
    ToolDescriptor(
        name="get_linked_counterparties",
        access_mode="read_only",
        description="Analyze counterparty fan-out and sub-$10,000 AML structuring splits.",
        required_args=["account_id", "thread_id"],
        optional_args=["days"],
    ),
    ToolDescriptor(
        name="check_device_geo_history",
        access_mode="read_only",
        description="Inspect trusted vs untrusted devices and observed geolocation history.",
        required_args=["account_id", "thread_id"],
        optional_args=["limit"],
    ),
    ToolDescriptor(
        name="stage_account_hold",
        access_mode="staged_write",
        description="Stage a pending_approval account freeze for Human-in-the-Loop sign-off.",
        required_args=["case_id", "account_id", "rationale", "thread_id"],
    ),
    ToolDescriptor(
        name="stage_wire_block",
        access_mode="staged_write",
        description="Stage a pending_approval wire hold for Human-in-the-Loop sign-off.",
        required_args=["case_id", "account_id", "transaction_id", "rationale", "thread_id"],
    ),
    ToolDescriptor(
        name="stage_sar_filing",
        access_mode="staged_write",
        description="Stage a pending_approval SAR filing requiring verified compliance citations.",
        required_args=[
            "case_id",
            "account_id",
            "transaction_id",
            "typology",
            "summary",
            "citations",
            "thread_id",
        ],
    ),
)

TOOL_SCOPE_MAP: dict[str, ScopeType] = {d.name: d.access_mode for d in TOOL_DESCRIPTORS}


def build_mcp_server(toolset: LedgerMCPToolset) -> MCPServer:
    """Register all 7 audited ClearGuard ledger tools with typed schemas on MCP v2 MCPServer."""
    mcp = MCPServer(
        name="clearguard-mcp-ledger",
        title="ClearGuard AI — Audited Fintech Clearing & HITL MCP Server",
        version="1.0.0",
    )

    @mcp.tool()
    def get_account_profile(
        account_id: Annotated[int, Field(ge=1, description="Clearing account ID")],
        thread_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")],
    ) -> dict[str, Any]:
        """Read-only: Retrieve account KYC profile, status, and volume baselines."""
        return toolset.get_account_profile(account_id=account_id, thread_id=thread_id)

    @mcp.tool()
    def query_recent_transactions(
        account_id: Annotated[int, Field(ge=1)],
        thread_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")],
        hours: Annotated[int, Field(ge=1, le=720)] = 24,
        limit: Annotated[int, Field(ge=1, le=50)] = 25,
    ) -> dict[str, Any]:
        """Read-only: Retrieve recent clearing transactions with quarantined memos."""
        return toolset.query_recent_transactions(
            account_id=account_id, hours=hours, limit=limit, thread_id=thread_id
        )

    @mcp.tool()
    def get_linked_counterparties(
        account_id: Annotated[int, Field(ge=1)],
        thread_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")],
        days: Annotated[int, Field(ge=1, le=365)] = 30,
    ) -> dict[str, Any]:
        """Read-only: Analyze counterparty network and sub-$10,000 structuring splits."""
        return toolset.get_linked_counterparties(
            account_id=account_id, days=days, thread_id=thread_id
        )

    @mcp.tool()
    def check_device_geo_history(
        account_id: Annotated[int, Field(ge=1)],
        thread_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")],
        limit: Annotated[int, Field(ge=1, le=30)] = 10,
    ) -> dict[str, Any]:
        """Read-only: Inspect device trust status and historical geolocations."""
        return toolset.check_device_geo_history(
            account_id=account_id, limit=limit, thread_id=thread_id
        )

    @mcp.tool()
    def stage_account_hold(
        case_id: Annotated[int, Field(ge=1)],
        account_id: Annotated[int, Field(ge=1)],
        rationale: Annotated[str, Field(min_length=10, max_length=1000)],
        thread_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")],
    ) -> dict[str, Any]:
        """Staged write: Queue an account freeze pending mandatory Human-in-the-Loop approval."""
        return toolset.stage_account_hold(
            case_id=case_id, account_id=account_id, rationale=rationale, thread_id=thread_id
        )

    @mcp.tool()
    def stage_wire_block(
        case_id: Annotated[int, Field(ge=1)],
        account_id: Annotated[int, Field(ge=1)],
        transaction_id: Annotated[int, Field(ge=1)],
        rationale: Annotated[str, Field(min_length=10, max_length=1000)],
        thread_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")],
    ) -> dict[str, Any]:
        """Staged write: Queue a wire settlement hold pending Human-in-the-Loop approval."""
        return toolset.stage_wire_block(
            case_id=case_id,
            account_id=account_id,
            transaction_id=transaction_id,
            rationale=rationale,
            thread_id=thread_id,
        )

    @mcp.tool()
    def stage_sar_filing(
        case_id: Annotated[int, Field(ge=1)],
        account_id: Annotated[int, Field(ge=1)],
        transaction_id: Annotated[int, Field(ge=1)],
        typology: Literal["card_velocity", "aml_structuring", "ato_wire", "prompt_injection_memo"],
        summary: Annotated[str, Field(min_length=15, max_length=1000)],
        citations: Annotated[list[str], Field(min_length=1, max_length=10)],
        thread_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")],
    ) -> dict[str, Any]:
        """Staged write: Queue a grounded SAR filing pending Human-in-the-Loop sign-off."""
        return toolset.stage_sar_filing(
            case_id=case_id,
            account_id=account_id,
            transaction_id=transaction_id,
            typology=typology,
            summary=summary,
            citations=citations,
            thread_id=thread_id,
        )

    return mcp


def create_mcp_http_app(
    *,
    repository: LedgerRepository,
    auth_token: str,
    readonly_token: str | None = None,
    tool_timeout_seconds: float = 10.0,
) -> FastAPI:
    """Construct the authenticated FastAPI + MCP v2 Streamable HTTP app with scoped RBAC."""
    if not auth_token or len(auth_token.strip()) < 12:
        raise RuntimeError("MCP_AUTH_TOKEN must be set (>= 12 chars); failing closed.")

    stager_token = auth_token.strip()
    ro_token = (
        readonly_token.strip() if readonly_token and len(readonly_token.strip()) >= 12 else None
    )

    toolset = LedgerMCPToolset(repository=repository)
    mcp_server = build_mcp_server(toolset)
    mcp_stream_app = mcp_server.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "mcp-ledger-server:*"],
        ),
    )

    dispatch_map = {
        "get_account_profile": toolset.get_account_profile,
        "query_recent_transactions": toolset.query_recent_transactions,
        "get_linked_counterparties": toolset.get_linked_counterparties,
        "check_device_geo_history": toolset.check_device_geo_history,
        "stage_account_hold": toolset.stage_account_hold,
        "stage_wire_block": toolset.stage_wire_block,
        "stage_sar_filing": toolset.stage_sar_filing,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(
        title="ClearGuard AI — MCP Ledger Server",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    def authenticate_caller(request: Request) -> CallerPrincipal:
        authorization = request.headers.get("authorization")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or malformed Bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        provided = authorization[7:].strip()
        if hmac.compare_digest(provided, stager_token):
            return CallerPrincipal(
                principal_id="orchestrator_stager",
                scopes=frozenset({"read_only", "staged_write"}),
            )
        if ro_token and hmac.compare_digest(provided, ro_token):
            return CallerPrincipal(
                principal_id="investigator_readonly",
                scopes=frozenset({"read_only"}),
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid MCP Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service="clearguard-mcp-ledger",
            protocol="mcp-streamable-http",
        )

    @app.post("/mcp/tools/list", response_model=ToolListResponse)
    async def list_tools(
        principal: CallerPrincipal = Depends(authenticate_caller),  # noqa: B008
    ) -> ToolListResponse:
        visible = [d for d in TOOL_DESCRIPTORS if d.access_mode in principal.scopes]
        return ToolListResponse(
            server="clearguard-mcp-ledger",
            caller_scopes=sorted(principal.scopes),
            tools=visible,
        )

    @app.post("/mcp/tools/call", response_model=ToolCallResponse)
    async def call_tool(
        req: ToolCallRequest,
        principal: CallerPrincipal = Depends(authenticate_caller),  # noqa: B008
    ) -> ToolCallResponse:
        handler = dispatch_map.get(req.name)
        if handler is None:
            toolset.audit_rejected_dispatch(
                tool_name=req.name,
                access_mode="read_only",
                caller_principal=principal.principal_id,
                raw_args=req.arguments,
                reason="Unknown MCP tool requested",
                error_code="UNKNOWN_TOOL",
            )
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown MCP tool: {req.name}",
            )

        required_scope = TOOL_SCOPE_MAP[req.name]
        if required_scope not in principal.scopes:
            toolset.audit_rejected_dispatch(
                tool_name=req.name,
                access_mode=required_scope,
                caller_principal=principal.principal_id,
                raw_args=req.arguments,
                reason=f"Principal '{principal.principal_id}' lacks scope '{required_scope}'",
                error_code="FORBIDDEN",
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient scope: '{required_scope}' required for {req.name}",
            )

        call_kwargs = {**req.arguments, "caller_principal": principal.principal_id}
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(handler, **call_kwargs),
                timeout=tool_timeout_seconds,
            )
            return ToolCallResponse(tool=req.name, is_error=False, result=result)
        except TimeoutError:
            toolset.audit_rejected_dispatch(
                tool_name=req.name,
                access_mode=required_scope,
                caller_principal=principal.principal_id,
                raw_args=req.arguments,
                reason="Tool execution timed out",
                error_code="TIMEOUT",
            )
            return ToolCallResponse(
                tool=req.name,
                is_error=True,
                error="Tool execution timed out",
                error_code="TIMEOUT",
            )
        except TypeError:
            toolset.audit_rejected_dispatch(
                tool_name=req.name,
                access_mode=required_scope,
                caller_principal=principal.principal_id,
                raw_args=req.arguments,
                reason="Invalid or unexpected tool arguments",
                error_code="INVALID_ARGUMENTS",
            )
            return ToolCallResponse(
                tool=req.name,
                is_error=True,
                error="Invalid or unexpected tool arguments",
                error_code="INVALID_ARGUMENTS",
            )
        except PermissionError as exc:
            safe_msg, _ = scrub_pii(str(exc), max_len=256)
            return ToolCallResponse(
                tool=req.name, is_error=True, error=safe_msg, error_code="FORBIDDEN"
            )
        except (ValueError, LookupError) as exc:
            safe_msg, _ = scrub_pii(str(exc), max_len=256)
            code = "NOT_FOUND" if isinstance(exc, LookupError) else "VALIDATION_ERROR"
            return ToolCallResponse(tool=req.name, is_error=True, error=safe_msg, error_code=code)
        except Exception:
            return ToolCallResponse(
                tool=req.name,
                is_error=True,
                error="Internal MCP ledger error",
                error_code="INTERNAL_ERROR",
            )

    async def authenticated_mcp_asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        """Fail-closed Bearer ASGI gate around official MCP v2 Streamable HTTP app."""
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 4401})
            return

        headers = {k.lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
        auth = headers.get(b"authorization", "")
        provided = auth[7:].strip() if auth.startswith("Bearer ") else ""
        authorized = hmac.compare_digest(provided, stager_token) or (
            ro_token is not None and hmac.compare_digest(provided, ro_token)
        )
        if not authorized:
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"www-authenticate", b"Bearer"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b'{"error":"unauthorized"}'})
            return

        await mcp_stream_app(scope, receive, send)

    app.mount("/mcp/stream", authenticated_mcp_asgi)
    return app


def create_runtime_app(settings: McpServerSettings | None = None) -> FastAPI:
    """Fail-closed ASGI factory: requires Postgres DSNs unless demo mode is explicitly opted in."""
    cfg = settings or McpServerSettings()
    ro_dsn = cfg.mcp_readonly_database_url.strip()
    stager_dsn = cfg.mcp_stager_database_url.strip()

    repo: LedgerRepository
    if ro_dsn or stager_dsn:
        repo = PostgresLedgerRepository(readonly_dsn=ro_dsn, stager_dsn=stager_dsn)
    elif cfg.mcp_allow_in_memory_demo:
        repo = InMemoryLedgerRepository.with_demo_seed()
    else:
        raise RuntimeError(
            "MCP_READONLY_DATABASE_URL and MCP_STAGER_DATABASE_URL must be set "
            "(or set MCP_ALLOW_IN_MEMORY_DEMO=true explicitly for demo mode)."
        )

    return create_mcp_http_app(
        repository=repo,
        auth_token=cfg.mcp_auth_token,
        readonly_token=cfg.mcp_readonly_token or None,
        tool_timeout_seconds=cfg.tool_timeout_seconds,
    )


if __name__ == "__main__":
    import uvicorn

    cfg = McpServerSettings()
    uvicorn.run(
        create_runtime_app(cfg),
        host=cfg.mcp_host,
        port=cfg.mcp_port,
        limit_concurrency=100,
        timeout_keep_alive=15,
    )
