"""Hardened ClearGuard AI FastAPI Orchestrator API (REST + Async SSE + Optional RBAC Auth)."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Path, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app.agents.graph import ClearGuardOrchestrator, DuplicateThreadError
from app.agents.scenarios import DEMO_SCENARIOS
from app.agents.schemas import HitlDecisionRequest, RunInvestigationRequest
from app.ml.schemas import ClearingEventInput

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("clearguard.orchestrator.api")

ThreadIdParam = Annotated[str, Path(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,63}$")]


def _resolve_event(req: RunInvestigationRequest) -> ClearingEventInput:
    if req.event is not None:
        return req.event
    assert req.scenario_id is not None
    scenario = DEMO_SCENARIOS.get(req.scenario_id)
    if scenario is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown scenario_id",
        )
    return scenario.event


def create_orchestrator_app(
    *,
    orchestrator: ClearGuardOrchestrator | None = None,
    hitl_auth_token: str | None = None,
) -> FastAPI:
    """ASGI factory wiring Stage-1 ML, MCP Ledger Client, Hybrid RAG, & LangGraph HITL."""
    orch = orchestrator or ClearGuardOrchestrator.for_local_demo()
    configured_hitl_token = (
        hitl_auth_token if hitl_auth_token is not None else os.getenv("HITL_AUTH_TOKEN", "").strip()
    )

    def authorize_hitl(request: Request) -> str | None:
        """Enforce Bearer auth for HITL approvals whenever HITL_AUTH_TOKEN is configured."""
        if not configured_hitl_token:
            return None
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer token for HITL approval",
                headers={"WWW-Authenticate": "Bearer"},
            )
        provided = auth[7:].strip()
        if not hmac.compare_digest(provided, configured_hitl_token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient scope for HITL approval",
            )
        return "authenticated_compliance_officer"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "Starting ClearGuard AI Orchestrator (model=%s, mode=%s)",
            orch.model_version,
            orch.execution_mode,
        )
        yield
        logger.info("Shutting down ClearGuard AI Orchestrator")

    app = FastAPI(
        title="ClearGuard AI — Multi-Agent Clearing & Fraud Orchestrator",
        version="1.0.0",
        lifespan=lifespan,
    )

    raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    allowed_origins = [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled orchestrator error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "message": "An unexpected orchestrator error occurred.",
            },
        )

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "clearguard-orchestrator",
            "ml_model_version": orch.model_version,
            "execution_mode": orch.execution_mode,
            "active_cases": len(orch.list_cases()),
        }

    @app.get("/api/v1/scenarios")
    async def list_scenarios() -> dict[str, Any]:
        return {"scenarios": [s.model_dump(mode="json") for s in DEMO_SCENARIOS.values()]}

    @app.post("/api/v1/investigations/run")
    async def run_investigation(req: RunInvestigationRequest) -> dict[str, Any]:
        event = _resolve_event(req)
        try:
            return await asyncio.to_thread(orch.run_investigation, event, thread_id=req.thread_id)
        except DuplicateThreadError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.post("/api/v1/investigations/stream")
    async def stream_investigation(
        req: RunInvestigationRequest, request: Request
    ) -> StreamingResponse:
        event = _resolve_event(req)

        async def event_stream() -> AsyncGenerator[str, None]:
            try:
                events = await asyncio.to_thread(
                    lambda: list(orch.stream_investigation(event, thread_id=req.thread_id))
                )
                for event_name, payload in events:
                    if await request.is_disconnected():
                        break
                    yield f"event: {event_name}\ndata: {json.dumps(payload, default=str)}\n\n"
            except DuplicateThreadError:
                err_payload = {"error": "conflict", "message": "Thread ID already exists"}
                yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
            except Exception:
                err_payload = {
                    "error": "stream_error",
                    "message": "Investigation stream terminated unexpectedly",
                }
                yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/cases")
    async def list_cases() -> dict[str, Any]:
        cases = await asyncio.to_thread(orch.list_cases)
        return {"count": len(cases), "cases": cases}

    @app.get("/api/v1/cases/{thread_id}")
    async def get_case(thread_id: ThreadIdParam) -> dict[str, Any]:
        case = await asyncio.to_thread(orch.get_case, thread_id)
        if case is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Investigation case not found",
            )
        return case

    @app.post("/api/v1/cases/{thread_id}/hitl")
    async def resume_hitl(
        thread_id: ThreadIdParam,
        req: HitlDecisionRequest,
        principal: str | None = Depends(authorize_hitl),  # noqa: B008
    ) -> dict[str, Any]:
        effective_reviewer = principal or req.reviewer_id
        try:
            return await asyncio.to_thread(
                orch.resume_hitl,
                thread_id=thread_id,
                decision=req.decision,
                reviewer_id=effective_reviewer,
                notes=req.notes,
                override_verdict=req.override_verdict,
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Investigation case not found"
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    @app.get("/api/v1/telemetry/summary")
    async def telemetry_summary() -> dict[str, Any]:
        return await asyncio.to_thread(orch.telemetry_summary)

    return app


app = create_orchestrator_app()
