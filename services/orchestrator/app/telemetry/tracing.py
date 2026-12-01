"""Thread-safe OpenTelemetry instrumentation & PII-scrubbed span capture for Arize Phoenix."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, ConfigDict, Field

_PII_REDACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("[REDACTED_PAN]", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("[REDACTED_EMAIL]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("[REDACTED_SECRET]", re.compile(r"sk-(?:proj-|svcacct-|ant-)?[A-Za-z0-9_-]{20,}")),
)


def _scrub_attr_value(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value
        for repl, pat in _PII_REDACT_PATTERNS:
            cleaned = pat.sub(repl, cleaned)
        return cleaned[:256]
    if isinstance(value, (int, float, bool)):
        return value
    return str(value)[:128]


class TraceSpan(BaseModel):
    """PII-safe structured span exposed via SSE/REST for the React Trace Inspector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    span_name: str
    node: str
    started_at_utc: str
    duration_ms: float
    status: str = "ok"
    attributes: dict[str, Any] = Field(default_factory=dict)


_PROVIDER_LOCK = threading.Lock()
_PROVIDER_INITIALIZED = False


def configure_telemetry(service_name: str = "clearguard-orchestrator") -> trace.Tracer:
    """Thread-safe idempotent OpenTelemetry TracerProvider setup."""
    global _PROVIDER_INITIALIZED
    with _PROVIDER_LOCK:
        if not _PROVIDER_INITIALIZED:
            resource = Resource.create({"service.name": service_name})
            provider = TracerProvider(resource=resource)
            trace.set_tracer_provider(provider)
            _PROVIDER_INITIALIZED = True
    return trace.get_tracer(service_name)


@contextmanager
def record_node_span(
    *,
    tracer: trace.Tracer,
    sink: list[dict[str, Any]],
    span_name: str,
    node: str,
    attributes: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Record an OpenTelemetry span (with ERROR status on failure) and PII-scrubbed UI span."""
    attrs: dict[str, Any] = dict(attributes or {})
    started = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    status_str = "ok"

    with tracer.start_as_current_span(span_name) as otel_span:
        try:
            yield attrs
        except Exception as exc:
            status_str = "error"
            otel_span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            safe_attrs = {str(k)[:64]: _scrub_attr_value(v) for k, v in attrs.items()}
            for k, v in safe_attrs.items():
                if isinstance(v, (str, int, float, bool)):
                    otel_span.set_attribute(k, v)
            otel_span.set_attribute("duration_ms", duration_ms)
            sink.append(
                TraceSpan(
                    span_name=span_name,
                    node=node,
                    started_at_utc=started,
                    duration_ms=duration_ms,
                    status=status_str,
                    attributes=safe_attrs,
                ).model_dump(mode="json")
            )
