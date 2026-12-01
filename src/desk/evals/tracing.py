"""OpenTelemetry GenAI semantic-convention span tracing (Challenge 13)."""

from __future__ import annotations

import datetime as dt
import json
import os
import time
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

DEFAULT_TRACES_DIR = Path.cwd() / ".desk" / "traces"


@dataclass
class GenAISpan:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_time_utc: str
    end_time_utc: str
    latency_ms: float
    status: str  # "OK" | "ERROR"
    attributes: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None

    def to_otlp_span(self) -> dict[str, Any]:
        return {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id or "",
            "name": self.name,
            "attributes": [{"key": k, "value": {"stringValue": str(v)}} for k, v in self.attributes.items()],
            "status": {"code": 1 if self.status == "OK" else 2, "message": self.error_message or ""},
        }


class OTelGenAITracer:
    """Collects OpenTelemetry GenAI semantic-convention spans and writes trace JSONL."""

    def __init__(self, traces_dir: Path = DEFAULT_TRACES_DIR, service_name: str = "meridian-desk") -> None:
        self.traces_dir = traces_dir
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.service_name = service_name
        self.spans: list[GenAISpan] = []

    def new_trace_id(self) -> str:
        return uuid.uuid4().hex

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        trace_id: str,
        parent_span_id: str | None = None,
        operation: str = "chat",
        model: str = "mock-desk-v1",
        system: str = "meridian.desk",
        extra_attrs: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        span_id = uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        start_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        attrs: dict[str, Any] = {
            "service.name": self.service_name,
            "gen_ai.system": system,
            "gen_ai.operation.name": operation,
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": 0,
            "gen_ai.usage.output_tokens": 0,
            "desk.cost_usd": 0.0,
        }
        if extra_attrs:
            attrs.update(extra_attrs)

        status = "OK"
        err_msg: str | None = None
        try:
            yield attrs
        except Exception as exc:
            status = "ERROR"
            err_msg = str(exc)
            raise
        finally:
            if attrs.get("desk.error"):
                status = "ERROR"
                err_msg = str(attrs["desk.error"])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            end_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            from desk.security.guardrails import redact_pii, redact_structure

            self.spans.append(
                GenAISpan(
                    trace_id=trace_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    name=name,
                    start_time_utc=start_utc,
                    end_time_utc=end_utc,
                    latency_ms=latency_ms,
                    status=status,
                    attributes=redact_structure(attrs),
                    error_message=redact_pii(err_msg) if err_msg else None,
                )
            )

    def flush(self, filename: str = "eval_traces.jsonl") -> Path:
        out = self.traces_dir / filename
        with out.open("w", encoding="utf-8") as f:
            for sp in self.spans:
                f.write(json.dumps(asdict(sp)) + "\n")

        otlp_url = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if otlp_url:
            try:
                payload = {
                    "resourceSpans": [
                        {
                            "scopeSpans": [
                                {"spans": [sp.to_otlp_span() for sp in self.spans]}
                            ]
                        }
                    ]
                }
                req = urllib.request.Request(
                    otlp_url.rstrip("/") + "/v1/traces",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(req, timeout=2)
            except Exception:
                pass
        return out

    def get_trace(self, trace_id: str) -> list[dict[str, Any]]:
        return [asdict(sp) for sp in self.spans if sp.trace_id == trace_id]
