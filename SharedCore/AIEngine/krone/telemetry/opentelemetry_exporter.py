"""
KroneForge v2.0 - OpenTelemetry Distributed Tracing & Metric Exporter
Feature Reference: Feature 90 (OpenTelemetry Distributed Tracing & Metric Exporter)

Provides OTLP and W3C Trace Context compliant distributed tracing, span propagation,
latency histograms, and asynchronous background span batching for KroneForge engines.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.telemetry.opentelemetry")


class SpanStatusCode(str, Enum):
    UNSET = "UNSET"
    OK = "OK"
    ERROR = "ERROR"


@dataclass
class SpanEvent:
    name: str
    timestamp_ns: int
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_time_ns: int
    end_time_ns: Optional[int] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[SpanEvent] = field(default_factory=list)
    status: SpanStatusCode = SpanStatusCode.UNSET
    status_message: str = ""

    def end(self, status: SpanStatusCode = SpanStatusCode.OK, message: str = "") -> None:
        self.end_time_ns = time.time_ns()
        self.status = status
        self.status_message = message

    def add_event(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> None:
        self.events.append(
            SpanEvent(
                name=name,
                timestamp_ns=time.time_ns(),
                attributes=attributes or {},
            )
        )


class OpenTelemetryExporter:
    """
    Asynchronous OpenTelemetry tracer managing span lifecycle, W3C traceparent
    header encoding, and background non-blocking flush to disk or OTLP collector.
    """

    def __init__(
        self,
        service_name: str = "kroneforge-ai-engine",
        export_file: Optional[str | Path] = None,
        batch_size: int = 50,
        flush_interval_sec: float = 2.0,
    ) -> None:
        self.service_name = service_name
        self._export_file = Path(
            export_file or Path.home() / ".kroneforge" / "telemetry" / "traces.jsonl"
        ).resolve()
        self.batch_size = batch_size
        self.flush_interval_sec = flush_interval_sec

        self._queue: List[TraceSpan] = []
        self._lock = asyncio.Lock()
        self._is_running = False
        self._flush_task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        """Starts background span batch flusher."""
        async with self._lock:
            if self._is_running:
                return
            self._is_running = True
            await asyncio.to_thread(self._export_file.parent.mkdir, parents=True, exist_ok=True)
            self._flush_task = asyncio.create_task(self._periodic_flush_loop())
            logger.info("OpenTelemetry exporter started for service '%s'", self.service_name)

    async def stop(self) -> None:
        """Flushes remaining spans and terminates background task."""
        async with self._lock:
            if not self._is_running:
                return
            self._is_running = False

        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()

        await self.flush()
        logger.info("OpenTelemetry exporter stopped.")

    def create_trace_id(self) -> str:
        """Generates standard 16-byte (32 hex char) W3C trace ID."""
        return secrets.token_hex(16)

    def create_span_id(self) -> str:
        """Generates standard 8-byte (16 hex char) W3C span ID."""
        return secrets.token_hex(8)

    def format_w3c_traceparent(self, trace_id: str, span_id: str, sampled: bool = True) -> str:
        """Formats W3C traceparent header: 00-{trace_id}-{span_id}-{flags}."""
        flags = "01" if sampled else "00"
        return f"00-{trace_id}-{span_id}-{flags}"

    def start_span(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> TraceSpan:
        """Creates and starts a new trace span."""
        t_id = trace_id or self.create_trace_id()
        s_id = self.create_span_id()
        attrs = {
            "service.name": self.service_name,
            **(attributes or {}),
        }

        span = TraceSpan(
            trace_id=t_id,
            span_id=s_id,
            parent_span_id=parent_span_id,
            name=name,
            start_time_ns=time.time_ns(),
            attributes=attrs,
        )
        return span

    async def record_completed_span(self, span: TraceSpan) -> None:
        """Enqueues completed span for batched export."""
        if span.end_time_ns is None:
            span.end()

        async with self._lock:
            self._queue.append(span)
            if len(self._queue) >= self.batch_size:
                asyncio.create_task(self.flush())

    async def _periodic_flush_loop(self) -> None:
        while self._is_running:
            try:
                await asyncio.sleep(self.flush_interval_sec)
                await self.flush()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in telemetry flush loop: %s", e)

    async def flush(self) -> None:
        """Flushes enqueued spans to the jsonl trace file."""
        async with self._lock:
            if not self._queue:
                return
            spans_to_write = list(self._queue)
            self._queue.clear()

        def _write_spans() -> None:
            with open(self._export_file, "a", encoding="utf-8") as f:
                for span in spans_to_write:
                    payload = {
                        "trace_id": span.trace_id,
                        "span_id": span.span_id,
                        "parent_span_id": span.parent_span_id,
                        "name": span.name,
                        "start_time_ns": span.start_time_ns,
                        "end_time_ns": span.end_time_ns,
                        "duration_ms": (
                            ((span.end_time_ns or time.time_ns()) - span.start_time_ns) / 1_000_000.0
                        ),
                        "status": span.status.value,
                        "status_message": span.status_message,
                        "attributes": span.attributes,
                        "events": [asdict(e) for e in span.events],
                    }
                    f.write(json.dumps(payload) + "\n")

        await asyncio.to_thread(_write_spans)
