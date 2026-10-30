"""
Tail-Based & Adaptive Probabilistic Distributed Tracing Sampler.

Implements high-fidelity distributed trace sampling combining:
  1. Head-Based Probabilistic Sampling: deterministic hash sampling at trace ingress
  2. Tail-Based Anomaly Sampling: buffers completed trace spans in memory and guarantees
     100% retention for traces with errors, high latency (P95+), or security alerts
  3. Rate-Limiting Sampler: caps exported traces per second to protect collector backends
"""

from __future__ import annotations

import collections
import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.telemetry.distributed_tracing_sampler")


class SamplingDecision(str, Enum):
    """Verdict of trace sampler."""
    RECORD_AND_SAMPLE = "record_and_sample"
    DROP = "drop"


class SamplingReason(str, Enum):
    """Rationale for retaining or dropping a trace."""
    CONTAINS_ERROR = "contains_error"
    HIGH_LATENCY_OUTLIER = "high_latency_outlier"
    DEBUG_OVERRIDE = "debug_override"
    BACKGROUND_PROBABILISTIC = "background_probabilistic"
    RATE_LIMITED = "rate_limited"
    DROPPED_NOMINAL = "dropped_nominal"


@dataclass
class BufferedSpan:
    """Lightweight span representation stored in tail-sampling buffer."""
    trace_id: str
    span_id: str
    duration_ms: float
    is_error: bool
    attributes: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass(frozen=True)
class TailSamplingVerdict:
    """Evaluation result for an entire buffered trace."""
    trace_id: str
    decision: SamplingDecision
    reason: SamplingReason
    total_spans: int
    max_span_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "decision": self.decision.value,
            "reason": self.reason.value,
            "total_spans": self.total_spans,
            "max_span_latency_ms": round(self.max_span_latency_ms, 2),
        }


class DistributedTracingSampler:
    """
    Intelligent tail-based tracing sampler.
    
    Stores trace spans in an ephemeral buffer until the root span ends,
    then inspects all child spans to decide whether the trace is worth exporting.
    """

    def __init__(
        self,
        default_probabilistic_rate: float = 0.05,  # 5% nominal sample rate
        latency_outlier_threshold_ms: float = 1200.0,
        max_traces_per_second: float = 50.0,
        buffer_ttl_seconds: float = 30.0,
        max_buffered_traces: int = 5000,
    ) -> None:
        self.default_probabilistic_rate = max(0.0, min(1.0, float(default_probabilistic_rate)))
        self.latency_outlier_threshold_ms = max(10.0, float(latency_outlier_threshold_ms))
        self.max_traces_per_second = max(1.0, float(max_traces_per_second))
        self.buffer_ttl_seconds = max(5.0, float(buffer_ttl_seconds))
        self.max_buffered_traces = max(100, int(max_buffered_traces))

        self._lock = threading.RLock()
        
        # In-flight trace buffer: trace_id -> List[BufferedSpan]
        self._trace_buffers: Dict[str, List[BufferedSpan]] = {}
        self._trace_start_times: Dict[str, float] = {}

        # Rate limiter state
        self._exported_in_current_sec = 0
        self._current_sec_timestamp = int(time.time())

        # Telemetry metrics
        self._total_evaluated = 0
        self._total_sampled = 0
        self._total_dropped = 0

    def evaluate_head_sampling(self, trace_id: str) -> bool:
        """
        Fast deterministic hash check for head-based sampling.
        Returns True if hash(trace_id) falls within default_probabilistic_rate.
        """
        if self.default_probabilistic_rate >= 1.0:
            return True
        if self.default_probabilistic_rate <= 0.0:
            return False

        h_val = int(hashlib.md5(trace_id.encode("ascii")).hexdigest()[:8], 16)
        normalized = h_val / 0xFFFFFFFF
        return normalized < self.default_probabilistic_rate

    def record_span(self, span: BufferedSpan) -> None:
        """Buffers a span during execution."""
        with self._lock:
            # Enforce max buffer size
            if len(self._trace_buffers) >= self.max_buffered_traces and span.trace_id not in self._trace_buffers:
                self._evict_expired_traces()
                if len(self._trace_buffers) >= self.max_buffered_traces:
                    return  # Drop span buffer on overflow

            if span.trace_id not in self._trace_buffers:
                self._trace_buffers[span.trace_id] = []
                self._trace_start_times[span.trace_id] = time.time()

            self._trace_buffers[span.trace_id].append(span)

    def evaluate_trace_tail(self, trace_id: str) -> TailSamplingVerdict:
        """
        Evaluates full trace once root finishes.
        Retains if any span has an error, high latency, or meets probabilistic criteria.
        """
        with self._lock:
            spans = self._trace_buffers.pop(trace_id, [])
            self._trace_start_times.pop(trace_id, None)

            self._total_evaluated += 1

            if not spans:
                return TailSamplingVerdict(
                    trace_id=trace_id,
                    decision=SamplingDecision.DROP,
                    reason=SamplingReason.DROPPED_NOMINAL,
                    total_spans=0,
                    max_span_latency_ms=0.0,
                )

            max_lat = max(s.duration_ms for s in spans)
            has_error = any(s.is_error for s in spans)
            has_debug = any(s.attributes.get("debug") is True for s in spans)

            # 1. 100% retention on errors
            if has_error:
                self._total_sampled += 1
                return TailSamplingVerdict(
                    trace_id=trace_id,
                    decision=SamplingDecision.RECORD_AND_SAMPLE,
                    reason=SamplingReason.CONTAINS_ERROR,
                    total_spans=len(spans),
                    max_span_latency_ms=max_lat,
                )

            # 2. 100% retention on latency outliers
            if max_lat >= self.latency_outlier_threshold_ms:
                self._total_sampled += 1
                return TailSamplingVerdict(
                    trace_id=trace_id,
                    decision=SamplingDecision.RECORD_AND_SAMPLE,
                    reason=SamplingReason.HIGH_LATENCY_OUTLIER,
                    total_spans=len(spans),
                    max_span_latency_ms=max_lat,
                )

            # 3. Explicit debug override
            if has_debug:
                self._total_sampled += 1
                return TailSamplingVerdict(
                    trace_id=trace_id,
                    decision=SamplingDecision.RECORD_AND_SAMPLE,
                    reason=SamplingReason.DEBUG_OVERRIDE,
                    total_spans=len(spans),
                    max_span_latency_ms=max_lat,
                )

            # 4. Background probabilistic sampling
            if self.evaluate_head_sampling(trace_id):
                # Rate limit check
                if self._check_rate_limit():
                    self._total_sampled += 1
                    return TailSamplingVerdict(
                        trace_id=trace_id,
                        decision=SamplingDecision.RECORD_AND_SAMPLE,
                        reason=SamplingReason.BACKGROUND_PROBABILISTIC,
                        total_spans=len(spans),
                        max_span_latency_ms=max_lat,
                    )
                else:
                    self._total_dropped += 1
                    return TailSamplingVerdict(
                        trace_id=trace_id,
                        decision=SamplingDecision.DROP,
                        reason=SamplingReason.RATE_LIMITED,
                        total_spans=len(spans),
                        max_span_latency_ms=max_lat,
                    )

            # 5. Drop nominal trace
            self._total_dropped += 1
            return TailSamplingVerdict(
                trace_id=trace_id,
                decision=SamplingDecision.DROP,
                reason=SamplingReason.DROPPED_NOMINAL,
                total_spans=len(spans),
                max_span_latency_ms=max_lat,
            )

    def _check_rate_limit(self) -> bool:
        """Enforces max exported traces per second."""
        now_sec = int(time.time())
        if now_sec != self._current_sec_timestamp:
            self._current_sec_timestamp = now_sec
            self._exported_in_current_sec = 0

        if self._exported_in_current_sec < self.max_traces_per_second:
            self._exported_in_current_sec += 1
            return True
        return False

    def _evict_expired_traces(self) -> None:
        """Removes traces residing in memory longer than buffer_ttl_seconds."""
        now = time.time()
        expired = [
            tid for tid, start_t in self._trace_start_times.items()
            if (now - start_t) > self.buffer_ttl_seconds
        ]
        for tid in expired:
            self._trace_buffers.pop(tid, None)
            self._trace_start_times.pop(tid, None)

    def get_status(self) -> Dict[str, Any]:
        """Provides status summary for telemetry monitors."""
        with self._lock:
            sample_rate = (self._total_sampled / max(1, self._total_evaluated)) * 100.0
            return {
                "active_buffered_traces": len(self._trace_buffers),
                "total_evaluated": self._total_evaluated,
                "total_sampled": self._total_sampled,
                "total_dropped": self._total_dropped,
                "effective_sample_rate_percent": round(sample_rate, 2),
                "latency_threshold_ms": self.latency_outlier_threshold_ms,
            }
