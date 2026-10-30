"""
Dynamic Token Rate & Queue Backpressure Controller.

Provides adaptive flow control, token-bucket admission control, and queuing backpressure
for inference engine requests. Monitors compute saturation, VRAM memory pressure,
and queue latencies to dynamically shed load or throttle low-priority traffic,
preventing latency spikes and out-of-memory cascading failures.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.core.backpressure_controller")


class AdmissionVerdict(str, Enum):
    """Result of admission control evaluation."""
    ADMIT = "admit"
    THROTTLE = "throttle"
    REJECT_OVERLOADED = "reject_overloaded"


class RequestPriority(int, Enum):
    """Priority tiers for incoming token inference requests."""
    CRITICAL_INTERACTIVE = 0
    HIGH = 1
    NORMAL = 2
    BACKGROUND_BATCH = 3


@dataclass(frozen=True)
class AdmissionDecision:
    """Outcome and actionable guidance returned by the backpressure controller."""
    verdict: AdmissionVerdict
    retry_after_seconds: float = 0.0
    current_queue_depth: int = 0
    estimated_wait_seconds: float = 0.0
    reason: str = ""

    @property
    def is_admitted(self) -> bool:
        return self.verdict == AdmissionVerdict.ADMIT


@dataclass
class BackpressureMetrics:
    """Real-time operational statistics for load shedding and rate limiting."""
    total_admitted: int = 0
    total_throttled: int = 0
    total_rejected: int = 0
    current_tokens_per_sec: float = 0.0
    average_wait_time_ms: float = 0.0
    rejection_rate: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_admitted": self.total_admitted,
            "total_throttled": self.total_throttled,
            "total_rejected": self.total_rejected,
            "current_tokens_per_sec": round(self.current_tokens_per_sec, 2),
            "average_wait_time_ms": round(self.average_wait_time_ms, 2),
            "rejection_rate": round(self.rejection_rate, 4),
        }


class BackpressureController:
    """
    Adaptive admission controller and rate governor for high-throughput AI workloads.
    
    Combines a token-bucket algorithm with queue depth limits and load-shedding
    thresholds to maintain SLA bounds under burst traffic.
    """

    def __init__(
        self,
        target_tokens_per_second: float = 10_000.0,
        burst_token_capacity: float = 25_000.0,
        max_queue_depth: int = 500,
        max_p99_latency_target_sec: float = 2.0,
        memory_headroom_ratio: float = 0.15,
    ) -> None:
        self.target_tokens_per_second = max(100.0, float(target_tokens_per_second))
        self.burst_token_capacity = max(self.target_tokens_per_second, float(burst_token_capacity))
        self.max_queue_depth = max(10, int(max_queue_depth))
        self.max_p99_latency_target_sec = max(0.1, float(max_p99_latency_target_sec))
        self.memory_headroom_ratio = max(0.01, min(0.5, float(memory_headroom_ratio)))

        self._lock = threading.RLock()
        
        # Token bucket state
        self._available_tokens = self.burst_token_capacity
        self._last_refill_time = time.monotonic()
        
        # Queue latency tracker (rolling window of recent wait times in seconds)
        self._recent_latencies: Deque[float] = collections.deque(maxlen=200)
        
        # Operational counters
        self._active_in_flight_requests = 0
        self._queued_requests_count = 0
        self._total_admitted = 0
        self._total_throttled = 0
        self._total_rejected = 0

    def check_admission(
        self,
        estimated_token_cost: int,
        priority: RequestPriority = RequestPriority.NORMAL,
        current_memory_free_ratio: float = 0.50,
    ) -> AdmissionDecision:
        """
        Synchronous admission evaluation.
        Determines whether a request should proceed immediately, be throttled, or be dropped.
        """
        with self._lock:
            now = time.monotonic()
            self._refill_token_bucket(now)

            # 1. Hard check: Memory exhaustion protection
            if current_memory_free_ratio < self.memory_headroom_ratio:
                if priority != RequestPriority.CRITICAL_INTERACTIVE:
                    self._total_rejected += 1
                    return AdmissionDecision(
                        verdict=AdmissionVerdict.REJECT_OVERLOADED,
                        retry_after_seconds=1.5,
                        current_queue_depth=self._queued_requests_count,
                        reason=f"Memory headroom critical ({current_memory_free_ratio:.2%} < {self.memory_headroom_ratio:.2%})",
                    )

            # 2. Hard check: Max queue depth exceeded
            if self._queued_requests_count >= self.max_queue_depth:
                if priority > RequestPriority.HIGH:
                    self._total_rejected += 1
                    return AdmissionDecision(
                        verdict=AdmissionVerdict.REJECT_OVERLOADED,
                        retry_after_seconds=2.0,
                        current_queue_depth=self._queued_requests_count,
                        reason=f"Queue capacity saturated ({self._queued_requests_count} >= {self.max_queue_depth})",
                    )

            # 3. Latency check: If recent latency is exceeding SLA, throttle low-priority jobs
            avg_latency = self._compute_average_latency()
            if avg_latency > self.max_p99_latency_target_sec and priority >= RequestPriority.NORMAL:
                self._total_throttled += 1
                throttle_delay = min(5.0, avg_latency - self.max_p99_latency_target_sec + 0.2)
                return AdmissionDecision(
                    verdict=AdmissionVerdict.THROTTLE,
                    retry_after_seconds=throttle_delay,
                    current_queue_depth=self._queued_requests_count,
                    estimated_wait_seconds=avg_latency,
                    reason=f"Latency pressure: average wait {avg_latency:.2f}s exceeds SLA target {self.max_p99_latency_target_sec:.2f}s",
                )

            # 4. Token-bucket rate limit check
            needed = max(1, estimated_token_cost)
            if self._available_tokens < needed:
                # If insufficient tokens available
                missing = needed - self._available_tokens
                delay = missing / self.target_tokens_per_second

                if priority == RequestPriority.CRITICAL_INTERACTIVE:
                    # Allow burst overdraft for critical interactive tier
                    self._available_tokens -= needed
                    self._total_admitted += 1
                    return AdmissionDecision(
                        verdict=AdmissionVerdict.ADMIT,
                        current_queue_depth=self._queued_requests_count,
                        reason="Admitted with critical burst priority overdraft.",
                    )

                self._total_throttled += 1
                return AdmissionDecision(
                    verdict=AdmissionVerdict.THROTTLE,
                    retry_after_seconds=min(10.0, delay),
                    current_queue_depth=self._queued_requests_count,
                    reason=f"Rate limit bucket exhausted; needs {needed} tokens, {self._available_tokens:.1f} available.",
                )

            # 5. Admitted
            self._available_tokens -= needed
            self._total_admitted += 1
            return AdmissionDecision(
                verdict=AdmissionVerdict.ADMIT,
                current_queue_depth=self._queued_requests_count,
                estimated_wait_seconds=avg_latency,
                reason="Admitted within rate and queue limits.",
            )

    async def acquire_ticket_async(
        self,
        estimated_token_cost: int,
        priority: RequestPriority = RequestPriority.NORMAL,
        timeout_seconds: float = 10.0,
        current_memory_free_ratio: float = 0.50,
    ) -> bool:
        """
        Asynchronous flow control helper.
        Sleeps if throttled until admitted or until timeout expires.
        """
        start_time = time.monotonic()
        while (time.monotonic() - start_time) < timeout_seconds:
            decision = self.check_admission(
                estimated_token_cost=estimated_token_cost,
                priority=priority,
                current_memory_free_ratio=current_memory_free_ratio,
            )

            if decision.verdict == AdmissionVerdict.ADMIT:
                return True

            if decision.verdict == AdmissionVerdict.REJECT_OVERLOADED:
                return False

            # Throttle: sleep for recommended retry delay
            sleep_time = min(decision.retry_after_seconds, 0.5)
            await asyncio.sleep(sleep_time)

        return False

    def notify_request_started(self) -> None:
        """Invoked when an admitted request begins execution."""
        with self._lock:
            self._active_in_flight_requests += 1

    def notify_request_finished(self, wait_time_sec: float) -> None:
        """Invoked when a request finishes to record latency telemetry."""
        with self._lock:
            self._active_in_flight_requests = max(0, self._active_in_flight_requests - 1)
            self._recent_latencies.append(max(0.0, float(wait_time_sec)))

    def record_queue_depth(self, current_queued: int) -> None:
        """Updates known queue depth from the scheduler."""
        with self._lock:
            self._queued_requests_count = max(0, int(current_queued))

    def _refill_token_bucket(self, now: float) -> None:
        """Refills the token bucket proportional to elapsed wall-clock time."""
        elapsed = now - self._last_refill_time
        if elapsed > 0.0:
            refill = elapsed * self.target_tokens_per_second
            self._available_tokens = min(self.burst_token_capacity, self._available_tokens + refill)
            self._last_refill_time = now

    def _compute_average_latency(self) -> float:
        """Calculates rolling mean latency."""
        if not self._recent_latencies:
            return 0.0
        return sum(self._recent_latencies) / len(self._recent_latencies)

    def get_metrics(self) -> BackpressureMetrics:
        """Generates real-time health metrics."""
        with self._lock:
            total = self._total_admitted + self._total_throttled + self._total_rejected
            rejection_rate = (self._total_rejected / max(1, total))
            avg_wait = self._compute_average_latency() * 1000.0

            return BackpressureMetrics(
                total_admitted=self._total_admitted,
                total_throttled=self._total_throttled,
                total_rejected=self._total_rejected,
                current_tokens_per_sec=self.target_tokens_per_second,
                average_wait_time_ms=avg_wait,
                rejection_rate=rejection_rate,
            )

    def get_status(self) -> Dict[str, Any]:
        """Provides status map for monitoring probes and dashboards."""
        with self._lock:
            return {
                "available_tokens": round(self._available_tokens, 2),
                "burst_capacity": self.burst_token_capacity,
                "in_flight_requests": self._active_in_flight_requests,
                "queued_requests": self._queued_requests_count,
                "metrics": self.get_metrics().to_dict(),
            }
