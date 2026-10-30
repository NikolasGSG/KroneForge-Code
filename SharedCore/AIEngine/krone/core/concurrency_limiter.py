"""
Adaptive AIMD Concurrency Limiter & Congestion Control Engine.

Dynamically sizes in-flight execution limits using TCP Vegas-inspired and
Additive Increase / Multiplicative Decrease (AIMD) feedback loops.
Adjusts active concurrency based on measured round-trip latency vs baseline no-load RTT,
preventing pipeline queuing collapses and GPU compute saturation.
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.core.concurrency_limiter")


class LimiterAlgorithm(str, Enum):
    """Congestion control algorithms for in-flight concurrency."""
    AIMD = "aimd"
    VEGAS = "vegas"
    GRADIENT = "gradient"


@dataclass(frozen=True)
class LimiterMetrics:
    """Operational telemetry and limit state."""
    current_limit: float
    in_flight_count: int
    queue_waiters_count: int
    min_rtt_ms: float
    sample_rtt_ms: float
    total_acquired: int
    total_rejected: int
    total_timeouts: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_limit": round(self.current_limit, 2),
            "in_flight_count": self.in_flight_count,
            "queue_waiters_count": self.queue_waiters_count,
            "min_rtt_ms": round(self.min_rtt_ms, 2),
            "sample_rtt_ms": round(self.sample_rtt_ms, 2),
            "total_acquired": self.total_acquired,
            "total_rejected": self.total_rejected,
            "total_timeouts": self.total_timeouts,
        }


class AdaptiveConcurrencyLimiter:
    """
    Adaptive in-flight concurrency governor.
    
    Acts as an intelligent dynamic semaphore that expands or contracts
    admissible concurrency in response to service latency changes.
    """

    def __init__(
        self,
        initial_limit: float = 16.0,
        min_limit: float = 2.0,
        max_limit: float = 128.0,
        algorithm: LimiterAlgorithm = LimiterAlgorithm.VEGAS,
        additive_step: float = 1.0,
        backoff_multiplier: float = 0.70,
        smoothing_factor: float = 0.20,
    ) -> None:
        self.initial_limit = max(min_limit, float(initial_limit))
        self.min_limit = max(1.0, float(min_limit))
        self.max_limit = max(min_limit, float(max_limit))
        self.algorithm = algorithm
        self.additive_step = max(0.1, float(additive_step))
        self.backoff_multiplier = min(0.95, max(0.2, float(backoff_multiplier)))
        self.smoothing_factor = min(1.0, max(0.01, float(smoothing_factor)))

        self._lock = threading.RLock()
        self._current_limit = self.initial_limit
        self._in_flight = 0
        self._waiters = 0

        # RTT Tracking in seconds
        self._min_rtt = float("inf")
        self._smoothed_rtt = 0.0

        # Async coordination primitives
        self._async_condition: Optional[asyncio.Condition] = None

        # Telemetry counters
        self._total_acquired = 0
        self._total_rejected = 0
        self._total_timeouts = 0

    @property
    def current_limit(self) -> int:
        with self._lock:
            return int(self._current_limit)

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def acquire_sync(self, timeout_sec: float = 5.0) -> bool:
        """Synchronously attempts to acquire a concurrency execution ticket."""
        deadline = time.monotonic() + timeout_sec
        with self._lock:
            while self._in_flight >= int(self._current_limit):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._total_timeouts += 1
                    return False
                # Brief sleep backoff
                time.sleep(min(0.02, remaining))

            self._in_flight += 1
            self._total_acquired += 1
            return True

    def release_sync(self, rtt_seconds: float, is_success: bool = True) -> None:
        """Releases ticket and updates congestion control state based on observed latency."""
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            self._update_congestion_window(rtt_seconds, is_success)

    async def acquire(self, timeout_seconds: float = 10.0) -> _ConcurrencyContextManager:
        """
        Asynchronous context manager entry:
        async with limiter.acquire():
            await execute_llm_inference()
        """
        deadline = time.monotonic() + timeout_seconds

        while True:
            with self._lock:
                if self._in_flight < int(self._current_limit):
                    self._in_flight += 1
                    self._total_acquired += 1
                    return _ConcurrencyContextManager(self, time.monotonic())

            if time.monotonic() >= deadline:
                with self._lock:
                    self._total_timeouts += 1
                raise asyncio.TimeoutError("Concurrency limiter admission timeout exceeded.")

            await asyncio.sleep(0.01)

    def _update_congestion_window(self, rtt_sec: float, is_success: bool) -> None:
        """Core congestion feedback calculation."""
        if rtt_sec <= 0.0:
            return

        # Handle explicit request failures or timeouts
        if not is_success:
            # Multiplicative decrease
            self._current_limit = max(self.min_limit, self._current_limit * self.backoff_multiplier)
            logger.debug(f"Request error: limit decreased to {self._current_limit:.2f}")
            return

        # Update baseline minimum RTT (no-load baseline)
        if rtt_sec < self._min_rtt:
            self._min_rtt = rtt_sec

        # Smooth current RTT via EWMA
        if self._smoothed_rtt == 0.0:
            self._smoothed_rtt = rtt_sec
        else:
            self._smoothed_rtt = (
                self.smoothing_factor * rtt_sec + (1.0 - self.smoothing_factor) * self._smoothed_rtt
            )

        if self.algorithm == LimiterAlgorithm.AIMD:
            # If latency within 1.5x of minimum baseline, increment limit
            if self._smoothed_rtt <= self._min_rtt * 1.3:
                self._current_limit = min(self.max_limit, self._current_limit + self.additive_step)
            else:
                self._current_limit = max(self.min_limit, self._current_limit * self.backoff_multiplier)

        elif self.algorithm == LimiterAlgorithm.VEGAS:
            # TCP Vegas gradient: alpha and beta queue thresholds
            # queue_size = limit * (1 - min_rtt / smoothed_rtt)
            ratio = self._min_rtt / max(1e-6, self._smoothed_rtt)
            queue_estimate = self._current_limit * (1.0 - ratio)

            alpha = 2.0  # Lower queue threshold
            beta = 5.0   # Upper queue threshold

            if queue_estimate < alpha:
                self._current_limit = min(self.max_limit, self._current_limit + self.additive_step)
            elif queue_estimate > beta:
                self._current_limit = max(self.min_limit, self._current_limit - self.additive_step)

        elif self.algorithm == LimiterAlgorithm.GRADIENT:
            # Gradient algorithm: limit = limit * (min_rtt / rtt) + additive
            gradient = self._min_rtt / max(1e-6, self._smoothed_rtt)
            # Clamped gradient between 0.5 and 1.1
            clamped_grad = max(0.5, min(1.1, gradient))
            new_limit = self._current_limit * clamped_grad + self.additive_step
            self._current_limit = max(self.min_limit, min(self.max_limit, new_limit))

    def get_metrics(self) -> LimiterMetrics:
        """Returns instantaneous snapshot of concurrency metrics."""
        with self._lock:
            return LimiterMetrics(
                current_limit=self._current_limit,
                in_flight_count=self._in_flight,
                queue_waiters_count=self._waiters,
                min_rtt_ms=0.0 if math.isinf(self._min_rtt) else self._min_rtt * 1000.0,
                sample_rtt_ms=self._smoothed_rtt * 1000.0,
                total_acquired=self._total_acquired,
                total_rejected=self._total_rejected,
                total_timeouts=self._total_timeouts,
            )

    def get_status(self) -> Dict[str, Any]:
        """Provides status map for health checks."""
        return self.get_metrics().to_dict()


class _ConcurrencyContextManager:
    """Async context manager handling release on scope exit."""

    def __init__(self, limiter: AdaptiveConcurrencyLimiter, start_time: float) -> None:
        self.limiter = limiter
        self.start_time = start_time
        self._released = False

    async def __aenter__(self) -> _ConcurrencyContextManager:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if not self._released:
            elapsed = time.monotonic() - self.start_time
            is_success = exc_type is None
            self.limiter.release_sync(elapsed, is_success=is_success)
            self._released = True
