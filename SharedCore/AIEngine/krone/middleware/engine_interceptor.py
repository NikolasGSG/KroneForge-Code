"""
Local Request Interceptor and Circuit Breaker Middleware.
Feature 48: Intercepts inbound AI inference calls, enforcing concurrency quotas,
token-bucket rate limiting, circuit breaking, and automatic local offline fallbacks.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Optional, TypeVar

logger = logging.getLogger("krone.middleware.engine_interceptor")

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "CLOSED"        # Normal execution
    OPEN = "OPEN"            # Tripped; requests immediately fall back
    HALF_OPEN = "HALF_OPEN"  # Testing recovery with trial requests


@dataclass
class CircuitBreakerStats:
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: float = 0.0
    last_state_change: float = field(default_factory=time.time)


@dataclass
class InterceptorMetrics:
    total_requests: int
    successful_requests: int
    failed_requests: int
    circuit_trips: int
    fallbacks_invoked: int
    avg_latency_ms: float
    current_concurrency: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "circuit_trips": self.circuit_trips,
            "fallbacks_invoked": self.fallbacks_invoked,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "current_concurrency": self.current_concurrency,
        }


class EngineRequestInterceptor:
    """
    Protects local hardware and inference pools from cascading failures,
    concurrency exhaustion, and unhandled remote timeouts.
    """

    def __init__(
        self,
        failure_threshold: int = 4,
        recovery_timeout: float = 25.0,
        max_concurrent_inferences: int = 6,
        rate_limit_per_minute: int = 180,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout

        self._semaphore = asyncio.Semaphore(max_concurrent_inferences)
        self._max_concurrency = max_concurrent_inferences
        self._rate_limit = rate_limit_per_minute
        self._request_timestamps: list[float] = []

        self._circuits: Dict[str, CircuitBreakerStats] = {}
        self._lock = asyncio.Lock()

        # Telemetry counters
        self._total_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._circuit_trips = 0
        self._fallbacks_invoked = 0
        self._total_latency_ms = 0.0

    def _get_circuit(self, key: str) -> CircuitBreakerStats:
        if key not in self._circuits:
            self._circuits[key] = CircuitBreakerStats()
        return self._circuits[key]

    async def _check_rate_limit(self) -> bool:
        """Enforces sliding-window rate limit."""
        now = time.time()
        one_min_ago = now - 60.0
        self._request_timestamps = [ts for ts in self._request_timestamps if ts > one_min_ago]

        if len(self._request_timestamps) >= self._rate_limit:
            return False

        self._request_timestamps.append(now)
        return True

    async def execute(
        self,
        endpoint_key: str,
        operation: Callable[[], Awaitable[T]],
        fallback: Optional[Callable[[], Awaitable[T]]] = None,
        timeout_seconds: float = 45.0,
    ) -> T:
        """
        Executes an inference operation protected by concurrency semaphore,
        circuit breaker state machine, and automatic fallback handler.
        """
        async with self._lock:
            self._total_requests += 1

            # Check rate limiting
            if not await self._check_rate_limit():
                logger.warning("Rate limit exceeded for endpoint `%s`", endpoint_key)
                if fallback:
                    self._fallbacks_invoked += 1
                    return await fallback()
                raise RuntimeError(f"Rate limit exceeded for endpoint `{endpoint_key}`")

            circuit = self._get_circuit(endpoint_key)
            now = time.time()

            # State transition: OPEN -> HALF_OPEN after recovery timeout
            if circuit.state == CircuitState.OPEN:
                if now - circuit.last_failure_time > self.recovery_timeout:
                    circuit.state = CircuitState.HALF_OPEN
                    circuit.last_state_change = now
                    logger.info("Circuit `%s` entering HALF_OPEN trial state", endpoint_key)
                else:
                    logger.warning("Circuit `%s` is OPEN; redirecting to fallback", endpoint_key)
                    if fallback:
                        self._fallbacks_invoked += 1
                        return await fallback()
                    raise RuntimeError(f"Circuit breaker for `{endpoint_key}` is OPEN.")

        start_time = time.perf_counter()

        # Acquire concurrency slot
        async with self._semaphore:
            try:
                res = await asyncio.wait_for(operation(), timeout=timeout_seconds)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0

                async with self._lock:
                    self._successful_requests += 1
                    self._total_latency_ms += elapsed_ms

                    circuit = self._get_circuit(endpoint_key)
                    if circuit.state == CircuitState.HALF_OPEN:
                        circuit.state = CircuitState.CLOSED
                        circuit.failure_count = 0
                        circuit.last_state_change = time.time()
                        logger.info("Circuit `%s` successfully recovered to CLOSED", endpoint_key)
                    else:
                        circuit.failure_count = 0

                return res

            except Exception as exc:
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                logger.error("Inference call to `%s` failed (%s): %s", endpoint_key, type(exc).__name__, exc)

                async with self._lock:
                    self._failed_requests += 1
                    self._total_latency_ms += elapsed_ms

                    circuit = self._get_circuit(endpoint_key)
                    circuit.failure_count += 1
                    circuit.last_failure_time = time.time()

                    if circuit.state != CircuitState.OPEN and circuit.failure_count >= self.failure_threshold:
                        circuit.state = CircuitState.OPEN
                        circuit.last_state_change = time.time()
                        self._circuit_trips += 1
                        logger.error("Circuit `%s` TRIPPED to OPEN after %d consecutive failures",
                                     endpoint_key, circuit.failure_count)

                # Attempt graceful fallback
                if fallback is not None:
                    async with self._lock:
                        self._fallbacks_invoked += 1
                    logger.info("Executing offline/local fallback for `%s`", endpoint_key)
                    return await fallback()

                raise

    async def get_metrics(self) -> InterceptorMetrics:
        """Retrieves aggregated interceptor health and latency metrics."""
        async with self._lock:
            avg_lat = (self._total_latency_ms / self._total_requests) if self._total_requests > 0 else 0.0
            current_active = self._max_concurrency - self._semaphore._value

            return InterceptorMetrics(
                total_requests=self._total_requests,
                successful_requests=self._successful_requests,
                failed_requests=self._failed_requests,
                circuit_trips=self._circuit_trips,
                fallbacks_invoked=self._fallbacks_invoked,
                avg_latency_ms=avg_lat,
                current_concurrency=max(0, current_active),
            )

    async def reset_circuit(self, endpoint_key: str) -> None:
        """Manually resets a circuit breaker to CLOSED state."""
        async with self._lock:
            if endpoint_key in self._circuits:
                self._circuits[endpoint_key] = CircuitBreakerStats()
                logger.info("Circuit `%s` manually reset to CLOSED", endpoint_key)
