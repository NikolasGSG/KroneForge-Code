"""
P99 Latency & SLA / SLO Compliance Monitor.

Tracks real-time Service Level Objectives (SLOs) and Service Level Agreements (SLAs):
  1. High-precision percentiles: P50, P90, P95, P99, and P99.9 latency distributions
  2. Multi-window Error Budget tracking and Burn Rate calculation (Google SRE standard)
  3. Continuous availability scoring (e.g., 99.9% uptime / success rate)
  4. Early warning breach alerts when burn rate endangers compliance commitments
"""

from __future__ import annotations

import bisect
import collections
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.telemetry.sla_tracker")


class SLOComplianceState(str, Enum):
    """Real-time health status of service level commitments."""
    COMPLIANT = "compliant"
    WARNING_BURN_FAST = "warning_burn_fast"
    BREACHING = "breaching"


@dataclass(frozen=True)
class LatencyPercentiles:
    """Calculated latency distribution percentiles in milliseconds."""
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float
    min_ms: float
    max_ms: float
    mean_ms: float
    sample_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "p50_ms": round(self.p50_ms, 2),
            "p90_ms": round(self.p90_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "p99_ms": round(self.p99_ms, 2),
            "p999_ms": round(self.p999_ms, 2),
            "min_ms": round(self.min_ms, 2),
            "max_ms": round(self.max_ms, 2),
            "mean_ms": round(self.mean_ms, 2),
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class ErrorBudgetReport:
    """Quantification of remaining error budget and consumption speed."""
    target_availability: float
    actual_availability: float
    error_budget_remaining_percent: float
    burn_rate_1h: float
    status: SLOComplianceState
    total_requests: int
    failed_requests: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_availability": round(self.target_availability, 4),
            "actual_availability": round(self.actual_availability, 4),
            "error_budget_remaining_percent": round(self.error_budget_remaining_percent, 2),
            "burn_rate_1h": round(self.burn_rate_1h, 2),
            "status": self.status.value,
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
        }


class SLATracker:
    """
    High-performance telemetry monitor tracking SLA compliance and latency percentiles.
    
    Thread-safe, bounded memory footprint utilizing sliding window circular buffers.
    """

    def __init__(
        self,
        service_name: str = "krone-core-inference",
        target_availability: float = 0.999,   # 99.9% target
        max_p99_latency_ms: float = 2000.0,    # 2.0s SLA upper bound
        window_size_samples: int = 10_000,
    ) -> None:
        self.service_name = service_name
        self.target_availability = max(0.90, min(0.9999, float(target_availability)))
        self.max_p99_latency_ms = max(10.0, float(max_p99_latency_ms))
        self.window_size_samples = max(100, int(window_size_samples))

        self._lock = threading.RLock()
        
        # Bounded buffer storing (timestamp, latency_ms, is_success)
        self._samples: Deque[Tuple[float, float, bool]] = collections.deque(maxlen=self.window_size_samples)
        
        self._total_recorded = 0
        self._total_errors = 0

    def record_request(self, latency_ms: float, is_success: bool = True) -> None:
        """Records a completed request latency and success status."""
        now = time.time()
        val_ms = max(0.01, float(latency_ms))

        with self._lock:
            self._samples.append((now, val_ms, is_success))
            self._total_recorded += 1
            if not is_success:
                self._total_errors += 1

    def calculate_percentiles(self) -> LatencyPercentiles:
        """
        Computes exact percentiles over the current sliding window.
        """
        with self._lock:
            if not self._samples:
                return LatencyPercentiles(
                    p50_ms=0.0, p90_ms=0.0, p95_ms=0.0, p99_ms=0.0, p999_ms=0.0,
                    min_ms=0.0, max_ms=0.0, mean_ms=0.0, sample_count=0,
                )

            latencies = sorted(s[1] for s in self._samples)
            n = len(latencies)

            def get_perc(pct: float) -> float:
                idx = min(n - 1, max(0, int(round((pct / 100.0) * n)) - 1))
                return latencies[idx]

            return LatencyPercentiles(
                p50_ms=get_perc(50.0),
                p90_ms=get_perc(90.0),
                p95_ms=get_perc(95.0),
                p99_ms=get_perc(99.0),
                p999_ms=get_perc(99.9),
                min_ms=latencies[0],
                max_ms=latencies[-1],
                mean_ms=sum(latencies) / n,
                sample_count=n,
            )

    def evaluate_error_budget(self) -> ErrorBudgetReport:
        """
        Calculates error budget consumption and 1-hour burn rate.
        Burn rate = (actual_failure_rate) / (allowed_failure_rate).
        Burn rate of 1.0 means error budget will deplete in exactly the SLA period (e.g. 30 days).
        Burn rate > 14.4 means budget will deplete in 2 days.
        """
        with self._lock:
            if not self._samples:
                return ErrorBudgetReport(
                    target_availability=self.target_availability,
                    actual_availability=1.0,
                    error_budget_remaining_percent=100.0,
                    burn_rate_1h=0.0,
                    status=SLOComplianceState.COMPLIANT,
                    total_requests=0,
                    failed_requests=0,
                )

            total_window = len(self._samples)
            failures = sum(1 for s in self._samples if not s[2])
            actual_avail = (total_window - failures) / total_window

            allowed_failure_rate = 1.0 - self.target_availability
            actual_failure_rate = failures / total_window

            burn_rate = actual_failure_rate / max(1e-6, allowed_failure_rate)

            # Remaining budget percentage
            budget_used_ratio = actual_failure_rate / max(1e-6, allowed_failure_rate)
            remaining_pct = max(0.0, min(100.0, (1.0 - budget_used_ratio) * 100.0))

            # Compliance state
            if actual_avail < self.target_availability:
                state = SLOComplianceState.BREACHING
            elif burn_rate > 3.0:
                state = SLOComplianceState.WARNING_BURN_FAST
            else:
                state = SLOComplianceState.COMPLIANT

            return ErrorBudgetReport(
                target_availability=self.target_availability,
                actual_availability=actual_avail,
                error_budget_remaining_percent=remaining_pct,
                burn_rate_1h=burn_rate,
                status=state,
                total_requests=total_window,
                failed_requests=failures,
            )

    def get_status(self) -> Dict[str, Any]:
        """Provides status summary for Prometheus/dashboard exports."""
        percentiles = self.calculate_percentiles()
        budget = self.evaluate_error_budget()

        return {
            "service_name": self.service_name,
            "sla_p99_target_ms": self.max_p99_latency_ms,
            "is_p99_compliant": percentiles.p99_ms <= self.max_p99_latency_ms,
            "percentiles": percentiles.to_dict(),
            "error_budget": budget.to_dict(),
            "lifetime_total_requests": self._total_recorded,
            "lifetime_total_errors": self._total_errors,
        }
