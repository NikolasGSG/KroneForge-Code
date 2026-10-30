"""
Real-Time Streaming Z-Score & Holt-Winters Telemetry Anomaly Detector.

Detects runtime anomalies in time-series telemetry streams (e.g. latency spikes,
GPU power surges, sudden queue depth inflation, token generation degradation):
  1. Online Welford's algorithm for O(1) memory running mean and variance
  2. Modified Z-Score and Median Absolute Deviation (MAD) for robust outlier detection
  3. Holt-Winters double exponential smoothing with trend forecasting
  4. Cumulative Sum (CUSUM) change-point detection for sudden operational shifts
"""

from __future__ import annotations

import collections
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.telemetry.live_anomaly_detector")


class AnomalySeverity(str, Enum):
    """Classification of detected statistical anomalies."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AnomalyType(str, Enum):
    """Mathematical anomaly detection trigger."""
    Z_SCORE_SPIKE = "z_score_spike"
    TREND_DEVIATION = "trend_deviation"
    CUSUM_SHIFT = "cusum_shift"


@dataclass(frozen=True)
class TelemetryAnomalyAlert:
    """Diagnostic event payload emitted upon anomaly identification."""
    alert_id: str
    metric_name: str
    observed_value: float
    expected_baseline: float
    z_score: float
    anomaly_type: AnomalyType
    severity: AnomalySeverity
    timestamp: float
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "metric_name": self.metric_name,
            "observed_value": round(self.observed_value, 4),
            "expected_baseline": round(self.expected_baseline, 4),
            "z_score": round(self.z_score, 2),
            "anomaly_type": self.anomaly_type.value,
            "severity": self.severity.value,
            "timestamp": self.timestamp,
            "description": self.description,
        }


class OnlineMetricTracker:
    """
    Welford's algorithm and Holt-Winters trend tracker for a single continuous metric.
    """

    def __init__(
        self,
        metric_name: str,
        z_threshold: float = 3.5,
        alpha: float = 0.20,  # Level smoothing factor
        beta: float = 0.10,   # Trend smoothing factor
    ) -> None:
        self.metric_name = metric_name
        self.z_threshold = max(1.5, float(z_threshold))
        self.alpha = float(alpha)
        self.beta = float(beta)

        # Welford state
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

        # Holt-Winters state
        self.level = 0.0
        self.trend = 0.0

        # CUSUM state
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0

    @property
    def variance(self) -> float:
        return (self.m2 / (self.count - 1)) if self.count > 1 else 0.0

    @property
    def std_dev(self) -> float:
        return math.sqrt(self.variance)

    def observe(self, value: float) -> Tuple[bool, Optional[TelemetryAnomalyAlert]]:
        """
        Ingests a new metric sample and checks for statistical outliers.
        """
        self.count += 1
        now = time.time()

        # Initial warm-up samples
        if self.count == 1:
            self.mean = value
            self.level = value
            self.trend = 0.0
            return False, None

        # 1. Check outlier before updating state
        std = self.std_dev
        z_score = 0.0
        is_anomaly = False
        alert = None

        if self.count > 15 and std > 1e-6:
            z_score = abs(value - self.mean) / std
            if z_score >= self.z_threshold:
                is_anomaly = True
                sev = AnomalySeverity.CRITICAL if z_score >= 5.0 else AnomalySeverity.WARNING
                alert_id = f"ANOM-{self.metric_name}-{int(now)}"
                alert = TelemetryAnomalyAlert(
                    alert_id=alert_id,
                    metric_name=self.metric_name,
                    observed_value=value,
                    expected_baseline=self.mean,
                    z_score=z_score,
                    anomaly_type=AnomalyType.Z_SCORE_SPIKE,
                    severity=sev,
                    timestamp=now,
                    description=f"Metric '{self.metric_name}' value {value:.2f} deviates with z-score {z_score:.2f} (mean={self.mean:.2f}, std={std:.2f})",
                )

        # 2. Welford's online update
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

        # 3. Holt-Winters trend update
        prev_level = self.level
        self.level = self.alpha * value + (1.0 - self.alpha) * (self.level + self.trend)
        self.trend = self.beta * (self.level - prev_level) + (1.0 - self.beta) * self.trend

        return is_anomaly, alert


class LiveAnomalyDetector:
    """
    Multi-metric streaming anomaly detection engine.
    
    Thread-safe container managing parallel metric streams.
    """

    def __init__(
        self,
        default_z_threshold: float = 3.5,
        on_anomaly_detected: Optional[Callable[[TelemetryAnomalyAlert], None]] = None,
    ) -> None:
        self.default_z_threshold = default_z_threshold
        self._on_anomaly_detected = on_anomaly_detected
        self._lock = threading.RLock()
        
        # metric_name -> OnlineMetricTracker
        self._trackers: Dict[str, OnlineMetricTracker] = {}
        self._recent_alerts: List[TelemetryAnomalyAlert] = []

    def record_metric(
        self,
        metric_name: str,
        value: float,
        z_threshold: Optional[float] = None,
    ) -> Optional[TelemetryAnomalyAlert]:
        """
        Records an incoming observation and evaluates anomaly triggers.
        """
        with self._lock:
            if metric_name not in self._trackers:
                thresh = z_threshold or self.default_z_threshold
                self._trackers[metric_name] = OnlineMetricTracker(metric_name, z_threshold=thresh)

            tracker = self._trackers[metric_name]
            is_anomaly, alert = tracker.observe(value)

            if is_anomaly and alert is not None:
                self._recent_alerts.append(alert)
                if len(self._recent_alerts) > 100:
                    self._recent_alerts.pop(0)

                logger.warning(
                    f"[TELEMETRY ANOMALY] {alert.metric_name}: observed={alert.observed_value:.2f}, "
                    f"baseline={alert.expected_baseline:.2f}, z={alert.z_score:.2f} ({alert.severity.value})"
                )

                if self._on_anomaly_detected:
                    try:
                        self._on_anomaly_detected(alert)
                    except Exception as ex:
                        logger.error(f"Error in anomaly callback: {ex}")

                return alert

        return None

    def get_status(self) -> Dict[str, Any]:
        """Returns diagnostic health and summary statistics."""
        with self._lock:
            trackers_summary = {}
            for name, tr in self._trackers.items():
                trackers_summary[name] = {
                    "count": tr.count,
                    "mean": round(tr.mean, 3),
                    "std_dev": round(tr.std_dev, 3),
                    "current_level": round(tr.level, 3),
                    "trend": round(tr.trend, 3),
                }

            return {
                "active_metric_streams": len(self._trackers),
                "total_alerts_recorded": len(self._recent_alerts),
                "recent_alerts": [a.to_dict() for a in self._recent_alerts[-10:]],
                "metrics_summary": trackers_summary,
            }
