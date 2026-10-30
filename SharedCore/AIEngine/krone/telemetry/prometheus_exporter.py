"""
KroneForge v2.0 - Prometheus Metric Scrape Endpoint & Latency Collector
Feature Reference: Feature 120 (Prometheus Metric Scrape Endpoint & Latency Collector)

Collects runtime telemetry (token counts, TTFT, P95 inference latency, VRAM allocation)
and renders metrics in standard Prometheus text exposition format for Prometheus and Grafana.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("krone.telemetry.prometheus")


class MetricType(str, Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


@dataclass
class MetricDefinition:
    name: str
    metric_type: MetricType
    help_text: str


DEFAULT_HISTOGRAM_BUCKETS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]


class PrometheusMetricsRegistry:
    """
    In-memory Prometheus metric collector rendering metrics in the standard
    exposition format for Prometheus scrapers and monitoring agents.
    """

    def __init__(self) -> None:
        self._definitions: Dict[str, MetricDefinition] = {}
        self._counters: Dict[str, Dict[Tuple[Tuple[str, str], ...], float]] = {}
        self._gauges: Dict[str, Dict[Tuple[Tuple[str, str], ...], float]] = {}
        self._histograms: Dict[str, Dict[Tuple[Tuple[str, str], ...], Dict[str, float]]] = {}
        self._lock = asyncio.Lock()
        self._register_default_metrics()

    def _register_default_metrics(self) -> None:
        """Registers default KroneForge system metrics."""
        self.register_metric("krone_tokens_generated_total", MetricType.COUNTER, "Total inference tokens generated")
        self.register_metric("krone_inference_requests_total", MetricType.COUNTER, "Total inference requests dispatched")
        self.register_metric("krone_cache_hits_total", MetricType.COUNTER, "Context and reranker cache hit count")
        self.register_metric("krone_active_sessions", MetricType.GAUGE, "Number of concurrent active user/agent sessions")
        self.register_metric("krone_vram_allocated_bytes", MetricType.GAUGE, "Current GPU VRAM allocated in bytes")
        self.register_metric("krone_memory_fragmentation_ratio", MetricType.GAUGE, "Current memory pool fragmentation ratio")
        self.register_metric("krone_inference_latency_seconds", MetricType.HISTOGRAM, "Inference response latency in seconds")

    def register_metric(self, name: str, metric_type: MetricType, help_text: str) -> None:
        self._definitions[name] = MetricDefinition(name, metric_type, help_text)
        if metric_type == MetricType.COUNTER:
            self._counters[name] = {}
        elif metric_type == MetricType.GAUGE:
            self._gauges[name] = {}
        elif metric_type == MetricType.HISTOGRAM:
            self._histograms[name] = {}

    @staticmethod
    def _normalize_labels(labels: Optional[Dict[str, str]]) -> Tuple[Tuple[str, str], ...]:
        if not labels:
            return ()
        return tuple(sorted(labels.items()))

    async def inc_counter(self, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        async with self._lock:
            lbl_key = self._normalize_labels(labels)
            m_map = self._counters.setdefault(name, {})
            m_map[lbl_key] = m_map.get(lbl_key, 0.0) + value

    async def set_gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        async with self._lock:
            lbl_key = self._normalize_labels(labels)
            m_map = self._gauges.setdefault(name, {})
            m_map[lbl_key] = value

    async def observe_histogram(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        async with self._lock:
            lbl_key = self._normalize_labels(labels)
            m_map = self._histograms.setdefault(name, {})
            if lbl_key not in m_map:
                m_map[lbl_key] = {"_sum": 0.0, "_count": 0.0, **{str(b): 0.0 for b in DEFAULT_HISTOGRAM_BUCKETS}, "+Inf": 0.0}

            h_entry = m_map[lbl_key]
            h_entry["_sum"] += value
            h_entry["_count"] += 1.0

            for b in DEFAULT_HISTOGRAM_BUCKETS:
                if value <= b:
                    h_entry[str(b)] += 1.0
            h_entry["+Inf"] += 1.0

    @staticmethod
    def _format_labels(labels: Tuple[Tuple[str, str], ...], extra_le: Optional[str] = None) -> str:
        parts = [f'{k}="{v}"' for k, v in labels]
        if extra_le is not None:
            parts.append(f'le="{extra_le}"')
        return f"{{{', '.join(parts)}}}" if parts else ""

    async def render_metrics(self) -> str:
        """Renders all registered metrics into Prometheus exposition text format."""
        lines: List[str] = []

        async with self._lock:
            for name, defn in self._definitions.items():
                lines.append(f"# HELP {name} {defn.help_text}")
                lines.append(f"# TYPE {name} {defn.metric_type.value}")

                if defn.metric_type == MetricType.COUNTER:
                    for lbls, val in self._counters.get(name, {}).items():
                        lbl_str = self._format_labels(lbls)
                        lines.append(f"{name}{lbl_str} {val}")

                elif defn.metric_type == MetricType.GAUGE:
                    for lbls, val in self._gauges.get(name, {}).items():
                        lbl_str = self._format_labels(lbls)
                        lines.append(f"{name}{lbl_str} {val}")

                elif defn.metric_type == MetricType.HISTOGRAM:
                    for lbls, entry in self._histograms.get(name, {}).items():
                        for b in DEFAULT_HISTOGRAM_BUCKETS:
                            b_str = str(b)
                            lbl_str = self._format_labels(lbls, extra_le=b_str)
                            lines.append(f"{name}_bucket{lbl_str} {int(entry[b_str])}")

                        lbl_str_inf = self._format_labels(lbls, extra_le="+Inf")
                        lines.append(f"{name}_bucket{lbl_str_inf} {int(entry['+Inf'])}")

                        lbl_base = self._format_labels(lbls)
                        lines.append(f"{name}_sum{lbl_base} {entry['_sum']:.4f}")
                        lines.append(f"{name}_count{lbl_base} {int(entry['_count'])}")

                lines.append("")

        return "\n".join(lines)
