"""
Dynamic Hardware-Aware Swarm Load Balancer.
Feature 56: Intelligent routing of prompt evaluations and token generation requests
optimizing for VRAM headroom, compute capacity, network RTT, and KV-cache affinity.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.swarm.load_balancer")


@dataclass
class NodeLoadMetrics:
    node_id: str
    endpoint: str
    vram_free_mb: float
    vram_total_mb: float
    gpu_utilization: float      # 0.0 to 1.0
    rtt_ms: float
    compute_score: float        # Hardware benchmark multiplier (e.g. 1.0 to 10.0)
    active_requests: int = 0
    healthy: bool = True
    last_heartbeat: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RoutingDecision:
    chosen_node_id: str
    endpoint: str
    routing_score: float
    is_sticky_hit: bool
    reason: str


class HardwareAwareLoadBalancer:
    """
    Schedules inference workloads across distributed peers, balancing compute density,
    memory thresholds, and session KV-cache locality.
    """

    def __init__(self, heartbeat_timeout_seconds: float = 12.0) -> None:
        self.heartbeat_timeout = heartbeat_timeout_seconds
        self._nodes: Dict[str, NodeLoadMetrics] = {}
        self._session_affinity: Dict[str, str] = {}  # session_id -> node_id
        self._lock = asyncio.Lock()

    async def update_node_metrics(self, metrics: NodeLoadMetrics) -> None:
        """Updates or registers a cluster peer's real-time hardware telemetry."""
        async with self._lock:
            self._nodes[metrics.node_id] = metrics

    async def mark_node_offline(self, node_id: str) -> None:
        """Marks a peer unhealthy on connection failure."""
        async with self._lock:
            if node_id in self._nodes:
                self._nodes[node_id].healthy = False

    def _calculate_score(self, node: NodeLoadMetrics, requested_tokens: int) -> float:
        """
        Computes composite routing score in range [0.0, 1.0].
        Favors available VRAM, low utilization, low network latency, and high compute index.
        """
        if not node.healthy:
            return -1.0

        # Disqualify if insufficient VRAM for requested tokens (est. 2MB per 1k tokens)
        est_vram_needed_mb = (requested_tokens / 1000.0) * 2.0
        if node.vram_free_mb < est_vram_needed_mb:
            return 0.01

        vram_ratio = node.vram_free_mb / max(1.0, node.vram_total_mb)
        util_headroom = max(0.0, 1.0 - node.gpu_utilization)
        latency_score = 1.0 / (1.0 + (node.rtt_ms / 10.0))  # Decays as RTT exceeds 10ms
        concurrency_penalty = max(0.1, 1.0 - (node.active_requests * 0.15))

        raw_score = (
            (0.35 * vram_ratio) +
            (0.30 * util_headroom) +
            (0.20 * latency_score) +
            (0.15 * min(1.0, node.compute_score / 10.0))
        ) * concurrency_penalty

        return max(0.0, raw_score)

    async def route_request(
        self,
        session_id: str,
        estimated_tokens: int = 512,
        prefer_locality: bool = True,
    ) -> RoutingDecision:
        """
        Selects the optimal node to execute the prompt/generation request.
        Preserves session affinity if the designated node has sufficient headroom.
        """
        async with self._lock:
            now = time.time()

            # Evict stale nodes
            for node in self._nodes.values():
                if now - node.last_heartbeat > self.heartbeat_timeout:
                    node.healthy = False

            active_nodes = [n for n in self._nodes.values() if n.healthy]
            if not active_nodes:
                raise RuntimeError("No healthy cluster peers available in swarm load balancer.")

            # 1. Sticky Session Affinity check
            if prefer_locality and session_id in self._session_affinity:
                sticky_node_id = self._session_affinity[session_id]
                sticky_node = self._nodes.get(sticky_node_id)

                if sticky_node and sticky_node.healthy and sticky_node.vram_free_mb > 500.0:
                    sticky_node.active_requests += 1
                    score = self._calculate_score(sticky_node, estimated_tokens)
                    return RoutingDecision(
                        chosen_node_id=sticky_node.node_id,
                        endpoint=sticky_node.endpoint,
                        routing_score=score,
                        is_sticky_hit=True,
                        reason="KV-cache session locality affinity preserved",
                    )

            # 2. General Score-Weighted Selection
            scored_candidates: List[Tuple[NodeLoadMetrics, float]] = []
            for n in active_nodes:
                s = self._calculate_score(n, estimated_tokens)
                scored_candidates.append((n, s))

            scored_candidates.sort(key=lambda x: x[1], reverse=True)
            best_node, best_score = scored_candidates[0]

            best_node.active_requests += 1
            self._session_affinity[session_id] = best_node.node_id

            return RoutingDecision(
                chosen_node_id=best_node.node_id,
                endpoint=best_node.endpoint,
                routing_score=best_score,
                is_sticky_hit=False,
                reason=f"Optimal hardware capacity (VRAM free: {best_node.vram_free_mb:.0f}MB, RTT: {best_node.rtt_ms:.1f}ms)",
            )

    async def release_request(self, node_id: str) -> None:
        """Decrements active request count when an inference turn completes."""
        async with self._lock:
            if node_id in self._nodes:
                self._nodes[node_id].active_requests = max(0, self._nodes[node_id].active_requests - 1)

    async def get_cluster_overview(self) -> List[Dict[str, Any]]:
        """Returns diagnostic overview of all registered cluster nodes."""
        async with self._lock:
            return [n.to_dict() for n in self._nodes.values()]
