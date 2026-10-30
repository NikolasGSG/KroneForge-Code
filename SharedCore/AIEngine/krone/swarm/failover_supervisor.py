"""
Swarm Node Fault Tolerance and Re-sharding Supervisor.
Feature 57: Real-time heartbeat supervisor detecting node dropouts, triggering
automated layer re-sharding, and preventing cluster partition cascades.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.swarm.failover_supervisor")


class NodeStatus(str, Enum):
    HEALTHY = "healthy"
    SUSPECT = "suspect"
    DEAD = "dead"


@dataclass
class NodeHealthRecord:
    node_id: str
    endpoint: str
    vram_capacity_mb: float
    start_layer: int
    end_layer: int
    last_heartbeat: float = field(default_factory=time.time)
    status: NodeStatus = NodeStatus.HEALTHY
    consecutive_misses: int = 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class ReShardingPlan:
    plan_id: str
    failed_node_id: str
    orphaned_layers: Tuple[int, int]
    new_assignments: Dict[str, Tuple[int, int]]  # node_id -> (start_layer, end_layer)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "failed_node_id": self.failed_node_id,
            "orphaned_layers": list(self.orphaned_layers),
            "new_assignments": {k: list(v) for k, v in self.new_assignments.items()},
            "timestamp": self.timestamp,
        }


class SwarmFailoverSupervisor:
    """
    Supervises cluster topology health, rapidly discovering peer dropouts and
    re-distributing model layer partitions without aborting generation requests.
    """

    def __init__(
        self,
        suspect_timeout_seconds: float = 6.0,
        dead_timeout_seconds: float = 12.0,
        total_model_layers: int = 32,
    ) -> None:
        self.suspect_timeout = suspect_timeout_seconds
        self.dead_timeout = dead_timeout_seconds
        self.total_model_layers = total_model_layers

        self._nodes: Dict[str, NodeHealthRecord] = {}
        self._listeners: Set[Callable[[ReShardingPlan], Any]] = set()
        self._lock = asyncio.Lock()

    async def register_node(
        self,
        node_id: str,
        endpoint: str,
        vram_mb: float,
        start_layer: int,
        end_layer: int,
    ) -> None:
        """Registers or refreshes node participation in the cluster."""
        async with self._lock:
            self._nodes[node_id] = NodeHealthRecord(
                node_id=node_id,
                endpoint=endpoint,
                vram_capacity_mb=vram_mb,
                start_layer=start_layer,
                end_layer=end_layer,
                last_heartbeat=time.time(),
                status=NodeStatus.HEALTHY,
                consecutive_misses=0,
            )

    async def heartbeat(self, node_id: str) -> None:
        """Records a successful heartbeat beacon from a cluster node."""
        async with self._lock:
            if node_id in self._nodes:
                node = self._nodes[node_id]
                node.last_heartbeat = time.time()
                node.status = NodeStatus.HEALTHY
                node.consecutive_misses = 0

    def compute_resharding(
        self,
        failed_node: NodeHealthRecord,
        surviving_nodes: List[NodeHealthRecord],
    ) -> ReShardingPlan:
        """
        Calculates optimal redistribution of model layers across surviving peers.
        Allocates layers proportionally to surviving nodes' VRAM capacity.
        """
        total_layers = self.total_model_layers
        if not surviving_nodes:
            raise RuntimeError("Fatal: all cluster peers dropped out; zero surviving nodes.")

        total_surviving_vram = sum(n.vram_capacity_mb for n in surviving_nodes)
        if total_surviving_vram == 0:
            total_surviving_vram = 1.0

        new_assignments: Dict[str, Tuple[int, int]] = {}
        current_layer = 0

        for idx, node in enumerate(surviving_nodes):
            vram_share = node.vram_capacity_mb / total_surviving_vram
            layers_count = int(round(vram_share * total_layers))

            if idx == len(surviving_nodes) - 1:
                # Last node takes remaining layers to cover all layers exactly
                end_l = total_layers - 1
            else:
                end_l = min(total_layers - 1, current_layer + max(1, layers_count) - 1)

            new_assignments[node.node_id] = (current_layer, end_l)
            current_layer = end_l + 1

        plan = ReShardingPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:6]}",
            failed_node_id=failed_node.node_id,
            orphaned_layers=(failed_node.start_layer, failed_node.end_layer),
            new_assignments=new_assignments,
        )

        return plan

    async def inspect_cluster_health(self) -> List[ReShardingPlan]:
        """
        Polls health state of all registered nodes, identifying dropouts
        and generating re-sharding plans for newly failed nodes.
        """
        async with self._lock:
            now = time.time()
            plans: List[ReShardingPlan] = []

            for node in self._nodes.values():
                elapsed = now - node.last_heartbeat

                if elapsed > self.dead_timeout and node.status != NodeStatus.DEAD:
                    node.status = NodeStatus.DEAD
                    logger.error("Node `%s` marked DEAD after %.1fs heartbeat timeout",
                                 node.node_id, elapsed)

                    # Compute recovery re-sharding
                    survivors = [n for n in self._nodes.values() if n.status != NodeStatus.DEAD]
                    if survivors:
                        plan = self.compute_resharding(node, survivors)
                        plans.append(plan)

                elif elapsed > self.suspect_timeout and node.status == NodeStatus.HEALTHY:
                    node.status = NodeStatus.SUSPECT
                    node.consecutive_misses += 1
                    logger.warning("Node `%s` SUSPECT: missed heartbeat (%.1fs elapsed)",
                                   node.node_id, elapsed)

            return plans

    def subscribe(self, callback: Callable[[ReShardingPlan], Any]) -> None:
        self._listeners.add(callback)

    def unsubscribe(self, callback: Callable[[ReShardingPlan], Any]) -> None:
        self._listeners.discard(callback)

    async def broadcast_plan(self, plan: ReShardingPlan) -> None:
        """Notifies cluster listeners of an active re-sharding repartition."""
        for cb in list(self._listeners):
            try:
                res = cb(plan)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error("Error broadcasting re-sharding plan: %s", e)
