"""
KroneForge v2.0 - Decentralized Gossip-Based P2P Cluster State Broadcast Protocol
Feature Reference: Feature 80 (Decentralized Gossip-Based P2P Cluster State Broadcast Protocol)

Provides epidemic gossip state dissemination, distributed membership tracking,
failure detection with suspect/dead transitions, and anti-entropy cluster synchronization.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import secrets
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger("krone.collab.peer_signaling")


class NodeStatus(str, Enum):
    ALIVE = "alive"
    SUSPECT = "suspect"
    DEAD = "dead"
    LEFT = "left"


class GossipMessageType(str, Enum):
    HEARTBEAT = "heartbeat"
    JOIN = "join"
    LEAVE = "leave"
    STATE_DIGEST = "state_digest"
    DELTA_UPDATE = "delta_update"


@dataclass
class PeerNodeDescriptor:
    node_id: str
    host: str
    port: int
    generation: int = 1
    status: NodeStatus = NodeStatus.ALIVE
    capabilities: List[str] = field(default_factory=list)
    load_score: float = 0.0
    last_seen: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GossipPacket:
    packet_id: str
    sender_id: str
    message_type: GossipMessageType
    payload: Dict[str, Any]
    generation: int
    timestamp: float = field(default_factory=time.time)
    digest_hash: str = ""

    def compute_digest(self, secret: str = "") -> str:
        data = f"{self.packet_id}:{self.sender_id}:{self.message_type.value}:{self.generation}:{secret}"
        return hashlib.sha256(data.encode("utf-8")).hexdigest()


class GossipSignalingCoordinator:
    """
    Decentralized gossip state manager maintaining eventual consistency
    across a distributed KroneForge swarm without single points of failure.
    """

    def __init__(
        self,
        node_id: str,
        host: str = "127.0.0.1",
        port: int = 9001,
        capabilities: Optional[List[str]] = None,
        fanout_k: int = 3,
        gossip_interval_sec: float = 1.0,
        suspect_timeout_sec: float = 5.0,
        dead_timeout_sec: float = 15.0,
        cluster_secret: str = "krone_cluster_shared_secret",
    ) -> None:
        self.node_id = node_id
        self.host = host
        self.port = port
        self.fanout_k = fanout_k
        self.gossip_interval_sec = gossip_interval_sec
        self.suspect_timeout_sec = suspect_timeout_sec
        self.dead_timeout_sec = dead_timeout_sec
        self._cluster_secret = cluster_secret

        self._generation = 1
        self._local_node = PeerNodeDescriptor(
            node_id=self.node_id,
            host=self.host,
            port=self.port,
            generation=self._generation,
            status=NodeStatus.ALIVE,
            capabilities=capabilities or ["inference", "rag", "lsp"],
        )

        self._peers: Dict[str, PeerNodeDescriptor] = {self.node_id: self._local_node}
        self._seen_packets: Set[str] = set()
        self._is_running = False
        self._gossip_task: Optional[asyncio.Task[None]] = None
        self._failure_detector_task: Optional[asyncio.Task[None]] = None
        self._lock = asyncio.Lock()

        # Network transport hook (injected for testing or native sockets)
        self.send_packet_hook: Optional[Callable[[str, int, GossipPacket], asyncio.Future[None]]] = None

    async def start(self) -> None:
        """Starts background gossip disseminator and failure detection loops."""
        async with self._lock:
            if self._is_running:
                return
            self._is_running = True
            self._gossip_task = asyncio.create_task(self._gossip_loop())
            self._failure_detector_task = asyncio.create_task(self._failure_detector_loop())
            logger.info("Gossip coordinator started on node %s (%s:%d)", self.node_id, self.host, self.port)

    async def stop(self) -> None:
        """Broadcasts a leave packet and halts background loops."""
        async with self._lock:
            if not self._is_running:
                return
            self._is_running = False
            self._local_node.status = NodeStatus.LEFT
            self._generation += 1
            self._local_node.generation = self._generation

        # Attempt to broadcast departure packet
        leave_pkt = self._create_packet(
            GossipMessageType.LEAVE,
            {"node": asdict(self._local_node)},
        )
        await self._disseminate_packet(leave_pkt)

        if self._gossip_task and not self._gossip_task.done():
            self._gossip_task.cancel()
        if self._failure_detector_task and not self._failure_detector_task.done():
            self._failure_detector_task.cancel()

        logger.info("Gossip coordinator stopped for node %s", self.node_id)

    def _create_packet(self, msg_type: GossipMessageType, payload: Dict[str, Any]) -> GossipPacket:
        pkt = GossipPacket(
            packet_id=f"gsp_{secrets.token_hex(8)}",
            sender_id=self.node_id,
            message_type=msg_type,
            payload=payload,
            generation=self._generation,
            timestamp=time.time(),
        )
        pkt.digest_hash = pkt.compute_digest(self._cluster_secret)
        return pkt

    async def _gossip_loop(self) -> None:
        """Periodically selects fanout_k random peers and sends cluster state digest."""
        while self._is_running:
            try:
                await asyncio.sleep(self.gossip_interval_sec)
                async with self._lock:
                    self._local_node.last_seen = time.time()
                    self._generation += 1
                    self._local_node.generation = self._generation

                    # Sample k peers (excluding self and dead nodes)
                    eligible = [
                        p for pid, p in self._peers.items()
                        if pid != self.node_id and p.status in (NodeStatus.ALIVE, NodeStatus.SUSPECT)
                    ]
                    if not eligible:
                        continue

                    k = min(self.fanout_k, len(eligible))
                    selected = random.sample(eligible, k)

                    # Build anti-entropy state digest
                    digest_payload = {
                        "nodes": [
                            {
                                "node_id": p.node_id,
                                "host": p.host,
                                "port": p.port,
                                "generation": p.generation,
                                "status": p.status.value,
                                "load_score": p.load_score,
                            }
                            for p in self._peers.values()
                        ]
                    }

                pkt = self._create_packet(GossipMessageType.STATE_DIGEST, digest_payload)
                for peer in selected:
                    await self._send_packet_to_peer(peer.host, peer.port, pkt)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in gossip loop: %s", e)

    async def _failure_detector_loop(self) -> None:
        """Evaluates peer heartbeats and transitions nodes from ALIVE -> SUSPECT -> DEAD."""
        while self._is_running:
            try:
                await asyncio.sleep(self.suspect_timeout_sec / 2.0)
                now = time.time()
                async with self._lock:
                    for pid, peer in list(self._peers.items()):
                        if pid == self.node_id:
                            continue

                        elapsed = now - peer.last_seen
                        if peer.status == NodeStatus.ALIVE and elapsed > self.suspect_timeout_sec:
                            peer.status = NodeStatus.SUSPECT
                            logger.warning("Node %s marked SUSPECT (no heartbeat for %.1fs)", pid, elapsed)
                        elif peer.status == NodeStatus.SUSPECT and elapsed > self.dead_timeout_sec:
                            peer.status = NodeStatus.DEAD
                            logger.error("Node %s marked DEAD (no heartbeat for %.1fs)", pid, elapsed)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in failure detector: %s", e)

    async def receive_packet(self, packet: GossipPacket) -> None:
        """Processes an incoming gossip packet from the network."""
        # 1. Deduplication
        if packet.packet_id in self._seen_packets:
            return
        self._seen_packets.add(packet.packet_id)

        # Bound seen packets memory
        if len(self._seen_packets) > 10_000:
            self._seen_packets = set(list(self._seen_packets)[5000:])

        # 2. Authentication check
        expected_digest = packet.compute_digest(self._cluster_secret)
        if packet.digest_hash != expected_digest:
            logger.warning("Rejected unauthenticated gossip packet %s from %s", packet.packet_id, packet.sender_id)
            return

        # 3. Process based on message type
        async with self._lock:
            if packet.message_type == GossipMessageType.STATE_DIGEST:
                nodes_data = packet.payload.get("nodes", [])
                for nd in nodes_data:
                    self._reconcile_node_state(nd)
            elif packet.message_type == GossipMessageType.JOIN:
                node_info = packet.payload.get("node", {})
                self._reconcile_node_state(node_info)
            elif packet.message_type == GossipMessageType.LEAVE:
                node_info = packet.payload.get("node", {})
                pid = node_info.get("node_id")
                if pid and pid in self._peers:
                    self._peers[pid].status = NodeStatus.LEFT
                    logger.info("Node %s gracefully left the cluster.", pid)

    def _reconcile_node_state(self, data: Dict[str, Any]) -> None:
        pid = data.get("node_id")
        if not pid or pid == self.node_id:
            return

        gen = data.get("generation", 0)
        status = NodeStatus(data.get("status", NodeStatus.ALIVE.value))

        if pid not in self._peers:
            self._peers[pid] = PeerNodeDescriptor(
                node_id=pid,
                host=data["host"],
                port=data["port"],
                generation=gen,
                status=status,
                load_score=data.get("load_score", 0.0),
                last_seen=time.time(),
            )
            logger.info("Discovered new peer node %s (%s:%d)", pid, data["host"], data["port"])
        else:
            existing = self._peers[pid]
            # Lamport clock monotonic reconciliation
            if gen > existing.generation:
                existing.generation = gen
                existing.status = status
                existing.load_score = data.get("load_score", existing.load_score)
                existing.last_seen = time.time()
            elif gen == existing.generation and status != existing.status:
                # Prefer more pessimistic failure state
                if status in (NodeStatus.SUSPECT, NodeStatus.DEAD):
                    existing.status = status

    async def _send_packet_to_peer(self, host: str, port: int, packet: GossipPacket) -> None:
        if self.send_packet_hook:
            try:
                await self.send_packet_hook(host, port, packet)
            except Exception as e:
                logger.debug("Failed sending packet to %s:%d: %s", host, port, e)

    async def _disseminate_packet(self, packet: GossipPacket) -> None:
        async with self._lock:
            peers_list = [p for pid, p in self._peers.items() if pid != self.node_id]
        for p in peers_list:
            await self._send_packet_to_peer(p.host, p.port, packet)

    async def get_active_peers(self) -> List[PeerNodeDescriptor]:
        """Returns list of all active/suspect peers in the cluster."""
        async with self._lock:
            return [
                p for p in self._peers.values()
                if p.status in (NodeStatus.ALIVE, NodeStatus.SUSPECT)
            ]
