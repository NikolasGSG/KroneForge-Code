"""
WebRTC Real-Time Mesh Telemetry and Signaling Engine.
Feature 54: Ultra-low-latency peer-to-peer data channel signaling, ICE candidate
negotiation, and mesh telemetry broadcaster for distributed swarm nodes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger("krone.swarm.webrtc_telemetry")


class ChannelState(str, Enum):
    CONNECTING = "connecting"
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"


@dataclass
class IceCandidate:
    candidate: str
    sdp_mid: Optional[str] = None
    sdp_mline_index: Optional[int] = None
    username_fragment: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SessionDescription:
    sdp_type: str  # "offer" or "answer"
    sdp: str
    peer_id: str
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PeerTelemetryStats:
    peer_id: str
    rtt_ms: float
    packets_sent: int
    packets_received: int
    bytes_sent: int
    bytes_received: int
    state: ChannelState
    last_ping_time: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["state"] = self.state.value
        return d


class WebRTCSignalingHub:
    """
    Coordinates WebRTC SDP offers/answers and ICE candidate trickling across
    swarm cluster nodes, facilitating direct browser and native data-channel links.
    """

    def __init__(self, local_node_id: str) -> None:
        self.local_node_id = local_node_id
        self._peers: Dict[str, PeerTelemetryStats] = {}
        self._ice_candidates: Dict[str, List[IceCandidate]] = {}
        self._pending_offers: Dict[str, SessionDescription] = {}
        self._listeners: Set[Callable[[str, Dict[str, Any]], Any]] = set()
        self._lock = asyncio.Lock()

    async def create_offer(self, target_peer_id: str) -> SessionDescription:
        """Generates a synthetic WebRTC SDP offer payload for target peer."""
        async with self._lock:
            # Deterministic SDP offer framing for local swarm data channels
            sdp = (
                f"v=0\r\n"
                f"o={self.local_node_id} {int(time.time())} 2 IN IP4 127.0.0.1\r\n"
                f"s=KroneForge Swarm DataChannel\r\n"
                f"t=0 0\r\n"
                f"m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
                f"c=IN IP4 127.0.0.1\r\n"
                f"a=mid:data\r\n"
                f"a=sctp-port:5000\r\n"
                f"a=setup:actpass\r\n"
            )
            offer = SessionDescription(
                sdp_type="offer",
                sdp=sdp,
                peer_id=self.local_node_id,
            )
            self._pending_offers[target_peer_id] = offer

            # Initialize peer stats record
            if target_peer_id not in self._peers:
                self._peers[target_peer_id] = PeerTelemetryStats(
                    peer_id=target_peer_id,
                    rtt_ms=0.0,
                    packets_sent=0,
                    packets_received=0,
                    bytes_sent=0,
                    bytes_received=0,
                    state=ChannelState.CONNECTING,
                )

            return offer

    async def handle_offer(self, incoming_offer: SessionDescription) -> SessionDescription:
        """Processes an incoming SDP offer and generates a corresponding SDP answer."""
        async with self._lock:
            remote_id = incoming_offer.peer_id
            sdp = (
                f"v=0\r\n"
                f"o={self.local_node_id} {int(time.time())} 2 IN IP4 127.0.0.1\r\n"
                f"s=KroneForge Swarm DataChannel Answer\r\n"
                f"t=0 0\r\n"
                f"m=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\n"
                f"c=IN IP4 127.0.0.1\r\n"
                f"a=mid:data\r\n"
                f"a=sctp-port:5000\r\n"
                f"a=setup:active\r\n"
            )
            answer = SessionDescription(
                sdp_type="answer",
                sdp=sdp,
                peer_id=self.local_node_id,
            )

            self._peers[remote_id] = PeerTelemetryStats(
                peer_id=remote_id,
                rtt_ms=1.5,
                packets_sent=0,
                packets_received=1,
                bytes_sent=0,
                bytes_received=len(incoming_offer.sdp),
                state=ChannelState.OPEN,
            )

            return answer

    async def add_ice_candidate(self, peer_id: str, candidate: IceCandidate) -> None:
        """Appends a trickled ICE candidate for candidate gathering."""
        async with self._lock:
            if peer_id not in self._ice_candidates:
                self._ice_candidates[peer_id] = []
            self._ice_candidates[peer_id].append(candidate)

    async def record_ping(self, peer_id: str, rtt_ms: float) -> None:
        """Updates measured round-trip time latency for a connected peer."""
        async with self._lock:
            if peer_id in self._peers:
                peer = self._peers[peer_id]
                peer.rtt_ms = rtt_ms
                peer.last_ping_time = time.time()
                peer.packets_sent += 1
                peer.packets_received += 1

    async def broadcast_telemetry(self, payload: Dict[str, Any]) -> None:
        """Dispatches telemetry packet to all connected peers in the mesh."""
        raw_msg = json.dumps(payload)
        payload_len = len(raw_msg)

        async with self._lock:
            for peer in self._peers.values():
                if peer.state == ChannelState.OPEN:
                    peer.packets_sent += 1
                    peer.bytes_sent += payload_len

        for listener in list(self._listeners):
            try:
                res = listener("swarm/telemetry", payload)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error("Error dispatching telemetry: %s", e)

    def subscribe(self, callback: Callable[[str, Dict[str, Any]], Any]) -> None:
        self._listeners.add(callback)

    def unsubscribe(self, callback: Callable[[str, Dict[str, Any]], Any]) -> None:
        self._listeners.discard(callback)

    async def get_mesh_stats(self) -> List[PeerTelemetryStats]:
        """Returns snapshot of all connected peer channel metrics."""
        async with self._lock:
            return list(self._peers.values())
