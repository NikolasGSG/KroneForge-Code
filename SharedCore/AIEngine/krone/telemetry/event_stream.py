"""
KroneForge v2.0 - Server-Sent Events (SSE) & WebSocket Telemetry Streamer
Feature Reference: Feature 110 (Server-Sent Events (SSE) & WebSocket Telemetry Streamer)

Provides real-time pub/sub streaming of inference tokens, build diagnostics,
and agent deliberation rounds formatted for Server-Sent Events (SSE) and WebSockets.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, List, Optional, Set

logger = logging.getLogger("krone.telemetry.event_stream")


@dataclass
class TelemetryEvent:
    event_id: str
    channel: str
    event_name: str
    data: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)

    def to_sse_format(self) -> str:
        """Formats the event into standard Server-Sent Events (SSE) wire protocol."""
        serialized_data = json.dumps(self.data)
        return f"id: {self.event_id}\nevent: {self.event_name}\ndata: {serialized_data}\n\n"


class TelemetryEventStreamer:
    """
    Pub/Sub event broker multiplexing real-time event streams
    across channels with subscriber queue overflow protection.
    """

    def __init__(self, max_subscriber_queue_size: int = 500, heartbeat_interval_sec: float = 15.0) -> None:
        self.max_queue_size = max_subscriber_queue_size
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self._channels: Dict[str, Set[asyncio.Queue[str]]] = {}
        self._lock = asyncio.Lock()
        self._is_running = True

    async def broadcast(
        self,
        channel: str,
        event_name: str,
        data: Dict[str, Any],
    ) -> None:
        """Broadcasts a telemetry event to all subscribers of the channel."""
        event = TelemetryEvent(
            event_id=f"evt_{uuid.uuid4().hex[:8]}",
            channel=channel,
            event_name=event_name,
            data=data,
        )
        sse_chunk = event.to_sse_format()

        async with self._lock:
            subscribers = list(self._channels.get(channel, set()))

        for q in subscribers:
            try:
                q.put_nowait(sse_chunk)
            except asyncio.QueueFull:
                # Drop oldest event to protect memory and prevent slow consumers from lagging
                try:
                    q.get_nowait()
                    q.put_nowait(sse_chunk)
                except (asyncio.QueueEmpty, asyncio.QueueFull):
                    pass

    async def subscribe(self, channel: str) -> AsyncGenerator[str, None]:
        """Subscribes to a channel and yields SSE-formatted event strings."""
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=self.max_queue_size)

        async with self._lock:
            self._channels.setdefault(channel, set()).add(queue)
            logger.debug("New subscriber attached to telemetry channel '%s'", channel)

        try:
            while self._is_running:
                try:
                    chunk = await asyncio.wait_for(queue.get(), timeout=self.heartbeat_interval_sec)
                    yield chunk
                except asyncio.TimeoutError:
                    # Emit SSE keep-alive comment
                    yield f": keep-alive ping {time.time()}\n\n"
        finally:
            async with self._lock:
                if channel in self._channels:
                    self._channels[channel].discard(queue)
                    if not self._channels[channel]:
                        self._channels.pop(channel, None)
            logger.debug("Subscriber detached from telemetry channel '%s'", channel)

    def close(self) -> None:
        self._is_running = False
