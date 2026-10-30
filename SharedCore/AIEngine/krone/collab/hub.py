"""
Asynchronous WebSocket Collaboration Hub for KroneForge.
Manages multi-user workspace sockets, streaming agent debate events, and state sync.
"""

import asyncio
from dataclasses import asdict, dataclass, field
import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union

from .broker import SessionBroker

logger = logging.getLogger(__name__)


@dataclass
class HubMessage:
    """Standardized WebSocket frame for Collab routing."""
    kind: str  # "state_diff", "presence", "cursor", "chat", "swarm_event", "universal_event"
    room: str
    user_id: str
    payload: dict = field(default_factory=dict)


BroadcastFn = Union[Callable[[HubMessage], Awaitable[Any]], Callable[[HubMessage], Any]]


class WebsocketHub:
    """
    Asynchronous WebSocket manager for real-time multi-user collaboration.
    Allows multiple IDE clients (Tauri Native or Web) to connect to the same 
    Council instance, broadcasting code changes and agent debate events instantly.
    Uses asyncio locks to manage connections thread-safely without deadlocks.
    """

    def __init__(self, broker: SessionBroker):
        self.broker = broker
        # Map of room_id -> list of active websocket connection objects
        self._active_connections: Dict[str, List[Any]] = {}
        self._handlers: Dict[str, BroadcastFn] = {}
        self._lock = asyncio.Lock()

    def on_message(self, kind: str, handler: BroadcastFn) -> None:
        """Register a handler for a specific message kind."""
        self._handlers[kind] = handler

    async def connect(self, room: str, websocket: Any) -> None:
        """Called when a client connects to a room via WS."""
        await websocket.accept()
        needs_room_creation = False
        async with self._lock:
            if room not in self._active_connections:
                self._active_connections[room] = []
                needs_room_creation = True

            self._active_connections[room].append(websocket)
            logger.info("[Hub] New WebSocket connection established in room: %s", room)

        # Await broker calls outside the hub lock to prevent deadlocks
        if needs_room_creation:
            try:
                await self.broker.create_room(room)
            except Exception as e:
                logger.error("[Hub] Error creating room in broker: %s", e)

    async def disconnect(self, room: str, websocket: Any, user_id: str) -> None:
        """Called when a WS connection drops."""
        async with self._lock:
            if room in self._active_connections and websocket in self._active_connections[room]:
                self._active_connections[room].remove(websocket)
                if not self._active_connections[room]:
                    del self._active_connections[room]
                    logger.info("[Hub] All connections dropped for room: %s", room)

        # Broker cleanup outside hub lock
        try:
            await self.broker.leave_room(room, user_id)
        except Exception as e:
            logger.error("[Hub] Error updating broker on client disconnect: %s", e)

    async def broadcast(self, room: str, message: HubMessage) -> None:
        """Broadcasts a payload to all connected clients in a workspace."""
        msg_str = json.dumps(asdict(message))

        async with self._lock:
            if room not in self._active_connections:
                return
            connections_snapshot = list(self._active_connections[room])

        if not connections_snapshot:
            return

        dead_connections: List[Any] = []
        send_tasks = []
        for connection in connections_snapshot:
            send_tasks.append(connection.send_text(msg_str))

        results = await asyncio.gather(*send_tasks, return_exceptions=True)
        for conn, res in zip(connections_snapshot, results):
            if isinstance(res, Exception):
                logger.warning("[Hub] Broadcast failed for client in room %s: %s", room, res)
                dead_connections.append(conn)

        # Prune any disconnected sockets that failed during broadcast
        if dead_connections:
            async with self._lock:
                if room in self._active_connections:
                    for dead_conn in dead_connections:
                        if dead_conn in self._active_connections[room]:
                            self._active_connections[room].remove(dead_conn)
                    if not self._active_connections[room]:
                        del self._active_connections[room]
                        logger.info("[Hub] Room %s emptied after pruning dead connections", room)

    async def handle_incoming(self, raw_message: str, default_room: str, default_user_id: str) -> None:
        """Parses incoming WebSocket frame and dispatches to registered handler or broadcasts."""
        try:
            data = json.loads(raw_message)
            kind = str(data.get("kind", "chat"))
            room = str(data.get("room", default_room))
            user_id = str(data.get("user_id", default_user_id))
            payload = data.get("payload", {})

            msg = HubMessage(kind=kind, room=room, user_id=user_id, payload=payload)

            handler = self._handlers.get(kind)
            if handler:
                res = handler(msg)
                if asyncio.iscoroutine(res):
                    await res
            else:
                await self.broadcast(room, msg)
        except Exception as e:
            logger.error("[Hub] Failed to handle incoming message: %s", e, exc_info=True)

    async def broadcast_swarm_event(self, room: str, agent_name: str, event_text: str) -> None:
        """Helper to stream Council debate logs to the frontend real-time."""
        msg = HubMessage(
            kind="swarm_event",
            room=room,
            user_id="system",
            payload={"agent": agent_name, "text": event_text, "type": "event"},
        )
        await self.broadcast(room, msg)

    async def broadcast_universal_event(self, room: str, event_type: str, sender: str, data: dict) -> None:
        """Universal Event Bus: Standardized schema for Insights, Progress, and Verification events."""
        msg = HubMessage(
            kind="universal_event",
            room=room,
            user_id="system",
            payload={
                "type": event_type,  # "insight", "progress", "verification"
                "sender": sender,
                "data": data,
            },
        )
        await self.broadcast(room, msg)
