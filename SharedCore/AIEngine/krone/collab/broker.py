"""
Session Broker for KroneForge Collaborative Intelligence.
Tracks active multi-user workspace sessions, presence, and vertical context with automatic TTL pruning.
"""

import asyncio
from dataclasses import dataclass, field
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

IDENTIFIER_REGEX = re.compile(r"^[a-zA-Z0-9_\-\.]{1,128}$")
DEFAULT_USER_TTL_SECONDS = 300.0  # 5 minutes


def _validate_identifier(val: str, field_name: str) -> str:
    cleaned = (val or "").strip()
    if not cleaned or not IDENTIFIER_REGEX.match(cleaned):
        raise ValueError(f"Invalid {field_name}: {val!r}. Must match regex {IDENTIFIER_REGEX.pattern}")
    return cleaned


@dataclass
class UserPresence:
    user_id: str
    username: str
    cursor_position: Dict[str, int] = field(default_factory=dict)
    last_active: float = field(default_factory=time.time)


@dataclass
class RoomState:
    users: Dict[str, UserPresence] = field(default_factory=dict)
    vertical_context: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)


class SessionBroker:
    """
    Manages active collaborative sessions (workspaces) and tracks the presence
    of connected users and the vertical context of each session.
    Features async locks for thread safety and automatic TTL-based stale user pruning.
    """

    _instance: Optional["SessionBroker"] = None

    def __init__(self):
        # Maps workspace_id -> RoomState
        self._rooms: Dict[str, RoomState] = {}
        self._lock = asyncio.Lock()

    @classmethod
    def get_instance(cls) -> "SessionBroker":
        if cls._instance is None:
            cls._instance = SessionBroker()
        return cls._instance

    async def create_room(self, room_id: str, vertical: str = "general") -> None:
        valid_room = _validate_identifier(room_id, "room_id")
        valid_vertical = (vertical or "general").strip()[:64]
        async with self._lock:
            if valid_room not in self._rooms:
                self._rooms[valid_room] = RoomState(vertical_context=valid_vertical)
                logger.info(
                    "[Collab Broker] Created collaborative workspace: %s (Vertical: %s)",
                    valid_room,
                    valid_vertical,
                )

    async def get_room_vertical(self, room_id: str) -> str:
        async with self._lock:
            if room_id in self._rooms:
                return self._rooms[room_id].vertical_context
            return "general"

    async def join_room(self, room_id: str, user_id: str, username: str) -> None:
        valid_room = _validate_identifier(room_id, "room_id")
        valid_user = _validate_identifier(user_id, "user_id")
        clean_username = (username or "anonymous").strip()[:128]

        async with self._lock:
            if valid_room not in self._rooms:
                self._rooms[valid_room] = RoomState(vertical_context="general")
                logger.info("[Collab Broker] Auto-created workspace: %s", valid_room)

            room = self._rooms[valid_room]
            room.users[valid_user] = UserPresence(
                user_id=valid_user,
                username=clean_username,
                last_active=time.time(),
            )
            logger.info("[Collab Broker] User %s joined workspace %s", clean_username, valid_room)

    async def leave_room(self, room_id: str, user_id: str) -> None:
        async with self._lock:
            if room_id in self._rooms and user_id in self._rooms[room_id].users:
                user = self._rooms[room_id].users[user_id]
                username = user.username
                del self._rooms[room_id].users[user_id]
                logger.info("[Collab Broker] User %s left workspace %s", username, room_id)

                if not self._rooms[room_id].users:
                    del self._rooms[room_id]
                    logger.info("[Collab Broker] Workspace %s closed (empty).", room_id)

    async def update_presence(self, room_id: str, user_id: str, cursor: Dict[str, int]) -> None:
        safe_cursor: Dict[str, int] = {}
        if isinstance(cursor, dict):
            for k, v in cursor.items():
                if isinstance(k, str) and isinstance(v, (int, float)):
                    safe_cursor[k[:32]] = max(0, int(v))

        async with self._lock:
            if room_id in self._rooms and user_id in self._rooms[room_id].users:
                presence = self._rooms[room_id].users[user_id]
                presence.cursor_position = safe_cursor
                presence.last_active = time.time()

    async def set_vertical(self, room_id: str, vertical: str) -> None:
        clean_vertical = (vertical or "general").strip()[:64]
        async with self._lock:
            if room_id in self._rooms:
                self._rooms[room_id].vertical_context = clean_vertical
                logger.info("[Collab Broker] Room %s vertical context updated to: %s", room_id, clean_vertical)

    async def get_active_users(self, room_id: str) -> List[Dict[str, Any]]:
        # Opportunistic prune of stale users
        await self.prune_inactive_users()

        async with self._lock:
            if room_id not in self._rooms:
                return []

            room = self._rooms[room_id]
            return [
                {
                    "user_id": p.user_id,
                    "username": p.username,
                    "cursor": p.cursor_position,
                    "last_active": p.last_active,
                }
                for p in room.users.values()
            ]

    async def prune_inactive_users(self, ttl_seconds: float = DEFAULT_USER_TTL_SECONDS) -> List[Tuple[str, str]]:
        """Removes users who have not sent presence or heartbeats within ttl_seconds."""
        now = time.time()
        pruned: List[Tuple[str, str]] = []

        async with self._lock:
            empty_rooms: List[str] = []
            for room_id, room in self._rooms.items():
                inactive_users = [
                    uid for uid, presence in room.users.items()
                    if (now - presence.last_active) > ttl_seconds
                ]
                for uid in inactive_users:
                    del room.users[uid]
                    pruned.append((room_id, uid))
                    logger.info("[Collab Broker] Pruned inactive user %s from room %s (TTL exceeded)", uid, room_id)

                if not room.users:
                    empty_rooms.append(room_id)

            for room_id in empty_rooms:
                del self._rooms[room_id]
                logger.info("[Collab Broker] Closed abandoned workspace %s after pruning", room_id)

        return pruned
