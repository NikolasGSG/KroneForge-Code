"""
Distributed Multi-Agent Session State Synchronization.
Feature 58: Synchronizes shared agent scratchpads, conversation history, and file locks
across distributed swarm nodes using vector clocks and idempotency verification.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.collab.session_sync")


@dataclass
class FileLock:
    file_path: str
    owner_agent_id: str
    acquired_at: float
    expires_at: float


@dataclass
class AgentSessionState:
    session_id: str
    vector_clock: Dict[str, int] = field(default_factory=dict)
    conversation_history: List[Dict[str, Any]] = field(default_factory=list)
    shared_scratchpad: Dict[str, Any] = field(default_factory=dict)
    active_goals: List[str] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AgentSessionState:
        return cls(**data)


class DistributedSessionSynchronizer:
    """
    Coordinates distributed session state across swarm peers, resolving causal
    ordering with vector clocks and managing cooperative file lock contention.
    """

    def __init__(self, local_agent_id: str) -> None:
        self.local_agent_id = local_agent_id
        self._sessions: Dict[str, AgentSessionState] = {}
        self._file_locks: Dict[str, FileLock] = {}
        self._seen_idempotency_keys: Set[str] = set()
        self._lock = asyncio.Lock()

    def _increment_clock(self, session: AgentSessionState) -> None:
        curr = session.vector_clock.get(self.local_agent_id, 0)
        session.vector_clock[self.local_agent_id] = curr + 1
        session.last_updated = time.time()

    async def get_or_create_session(self, session_id: str) -> AgentSessionState:
        """Retrieves or initializes a tracked agent session."""
        async with self._lock:
            if session_id not in self._sessions:
                s = AgentSessionState(
                    session_id=session_id,
                    vector_clock={self.local_agent_id: 1},
                )
                self._sessions[session_id] = s
            return copy.deepcopy(self._sessions[session_id])

    async def update_scratchpad(
        self,
        session_id: str,
        key: str,
        value: Any,
        idempotency_key: Optional[str] = None,
    ) -> bool:
        """Writes or updates an item in the shared session scratchpad."""
        async with self._lock:
            if idempotency_key:
                if idempotency_key in self._seen_idempotency_keys:
                    return False  # Already applied
                self._seen_idempotency_keys.add(idempotency_key)

            if session_id not in self._sessions:
                self._sessions[session_id] = AgentSessionState(session_id=session_id)

            session = self._sessions[session_id]
            session.shared_scratchpad[key] = value
            self._increment_clock(session)
            return True

    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        idempotency_key: Optional[str] = None,
    ) -> bool:
        """Appends a dialogue turn to the session conversation log."""
        async with self._lock:
            if idempotency_key:
                if idempotency_key in self._seen_idempotency_keys:
                    return False
                self._seen_idempotency_keys.add(idempotency_key)

            if session_id not in self._sessions:
                self._sessions[session_id] = AgentSessionState(session_id=session_id)

            session = self._sessions[session_id]
            session.conversation_history.append({
                "role": role,
                "content": content,
                "author": self.local_agent_id,
                "timestamp": time.time(),
            })
            self._increment_clock(session)
            return True

    async def acquire_file_lock(
        self,
        file_path: str,
        timeout_seconds: float = 30.0,
    ) -> bool:
        """
        Attempts to acquire an exclusive lock on a file path for editing.
        Automatically breaks expired locks.
        """
        async with self._lock:
            now = time.time()
            existing = self._file_locks.get(file_path)

            if existing:
                if now < existing.expires_at and existing.owner_agent_id != self.local_agent_id:
                    return False  # Locked by another active agent

            # Grant lock
            self._file_locks[file_path] = FileLock(
                file_path=file_path,
                owner_agent_id=self.local_agent_id,
                acquired_at=now,
                expires_at=now + timeout_seconds,
            )
            return True

    async def release_file_lock(self, file_path: str) -> bool:
        """Releases an acquired file lock."""
        async with self._lock:
            existing = self._file_locks.get(file_path)
            if existing and existing.owner_agent_id == self.local_agent_id:
                del self._file_locks[file_path]
                return True
            return False

    async def merge_remote_session(self, remote_state: AgentSessionState) -> AgentSessionState:
        """
        Merges an inbound remote session snapshot using vector clock reconciliation.
        Scratchpad keys and conversation history are united without data loss.
        """
        async with self._lock:
            sid = remote_state.session_id
            if sid not in self._sessions:
                self._sessions[sid] = copy.deepcopy(remote_state)
                return self._sessions[sid]

            local = self._sessions[sid]

            # Merge vector clock taking element-wise maximum
            for peer, clk in remote_state.vector_clock.items():
                local.vector_clock[peer] = max(local.vector_clock.get(peer, 0), clk)

            # Union scratchpad (last write wins on key collision based on timestamps)
            for k, v in remote_state.shared_scratchpad.items():
                if k not in local.shared_scratchpad or remote_state.last_updated > local.last_updated:
                    local.shared_scratchpad[k] = v

            # Union conversation history preserving order
            existing_msgs = {(m.get("author", ""), m.get("timestamp", 0)) for m in local.conversation_history}
            for r_msg in remote_state.conversation_history:
                key = (r_msg.get("author", ""), r_msg.get("timestamp", 0))
                if key not in existing_msgs:
                    local.conversation_history.append(r_msg)

            local.conversation_history.sort(key=lambda m: m.get("timestamp", 0))
            local.last_updated = max(local.last_updated, remote_state.last_updated)

            return copy.deepcopy(local)
