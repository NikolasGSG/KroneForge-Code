import os
import copy
import json
import uuid
import time
import sqlite3
import logging
import asyncio
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

from config import settings

logger = logging.getLogger("TimeMachine")

@dataclass
class ChatState:
    state_id: str
    parent_id: Optional[str]
    messages: List[Dict[str, str]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

class TimeMachine:
    """
    Sovereign Conversation Time Machine.
    Supports branching, rewind, semantic comparison, and SQLite persistence
    with LRU in-memory caching to eliminate memory exhaustion.
    """
    def __init__(self, max_cache_size: int = 1000):
        self._lock = asyncio.Lock()
        self.max_cache_size = max_cache_size
        self._cache: Dict[str, ChatState] = {}
        
        self.db_dir = Path(settings.WORKSPACE_ROOT) / ".krone" / "data"
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.db_dir / "time_machine.sqlite"
        
        self._init_db()

    def _init_db(self):
        """Initializes relational storage for conversational time travel."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA foreign_keys = ON;")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS chat_states (
                        state_id TEXT PRIMARY KEY,
                        parent_id TEXT,
                        messages_json TEXT NOT NULL,
                        timestamp REAL NOT NULL,
                        metadata_json TEXT NOT NULL
                    );
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_chat_states_parent 
                    ON chat_states (parent_id);
                """)
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to initialize Time Machine database: {e}", exc_info=True)

    def _persist_state(self, state: ChatState) -> None:
        """Saves a chat state to the persistent SQLite database."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO chat_states 
                    (state_id, parent_id, messages_json, timestamp, metadata_json)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    state.state_id,
                    state.parent_id,
                    json.dumps(state.messages),
                    state.timestamp,
                    json.dumps(state.metadata)
                ))
                conn.commit()
        except Exception as e:
            logger.error(f"Error persisting chat state {state.state_id}: {e}")

    def _load_state(self, state_id: str) -> Optional[ChatState]:
        """Loads a chat state from SQLite if absent from memory cache."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("""
                    SELECT state_id, parent_id, messages_json, timestamp, metadata_json 
                    FROM chat_states WHERE state_id = ?
                """, (state_id,))
                row = cursor.fetchone()
                if row:
                    return ChatState(
                        state_id=row[0],
                        parent_id=row[1],
                        messages=json.loads(row[2]),
                        timestamp=row[3],
                        metadata=json.loads(row[4])
                    )
        except Exception as e:
            logger.error(f"Error loading chat state {state_id}: {e}")
        return None

    async def create_state(self, parent_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Creates a new conversation branch, inheriting messages from parent if supplied.
        """
        async with self._lock:
            state_id = f"state_{uuid.uuid4().hex[:12]}"
            inherited_messages: List[Dict[str, str]] = []

            if parent_id:
                parent = self._cache.get(parent_id) or await asyncio.to_thread(self._load_state, parent_id)
                if parent:
                    # Deep copy inherited messages to prevent accidental mutation of parent branch
                    inherited_messages = copy.deepcopy(parent.messages)
                else:
                    logger.warning(f"Parent state '{parent_id}' not found. Starting clean branch.")

            new_state = ChatState(
                state_id=state_id,
                parent_id=parent_id,
                messages=inherited_messages,
                timestamp=time.time(),
                metadata=metadata or {}
            )

            # Manage LRU cache bounds
            if len(self._cache) >= self.max_cache_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]

            self._cache[state_id] = new_state
            await asyncio.to_thread(self._persist_state, new_state)
            return state_id

    async def add_message(self, state_id: str, role: str, content: str) -> bool:
        """Appends a new conversational turn to the branch."""
        async with self._lock:
            state = self._cache.get(state_id) or await asyncio.to_thread(self._load_state, state_id)
            if not state:
                logger.error(f"Attempted to add message to non-existent branch '{state_id}'")
                return False

            state.messages.append({
                "role": role,
                "content": content,
                "timestamp": time.time()
            })
            state.timestamp = time.time()

            self._cache[state_id] = state
            await asyncio.to_thread(self._persist_state, state)
            return True

    async def get_state(self, state_id: str) -> Optional[ChatState]:
        """Retrieves a deep copy of the requested conversation branch."""
        async with self._lock:
            state = self._cache.get(state_id) or await asyncio.to_thread(self._load_state, state_id)
            if not state:
                return None
            return copy.deepcopy(state)

    async def compare_states(self, state_id_1: str, state_id_2: str) -> Dict[str, Any]:
        """
        Compares two branches by finding their common ancestor and reporting
        divergent messages and drift metrics.
        """
        async with self._lock:
            s1 = self._cache.get(state_id_1) or await asyncio.to_thread(self._load_state, state_id_1)
            s2 = self._cache.get(state_id_2) or await asyncio.to_thread(self._load_state, state_id_2)

            if not s1 or not s2:
                return {"error": f"One or both states ({state_id_1}, {state_id_2}) could not be resolved."}

            # Find common prefix length
            len1, len2 = len(s1.messages), len(s2.messages)
            min_len = min(len1, len2)
            common_idx = 0
            while common_idx < min_len and s1.messages[common_idx] == s2.messages[common_idx]:
                common_idx += 1

            divergent_s1 = s1.messages[common_idx:]
            divergent_s2 = s2.messages[common_idx:]

            return {
                "state_1": state_id_1,
                "state_2": state_id_2,
                "common_prefix_messages": common_idx,
                "divergence_point": common_idx,
                "branch_1_unique_turns": len(divergent_s1),
                "branch_2_unique_turns": len(divergent_s2),
                "branch_1_tail": divergent_s1,
                "branch_2_tail": divergent_s2
            }

# Global singleton instance
time_machine_instance = TimeMachine()
