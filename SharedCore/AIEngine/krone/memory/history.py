import sqlite3
import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple

class SohAegisHistoryManager:
    """
    The History Manager implements a 'Time Machine' for AI interactions.
    It uses a Git-like DAG (Directed Acyclic Graph) to store conversation snapshots,
    allowing the user to fork chats and return to previous reasoning states.
    """
    def __init__(self, db_path: str = "core/ai-engine/history.sqlite"):
        self.logger = logging.getLogger("HistoryManager")
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            cursor = conn.cursor()
            # Snapshots: Each 'commit' in the reasoning chain
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS snapshots (
                    id TEXT PRIMARY KEY,
                    parent_id TEXT,
                    room_id TEXT NOT NULL,
                    timestamp REAL,
                    vertical_id TEXT,
                    state_blob TEXT, -- JSON snapshot of LLM context and ShadowGraph state
                    metadata TEXT,
                    FOREIGN KEY(parent_id) REFERENCES snapshots(id) ON DELETE CASCADE
                )
            ''')
            # Interaction logs: Individual messages and tool calls
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_id TEXT,
                    sender TEXT,
                    content TEXT,
                    timestamp REAL,
                    FOREIGN KEY(snapshot_id) REFERENCES snapshots(id) ON DELETE CASCADE
                )
            ''')
            conn.commit()
            
        # Automatically run pruning background task continuously
        import threading
        self.prune_thread = threading.Thread(target=self._run_prune_loop, daemon=True)
        self.prune_thread.start()

    def _run_prune_loop(self):
        """Background thread that wakes up daily to prune the DB."""
        import time
        while True:
            self._prune_old_snapshots()
            # Sleep for 24 hours
            time.sleep(24 * 60 * 60)

    def _prune_old_snapshots(self):
        """
        Automatically prune orphaned branches or snapshots older than 30 days.
        """
        thirty_days_ago = time.time() - (30 * 24 * 60 * 60)
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('DELETE FROM snapshots WHERE timestamp < ?', (thirty_days_ago,))
                deleted_snapshots = cursor.rowcount
                
                # Manual cascade for existing DBs that might lack ON DELETE CASCADE
                cursor.execute('DELETE FROM interactions WHERE snapshot_id NOT IN (SELECT id FROM snapshots)')
                deleted_interactions = cursor.rowcount
                
                conn.commit()
                if deleted_snapshots > 0 or deleted_interactions > 0:
                    self.logger.info(f"Pruned {deleted_snapshots} old snapshots and {deleted_interactions} orphaned interactions.")
        except Exception as e:
            self.logger.error(f"Failed to prune old snapshots: {e}")

    def create_snapshot(self, room_id: str, parent_id: Optional[str], state: Dict[str, Any], vertical: str) -> str:
        """
        Saves the current state of the AI's reasoning.
        """
        import uuid
        snapshot_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO snapshots (id, parent_id, room_id, timestamp, vertical_id, state_blob)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (snapshot_id, parent_id, room_id, time.time(), vertical, json.dumps(state)))
            conn.commit()
        return snapshot_id

    def fork_chat(self, snapshot_id: str, new_room_id: str) -> str:
        """
        Creates a new branch of interaction starting from a specific snapshot.
        """
        # Logic to copy state and create a new room in SessionBroker
        self.logger.info(f"Forking chat from snapshot {snapshot_id} to room {new_room_id}")
        return new_room_id

    def get_history_tree(self, room_id: str) -> List[Dict[str, Any]]:
        """
        Returns the DAG of reasoning states for a specific room.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id, parent_id, timestamp FROM snapshots WHERE room_id = ?', (room_id,))
            return [{"id": row[0], "parent": row[1], "time": row[2]} for row in cursor.fetchall()]

    def recover_state(self, snapshot_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves the reasoning state for a specific snapshot.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT state_blob FROM snapshots WHERE id = ?', (snapshot_id,))
            row = cursor.fetchone()
            return json.loads(row[0]) if row else None
