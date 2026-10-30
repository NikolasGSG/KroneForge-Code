import sqlite3
import logging
from collections import deque
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

from config import settings

logger = logging.getLogger("ShadowGraph")

class ShadowGraph:
    """
    Semantic dependency graph of the KroneForge codebase.
    Tracks functions, classes, modules, and intents using SQLite with WAL mode,
    unique edge constraints to prevent duplicate edge inflation, and O(V+E)
    BFS traversal using collections.deque.
    """
    def __init__(self, db_path: Optional[str] = None):
        if db_path:
            self.db_path = Path(db_path).resolve()
        else:
            data_dir = Path(settings.WORKSPACE_ROOT) / ".krone" / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = data_dir / "shadow_graph.db"
            
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Opens a configured SQLite connection with foreign keys and WAL mode."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_db(self):
        """Initializes relational tables with unique constraints on edges."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                # Nodes Table: Symbols, modules, and developer intents
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS nodes (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        type TEXT NOT NULL,
                        file_path TEXT,
                        line_start INTEGER,
                        line_end INTEGER,
                        metadata TEXT
                    );
                ''')
                # Edges Table: Unique constraint prevents duplicate edge inflation
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS edges (
                        source_id TEXT NOT NULL,
                        target_id TEXT NOT NULL,
                        rel_type TEXT NOT NULL,
                        weight REAL DEFAULT 1.0,
                        last_updated DATETIME DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (source_id, target_id, rel_type),
                        FOREIGN KEY(source_id) REFERENCES nodes(id) ON DELETE CASCADE,
                        FOREIGN KEY(target_id) REFERENCES nodes(id) ON DELETE CASCADE
                    );
                ''')
                # Indexes for fast directional lookups
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_edges_target ON edges (target_id);')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_nodes_filepath ON nodes (file_path);')
                
                # Developer Intents Table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS intents (
                        id TEXT PRIMARY KEY,
                        node_id TEXT NOT NULL,
                        description TEXT NOT NULL,
                        confidence REAL DEFAULT 1.0,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(node_id) REFERENCES nodes(id) ON DELETE CASCADE
                    );
                ''')
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to initialize ShadowGraph database at {self.db_path}: {e}", exc_info=True)

    def add_node(self, node_id: str, name: str, node_type: str, file_path: Optional[str] = None,
                 line_start: Optional[int] = None, line_end: Optional[int] = None, metadata: Optional[str] = None):
        """Inserts or updates a structural node in the graph."""
        if not node_id:
            return

        try:
            with self._get_connection() as conn:
                conn.execute('''
                    INSERT OR REPLACE INTO nodes (id, name, type, file_path, line_start, line_end, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (node_id, name, node_type, file_path, line_start, line_end, metadata))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to insert node '{node_id}': {e}")

    def add_edge(self, source_id: str, target_id: str, rel_type: str, weight: float = 1.0):
        """Inserts or updates a dependency edge with unique constraint guarantee."""
        if not source_id or not target_id:
            return

        try:
            with self._get_connection() as conn:
                conn.execute('''
                    INSERT OR REPLACE INTO edges (source_id, target_id, rel_type, weight, last_updated)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (source_id, target_id, rel_type, weight))
                conn.commit()
        except Exception as e:
            logger.debug(f"Failed to insert edge '{source_id}' -> '{target_id}': {e}")

    def get_dependencies(self, node_id: str) -> List[Tuple[str, str]]:
        """Returns all incoming dependencies (callers) targeting node_id."""
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if node_id.endswith(":*"):
                    prefix = node_id[:-1]
                    cursor.execute('SELECT source_id, rel_type FROM edges WHERE target_id LIKE ?', (f"{prefix}%",))
                else:
                    cursor.execute('SELECT source_id, rel_type FROM edges WHERE target_id = ?', (node_id,))
                return cursor.fetchall()
        except Exception as e:
            logger.error(f"Failed to query dependencies for '{node_id}': {e}")
            return []

    def get_impact_zone(self, node_id: str, max_depth: int = 3) -> Dict[str, Any]:
        """
        Traces ripple effects of modifications using O(V+E) BFS via collections.deque.
        Returns a mapping of affected symbols and their graph distance from modification.
        """
        impacted: Dict[str, Any] = {}
        queue = deque([(node_id, 0)])
        visited = {node_id}

        while queue:
            current_id, dist = queue.popleft()
            if dist >= max_depth:
                continue

            deps = self.get_dependencies(current_id)
            for source, rel in deps:
                if source not in visited:
                    visited.add(source)
                    impacted[source] = {"distance": dist + 1, "relation": rel}
                    queue.append((source, dist + 1))

        return impacted

    def register_intent(self, intent_id: str, node_id: str, description: str, confidence: float = 1.0):
        """Records AI inferred developer intent mapped to an AST node."""
        try:
            with self._get_connection() as conn:
                conn.execute('''
                    INSERT OR REPLACE INTO intents (id, node_id, description, confidence, timestamp)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ''', (intent_id, node_id, description, confidence))
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to register intent '{intent_id}': {e}")
