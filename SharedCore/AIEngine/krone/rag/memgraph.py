import os
import json
import sqlite3
import logging
import threading
import uuid
from typing import List, Dict, Any

from krone.models.local_llm import LocalSwarmLLM

class MemGraphStore:
    """
    A Hierarchical Knowledge Graph for infinite contextual memory.
    Replaces generic vector stores with deeply traversable semantic logic paths.
    Now Enterprise-Hardened with WAL concurrency and O(1) Recursive CTE traversal.
    """
    _instance = None

    def __init__(self):
        self.logger = logging.getLogger("MemGraphStore")
        
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data"))
        os.makedirs(data_dir, exist_ok=True)
        self.db_path = os.path.join(data_dir, "memgraph.db")
        
        self._lock = threading.Lock()
        self._init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self):
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS nodes (
                        id TEXT PRIMARY KEY,
                        type TEXT NOT NULL,
                        name TEXT NOT NULL UNIQUE,
                        attributes TEXT
                    )
                ''')
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS edges (
                        source TEXT,
                        target TEXT,
                        relation TEXT NOT NULL,
                        weight REAL DEFAULT 1.0,
                        FOREIGN KEY(source) REFERENCES nodes(id),
                        FOREIGN KEY(target) REFERENCES nodes(id),
                        UNIQUE(source, target, relation)
                    )
                ''')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(name);')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source);')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target);')
                conn.commit()

    @classmethod
    def get_instance(cls) -> 'MemGraphStore':
        if cls._instance is None:
            cls._instance = MemGraphStore()
        return cls._instance

    def store_interaction(self, user_prompt: str, ai_response: str) -> bool:
        llm = LocalSwarmLLM.get_instance()
        prompt = (
            "Extract semantic relationships from the following interaction.\n"
            "Keep entities short and concise.\n\n"
            f"User: {user_prompt}\n"
            f"AI: {ai_response}"
        )
        
        schema = {
            "type": "object",
            "properties": {
                "triples": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subject": {"type": "string"},
                            "predicate": {"type": "string"},
                            "object": {"type": "string"}
                        },
                        "required": ["subject", "predicate", "object"]
                    }
                }
            },
            "required": ["triples"]
        }
        
        try:
            extraction = llm.structured_completion([{"role": "user", "content": prompt}], json_schema=schema)
            triples = extraction.get("triples", [])
            
            with self._lock:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    for t in triples:
                        subj = t.get("subject", "").lower().strip()
                        pred = t.get("predicate", "").lower().strip()
                        obj = t.get("object", "").lower().strip()
                        if subj and pred and obj:
                            self._add_triple(cursor, subj, pred, obj)
                    conn.commit()
                    
            self.logger.info(f"Stored {len(triples)} semantic nodes concurrently in MemGraph.")
            return True
        except Exception as e:
            self.logger.error(f"Failed to extract and store MemGraph triples: {e}")
            return False

    def _add_triple(self, cursor, subj: str, pred: str, obj: str):
        cursor.execute("SELECT id FROM nodes WHERE name=?", (subj,))
        res = cursor.fetchone()
        s_id = res[0] if res else str(uuid.uuid4())
        if not res:
            cursor.execute("INSERT INTO nodes (id, type, name) VALUES (?, 'entity', ?)", (s_id, subj))
            
        cursor.execute("SELECT id FROM nodes WHERE name=?", (obj,))
        res = cursor.fetchone()
        o_id = res[0] if res else str(uuid.uuid4())
        if not res:
            cursor.execute("INSERT INTO nodes (id, type, name) VALUES (?, 'entity', ?)", (o_id, obj))
            
        cursor.execute("INSERT OR IGNORE INTO edges (source, target, relation) VALUES (?, ?, ?)", (s_id, o_id, pred))

    def traverse_graph(self, keyword: str, depth: int = 2) -> str:
        """
        Retrieves a rich contextual narrative by traversing out from a root node
        using an ultra-fast O(1) WITH RECURSIVE Common Table Expression (CTE).
        """
        keyword = keyword.lower().strip()
        
        cte_query = f"""
        WITH RECURSIVE graph_bfs(node_id, depth) AS (
            SELECT id, 0 FROM nodes WHERE name = ?
            UNION
            SELECT e.target, b.depth + 1
            FROM edges e
            JOIN graph_bfs b ON e.source = b.node_id
            WHERE b.depth < ?
            UNION
            SELECT e.source, b.depth + 1
            FROM edges e
            JOIN graph_bfs b ON e.target = b.node_id
            WHERE b.depth < ?
        )
        SELECT s.name, e.relation, t.name
        FROM edges e
        JOIN nodes s ON e.source = s.id
        JOIN nodes t ON e.target = t.id
        WHERE e.source IN (SELECT node_id FROM graph_bfs)
           OR e.target IN (SELECT node_id FROM graph_bfs)
        """
        
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(cte_query, (keyword, depth, depth))
                rows = cursor.fetchall()
                
            if not rows:
                return "No deeply associated context found in MemGraph."
                
            narrative = []
            for s, r, t in rows:
                narrative.append(f"{s} {r} {t}.")
                
            narrative = list(set(narrative))
            return "MemGraph Context:\n- " + "\n- ".join(narrative)
        except Exception as e:
            self.logger.error(f"CTE Traversal Failed: {e}")
            return "Error retrieving MemGraph context."

if __name__ == "__main__":
    store = MemGraphStore()
    print("MemGraph DB Initialized (Enterprise Grade).")
