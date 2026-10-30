import os
import json
import time
import sqlite3
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional

from config import settings

logger = logging.getLogger("MemoryStore")

try:
    import chromadb
    _HAS_CHROMADB = True
except ImportError:
    chromadb = None
    _HAS_CHROMADB = False
    logger.warning("chromadb not installed. Semantic vector store operations will degrade gracefully.")

class MemoryStore:
    """
    Dual-backend memory engine for KroneForge:
    - Structured episodic memory persisted in SQLite (WAL mode, indexed).
    - Semantic vector memory persisted in ChromaDB.
    """
    _instance = None

    def __init__(self):
        self._lock = threading.Lock()
        self.data_dir = Path(settings.WORKSPACE_ROOT) / ".krone" / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.db_path = self.data_dir / "memory.sqlite"
        self.chroma_path = self.data_dir / "chroma_db"
        self.chroma_path.mkdir(parents=True, exist_ok=True)

        self._init_sqlite()
        self._init_chroma()

    @classmethod
    def get_instance(cls) -> 'MemoryStore':
        if cls._instance is None:
            cls._instance = MemoryStore()
        return cls._instance

    def _get_connection(self) -> sqlite3.Connection:
        """Opens a configured SQLite connection with WAL journal mode and foreign keys."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite(self):
        """Initializes relational episodic memory schema with indexing."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS episodic_memory (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        timestamp REAL NOT NULL
                    );
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_episodic_user_timestamp 
                    ON episodic_memory (user_id, timestamp);
                """)
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to initialize SQLite episodic memory store: {e}", exc_info=True)

    def _init_chroma(self):
        """Initializes ChromaDB persistent client and collection."""
        self.chroma_client = None
        self.collection = None
        if _HAS_CHROMADB and chromadb is not None:
            try:
                self.chroma_client = chromadb.PersistentClient(path=str(self.chroma_path))
                self.collection = self.chroma_client.get_or_create_collection(
                    name="krone_knowledge_base",
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info("ChromaDB vector store initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize ChromaDB client at {self.chroma_path}: {e}")

    def add_episodic_memory(self, user_id: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Stores a timestamped episodic interaction tagged to an authenticated user."""
        if not user_id or not content:
            return False

        meta_json = json.dumps(metadata or {})
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO episodic_memory (user_id, content, metadata_json, timestamp)
                    VALUES (?, ?, ?, ?)
                """, (user_id, content, meta_json, time.time()))
                conn.commit()
            return True
        except Exception as e:
            logger.error(f"Failed to add episodic memory for user '{user_id}': {e}")
            return False

    def get_episodic_memories(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Retrieves chronological episodic memories for a specific user identity."""
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("""
                    SELECT id, user_id, content, metadata_json, timestamp 
                    FROM episodic_memory 
                    WHERE user_id = ? 
                    ORDER BY timestamp DESC 
                    LIMIT ?
                """, (user_id, limit))
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    results.append({
                        "id": row["id"],
                        "user_id": row["user_id"],
                        "content": row["content"],
                        "metadata": json.loads(row["metadata_json"]),
                        "timestamp": row["timestamp"]
                    })
                return results
        except Exception as e:
            logger.error(f"Failed to query episodic memories for '{user_id}': {e}")
            return []

    def clear_episodic_memory(self, user_id: str) -> bool:
        """GDPR/Compliance: Deletes all episodic memories for a given user."""
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM episodic_memory WHERE user_id = ?", (user_id,))
                conn.commit()
            logger.info(f"Purged episodic memories for user '{user_id}'")
            return True
        except Exception as e:
            logger.error(f"Failed to purge episodic memory for user '{user_id}': {e}")
            return False

    def add_document(self, doc_id: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Indexes a document into the ChromaDB vector store."""
        if not doc_id or not content:
            return False

        if not self.collection:
            logger.warning("Vector collection not available; document indexing skipped.")
            return False

        try:
            with self._lock:
                # Sanitize metadata for ChromaDB (values must be str, int, float, bool)
                clean_meta: Dict[str, Any] = {}
                if metadata:
                    for k, v in metadata.items():
                        if isinstance(v, (str, int, float, bool)):
                            clean_meta[k] = v
                        else:
                            clean_meta[k] = str(v)
                clean_meta["indexed_at"] = time.time()

                self.collection.upsert(
                    ids=[doc_id],
                    documents=[content],
                    metadatas=[clean_meta]
                )
            logger.info(f"Indexed document '{doc_id}' into ChromaDB knowledge base.")
            return True
        except Exception as e:
            logger.error(f"Error indexing document '{doc_id}' in ChromaDB: {e}", exc_info=True)
            return False

    def search_documents(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Queries the vector knowledge base for top matching context snippets."""
        if not self.collection or not query:
            return []

        try:
            with self._lock:
                res = self.collection.query(query_texts=[query], n_results=n_results)

            output = []
            if res and res.get("documents") and len(res["documents"]) > 0:
                for i, doc in enumerate(res["documents"][0]):
                    doc_id = res["ids"][0][i] if res.get("ids") else f"doc_{i}"
                    meta = res["metadatas"][0][i] if res.get("metadatas") else {}
                    distance = res["distances"][0][i] if res.get("distances") else 1.0
                    output.append({
                        "doc_id": doc_id,
                        "content": doc,
                        "metadata": meta,
                        "distance": distance
                    })
            return output
        except Exception as e:
            logger.error(f"Error querying semantic documents: {e}")
            return []

# Global singleton instance
memory_store = MemoryStore.get_instance()
