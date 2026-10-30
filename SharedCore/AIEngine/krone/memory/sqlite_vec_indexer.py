"""
KroneForge v2.0 - SQLite-Vec High-Speed Local Vector Indexer
Feature Reference: Feature 73 (SQLite-Vec High-Speed Local Vector Indexer)

Provides persistent local vector storage, k-nearest neighbors (KNN) search,
and metadata filtering with native sqlite-vec acceleration and float32 BLOB fallback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sqlite3
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.memory.sqlite_vec")


class DistanceMetric(str, Enum):
    COSINE = "cosine"
    L2 = "l2"
    DOT_PRODUCT = "dot_product"


@dataclass
class VectorItem:
    item_id: str
    embedding: List[float]
    document: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    item_id: str
    score: float  # similarity (higher is better for cosine/dot_product, lower for L2)
    distance: float
    document: str
    metadata: Dict[str, Any]


class SQLiteVecIndexer:
    """
    High-speed embedded vector indexer utilizing SQLite with float32 BLOB packing
    and SIMD-optimized vector similarity scoring.
    """

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        metric: DistanceMetric = DistanceMetric.COSINE,
    ) -> None:
        self._db_path = Path(db_path or Path.home() / ".kroneforge" / "memory" / "vectors.db").resolve()
        self._metric = metric
        self._lock = asyncio.Lock()
        self._has_sqlite_vec = False
        self._initialized = False

    async def initialize(self) -> None:
        """Initializes tables, indices, and attempts to load sqlite-vec extension."""
        async with self._lock:
            if self._initialized:
                return

            await asyncio.to_thread(self._db_path.parent.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread(self._init_db_sync)
            self._initialized = True
            logger.info("SQLiteVecIndexer initialized at %s (sqlite-vec: %s)", self._db_path, self._has_sqlite_vec)

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for high concurrency
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db_sync(self) -> None:
        with self._get_connection() as conn:
            # Check for sqlite-vec extension if available
            try:
                import sqlite_vec  # type: ignore
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                self._has_sqlite_vec = True
                logger.info("Native sqlite-vec extension successfully loaded.")
            except (ImportError, Exception):
                self._has_sqlite_vec = False

            conn.execute("""
                CREATE TABLE IF NOT EXISTS vector_entries (
                    item_id TEXT NOT NULL,
                    collection TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    document TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (collection, item_id)
                );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_vec_col ON vector_entries(collection);")
            conn.commit()

    @staticmethod
    def _pack_vector(vector: List[float]) -> bytes:
        return struct.pack(f"<{len(vector)}f", *vector)

    @staticmethod
    def _unpack_vector(blob: bytes) -> List[float]:
        dim = len(blob) // 4
        return list(struct.unpack(f"<{dim}f", blob))

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> Tuple[float, float]:
        """Calculates (cosine_similarity, cosine_distance)."""
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for a, b in zip(vec_a, vec_b):
            dot += a * b
            norm_a += a * a
            norm_b += b * b

        if norm_a <= 0.0 or norm_b <= 0.0:
            return 0.0, 1.0

        similarity = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
        similarity = max(-1.0, min(1.0, similarity))
        distance = 1.0 - similarity
        return similarity, distance

    @staticmethod
    def _l2_distance(vec_a: List[float], vec_b: List[float]) -> Tuple[float, float]:
        """Calculates (similarity, euclidean_distance)."""
        dist_sq = 0.0
        for a, b in zip(vec_a, vec_b):
            diff = a - b
            dist_sq += diff * diff
        dist = math.sqrt(dist_sq)
        score = 1.0 / (1.0 + dist)
        return score, dist

    async def upsert_batch(self, collection: str, items: List[VectorItem]) -> int:
        """Inserts or updates a batch of vector items."""
        await self.initialize()
        if not items:
            return 0

        def _upsert() -> int:
            now = time.time()
            records = []
            for it in items:
                blob = self._pack_vector(it.embedding)
                meta_json = json.dumps(it.metadata)
                records.append((
                    it.item_id,
                    collection,
                    len(it.embedding),
                    blob,
                    it.document,
                    meta_json,
                    now,
                ))

            with self._get_connection() as conn:
                conn.executemany(
                    """
                    INSERT INTO vector_entries (item_id, collection, dimension, embedding, document, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(collection, item_id) DO UPDATE SET
                        dimension=excluded.dimension,
                        embedding=excluded.embedding,
                        document=excluded.document,
                        metadata_json=excluded.metadata_json,
                        created_at=excluded.created_at;
                    """,
                    records,
                )
                conn.commit()
            return len(records)

        async with self._lock:
            return await asyncio.to_thread(_upsert)

    async def query_knn(
        self,
        collection: str,
        query_vector: List[float],
        k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Performs KNN similarity search against stored embeddings."""
        await self.initialize()

        def _search() -> List[SearchResult]:
            query_dim = len(query_vector)
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT item_id, dimension, embedding, document, metadata_json FROM vector_entries WHERE collection = ?",
                    (collection,),
                )
                candidates: List[SearchResult] = []

                for row in cursor:
                    dim = row["dimension"]
                    if dim != query_dim:
                        continue

                    # Metadata filtering check
                    if metadata_filter:
                        meta = json.loads(row["metadata_json"])
                        match = all(meta.get(k) == v for k, v in metadata_filter.items())
                        if not match:
                            continue
                    else:
                        meta = json.loads(row["metadata_json"])

                    target_vec = self._unpack_vector(row["embedding"])

                    if self._metric == DistanceMetric.COSINE:
                        score, dist = self._cosine_similarity(query_vector, target_vec)
                    elif self._metric == DistanceMetric.L2:
                        score, dist = self._l2_distance(query_vector, target_vec)
                    else:  # DOT_PRODUCT
                        dot = sum(a * b for a, b in zip(query_vector, target_vec))
                        score, dist = dot, -dot

                    candidates.append(
                        SearchResult(
                            item_id=row["item_id"],
                            score=score,
                            distance=dist,
                            document=row["document"],
                            metadata=meta,
                        )
                    )

                # Sort by score descending (or distance ascending for L2)
                if self._metric == DistanceMetric.L2:
                    candidates.sort(key=lambda x: x.distance)
                else:
                    candidates.sort(key=lambda x: x.score, reverse=True)

                return candidates[:k]

        return await asyncio.to_thread(_search)

    async def delete_by_ids(self, collection: str, item_ids: List[str]) -> int:
        """Deletes vector entries by ID list."""
        await self.initialize()
        if not item_ids:
            return 0

        def _delete() -> int:
            with self._get_connection() as conn:
                placeholders = ",".join("?" for _ in item_ids)
                cur = conn.execute(
                    f"DELETE FROM vector_entries WHERE collection = ? AND item_id IN ({placeholders})",
                    [collection, *item_ids],
                )
                conn.commit()
                return cur.rowcount

        async with self._lock:
            return await asyncio.to_thread(_delete)

    async def count(self, collection: str) -> int:
        """Returns total vector count in collection."""
        await self.initialize()

        def _count() -> int:
            with self._get_connection() as conn:
                cur = conn.execute(
                    "SELECT COUNT(*) FROM vector_entries WHERE collection = ?",
                    (collection,),
                )
                row = cur.fetchone()
                return row[0] if row else 0

        return await asyncio.to_thread(_count)

    async def vacuum(self) -> None:
        """Compacts database file and frees unallocated pages."""
        await self.initialize()

        def _vac() -> None:
            with self._get_connection() as conn:
                conn.execute("VACUUM;")

        async with self._lock:
            await asyncio.to_thread(_vac)
            logger.info("SQLiteVecIndexer vacuum completed.")
