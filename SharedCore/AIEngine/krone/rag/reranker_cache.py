"""
KroneForge v2.0 - Persistent Cross-Encoder Reranker Score Cache
Feature Reference: Feature 95 (Persistent Cross-Encoder Reranker Score Cache)

Provides a high-speed two-tier (L1 RAM + L2 SQLite WAL) persistent cache for
cross-encoder query-document interaction scores, eliminating redundant neural inference.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import logging
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("krone.rag.reranker_cache")


class RerankerScoreCache:
    """
    Two-tier caching engine for neural reranker scores.
    Microsecond L1 RAM lookup backed by persistent SQLite WAL storage.
    """

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        max_l1_items: int = 10_000,
        default_ttl_seconds: float = 86400.0 * 7,  # 7 days
    ) -> None:
        self._db_path = Path(
            db_path or Path.home() / ".kroneforge" / "rag" / "reranker_cache.db"
        ).resolve()
        self.max_l1_items = max_l1_items
        self.default_ttl_seconds = default_ttl_seconds

        self._l1_cache: collections.OrderedDict[str, float] = collections.OrderedDict()
        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """Initializes SQLite schema and WAL mode."""
        async with self._lock:
            if self._initialized:
                return

            await asyncio.to_thread(self._db_path.parent.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread(self._init_db_sync)
            self._initialized = True
            logger.info("Reranker score cache initialized at %s", self._db_path)

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db_sync(self) -> None:
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS reranker_scores (
                    cache_key TEXT PRIMARY KEY,
                    score REAL NOT NULL,
                    created_at REAL NOT NULL
                );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rerank_created ON reranker_scores(created_at);")
            conn.commit()

    @staticmethod
    def _compute_key(query: str, doc_text: str) -> str:
        q_norm = query.strip().lower()
        d_norm = doc_text.strip().lower()
        content = f"{q_norm}:::KRONE_SPLIT:::{d_norm}".encode("utf-8")
        return hashlib.sha256(content).hexdigest()

    async def get_score(self, query: str, doc_text: str) -> Optional[float]:
        """Looks up cached score in L1 and L2."""
        await self.initialize()
        key = self._compute_key(query, doc_text)

        async with self._lock:
            if key in self._l1_cache:
                self._l1_cache.move_to_end(key)
                return self._l1_cache[key]

        def _get_l2() -> Optional[float]:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT score FROM reranker_scores WHERE cache_key = ?", (key,))
                row = cur.fetchone()
                return float(row[0]) if row else None

        score = await asyncio.to_thread(_get_l2)
        if score is not None:
            async with self._lock:
                self._l1_cache[key] = score
                if len(self._l1_cache) > self.max_l1_items:
                    self._l1_cache.popitem(last=False)

        return score

    async def filter_uncached(
        self,
        query: str,
        candidates: List[Tuple[int, str]],  # (original_index, doc_text)
    ) -> Tuple[Dict[int, float], List[Tuple[int, str]]]:
        """
        Splits candidates into cached hits and uncached items needing neural evaluation.
        Returns (cached_index_to_score_map, uncached_candidate_list).
        """
        await self.initialize()
        cached_hits: Dict[int, float] = {}
        uncached: List[Tuple[int, str]] = []
        keys = [(orig_idx, doc, self._compute_key(query, doc)) for orig_idx, doc in candidates]

        missing_keys: List[Tuple[int, str, str]] = []

        async with self._lock:
            for orig_idx, doc, key in keys:
                if key in self._l1_cache:
                    self._l1_cache.move_to_end(key)
                    cached_hits[orig_idx] = self._l1_cache[key]
                else:
                    missing_keys.append((orig_idx, doc, key))

        if not missing_keys:
            return cached_hits, uncached

        # Check L2 for missing keys
        def _check_l2() -> Tuple[Dict[int, float], List[Tuple[int, str]]]:
            l2_hits: Dict[int, float] = {}
            l2_miss: List[Tuple[int, str]] = []

            with self._get_connection() as conn:
                for orig_idx, doc, key in missing_keys:
                    cur = conn.execute("SELECT score FROM reranker_scores WHERE cache_key = ?", (key,))
                    row = cur.fetchone()
                    if row:
                        l2_hits[orig_idx] = float(row[0])
                    else:
                        l2_miss.append((orig_idx, doc))
            return l2_hits, l2_miss

        l2_hits, l2_miss = await asyncio.to_thread(_check_l2)
        cached_hits.update(l2_hits)
        uncached.extend(l2_miss)

        return cached_hits, uncached

    async def put_batch(self, query: str, scored_pairs: List[Tuple[str, float]]) -> None:
        """Stores a batch of computed reranking scores into L1 and L2."""
        await self.initialize()
        if not scored_pairs:
            return

        now = time.time()
        records: List[Tuple[str, float, float]] = []

        async with self._lock:
            for doc, score in scored_pairs:
                key = self._compute_key(query, doc)
                self._l1_cache[key] = score
                if len(self._l1_cache) > self.max_l1_items:
                    self._l1_cache.popitem(last=False)
                records.append((key, score, now))

        def _write_l2() -> None:
            with self._get_connection() as conn:
                conn.executemany(
                    """
                    INSERT INTO reranker_scores (cache_key, score, created_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET score=excluded.score, created_at=excluded.created_at;
                    """,
                    records,
                )
                conn.commit()

        await asyncio.to_thread(_write_l2)
