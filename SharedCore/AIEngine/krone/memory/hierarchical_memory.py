"""
KroneForge v2.0 - Hierarchical Working/Episodic/Semantic Memory Tiering
Feature Reference: Feature 82 (Hierarchical Working/Episodic/Semantic Memory Tiering)

Implements a biological-inspired three-tier memory architecture:
1. Working Memory: Immediate, low-latency in-memory context ring.
2. Episodic Memory: Mid-term chronological interaction & tool traces.
3. Semantic Memory: Long-term consolidated knowledge and code invariants.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("krone.memory.hierarchical")


class MemoryTier(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


@dataclass
class MemoryRecord:
    record_id: str
    tier: MemoryTier
    content: str
    importance: float = 0.5  # 0.0 to 1.0
    access_count: int = 1
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class HierarchicalMemoryManager:
    """
    Coordinates three-tiered memory retention, relevance scoring,
    and background consolidation loops from working memory to long-term semantic storage.
    """

    def __init__(
        self,
        storage_path: Optional[str | Path] = None,
        max_working_records: int = 32,
        max_episodic_records: int = 1000,
        decay_half_life_hours: float = 24.0,
    ) -> None:
        self._storage_path = Path(storage_path or Path.home() / ".kroneforge" / "memory" / "hierarchical.json").resolve()
        self._max_working = max_working_records
        self._max_episodic = max_episodic_records
        self._decay_lambda = 0.693 / (decay_half_life_hours * 3600.0)

        self._working_tier: List[MemoryRecord] = []
        self._episodic_tier: Dict[str, MemoryRecord] = {}
        self._semantic_tier: Dict[str, MemoryRecord] = {}

        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """Loads persistent episodic and semantic tiers from disk."""
        async with self._lock:
            if self._initialized:
                return

            await asyncio.to_thread(self._storage_path.parent.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread(self._load_from_disk_sync)
            self._initialized = True
            logger.info(
                "HierarchicalMemory initialized: %d working, %d episodic, %d semantic",
                len(self._working_tier),
                len(self._episodic_tier),
                len(self._semantic_tier),
            )

    def _load_from_disk_sync(self) -> None:
        if not self._storage_path.exists():
            return

        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for item in data.get("episodic", []):
                rec = MemoryRecord(
                    record_id=item["record_id"],
                    tier=MemoryTier.EPISODIC,
                    content=item["content"],
                    importance=item.get("importance", 0.5),
                    access_count=item.get("access_count", 1),
                    created_at=item.get("created_at", time.time()),
                    last_accessed=item.get("last_accessed", time.time()),
                    tags=item.get("tags", []),
                    metadata=item.get("metadata", {}),
                )
                self._episodic_tier[rec.record_id] = rec

            for item in data.get("semantic", []):
                rec = MemoryRecord(
                    record_id=item["record_id"],
                    tier=MemoryTier.SEMANTIC,
                    content=item["content"],
                    importance=item.get("importance", 0.8),
                    access_count=item.get("access_count", 1),
                    created_at=item.get("created_at", time.time()),
                    last_accessed=item.get("last_accessed", time.time()),
                    tags=item.get("tags", []),
                    metadata=item.get("metadata", {}),
                )
                self._semantic_tier[rec.record_id] = rec

        except Exception as e:
            logger.error("Failed loading hierarchical memory from %s: %s", self._storage_path, e)

    async def _persist_to_disk(self) -> None:
        """Flushes episodic and semantic tiers to persistent JSON atomically."""
        data = {
            "episodic": [asdict(r) for r in self._episodic_tier.values()],
            "semantic": [asdict(r) for r in self._semantic_tier.values()],
            "updated_at": time.time(),
        }

        def _write() -> None:
            tmp = self._storage_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            tmp.replace(self._storage_path)

        await asyncio.to_thread(_write)

    async def add_working_memory(
        self,
        content: str,
        importance: float = 0.5,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryRecord:
        """Pushes a new memory record into the high-speed working tier."""
        await self.initialize()
        rec = MemoryRecord(
            record_id=f"work_{uuid.uuid4().hex[:8]}",
            tier=MemoryTier.WORKING,
            content=content,
            importance=max(0.0, min(1.0, importance)),
            tags=tags or [],
            metadata=metadata or {},
        )

        async with self._lock:
            self._working_tier.append(rec)
            # Check overflow and auto-consolidate oldest working record to episodic
            if len(self._working_tier) > self._max_working:
                overflow_rec = self._working_tier.pop(0)
                await self._demote_to_episodic(overflow_rec)

        return rec

    async def _demote_to_episodic(self, rec: MemoryRecord) -> None:
        """Promotes/demotes working memory record into episodic storage."""
        rec.tier = MemoryTier.EPISODIC
        rec.record_id = f"ep_{uuid.uuid4().hex[:8]}"
        self._episodic_tier[rec.record_id] = rec

        # Prune oldest episodic if cap exceeded
        if len(self._episodic_tier) > self._max_episodic:
            oldest_id = min(self._episodic_tier.keys(), key=lambda k: self._episodic_tier[k].created_at)
            self._episodic_tier.pop(oldest_id, None)

    async def promote_to_semantic(
        self,
        record_id: str,
        consolidated_content: Optional[str] = None,
        importance: float = 0.9,
    ) -> Optional[MemoryRecord]:
        """Elevates an episodic or working memory into permanent semantic storage."""
        await self.initialize()
        async with self._lock:
            source = self._episodic_tier.pop(record_id, None)
            if not source:
                # Check working tier
                for i, w in enumerate(self._working_tier):
                    if w.record_id == record_id:
                        source = self._working_tier.pop(i)
                        break

            if not source:
                return None

            semantic_rec = MemoryRecord(
                record_id=f"sem_{uuid.uuid4().hex[:8]}",
                tier=MemoryTier.SEMANTIC,
                content=consolidated_content or source.content,
                importance=importance,
                tags=source.tags,
                metadata={**source.metadata, "promoted_from": record_id},
            )
            self._semantic_tier[semantic_rec.record_id] = semantic_rec
            await self._persist_to_disk()
            logger.info("Promoted record %s to semantic memory %s", record_id, semantic_rec.record_id)
            return semantic_rec

    def _compute_relevance(self, rec: MemoryRecord, query_tokens: Set[str], now: float) -> float:
        """Heuristic relevance based on lexical overlap, importance, and temporal decay."""
        content_tokens = set(rec.content.lower().split())
        overlap = len(query_tokens.intersection(content_tokens)) / max(1, len(query_tokens))

        elapsed_sec = now - rec.last_accessed
        recency = math.exp(-self._decay_lambda * elapsed_sec)

        tier_multiplier = 1.0
        if rec.tier == MemoryTier.WORKING:
            tier_multiplier = 1.4
        elif rec.tier == MemoryTier.SEMANTIC:
            tier_multiplier = 1.2

        score = (overlap * 0.5 + rec.importance * 0.3 + recency * 0.2) * tier_multiplier
        return score

    async def query_relevant_memories(
        self,
        query: str,
        k: int = 5,
        target_tiers: Optional[List[MemoryTier]] = None,
    ) -> List[MemoryRecord]:
        """Retrieves top-k most relevant records across memory tiers."""
        await self.initialize()
        tiers = target_tiers or [MemoryTier.WORKING, MemoryTier.EPISODIC, MemoryTier.SEMANTIC]
        query_tokens = set(query.lower().split())
        now = time.time()

        async with self._lock:
            candidates: List[MemoryRecord] = []
            if MemoryTier.WORKING in tiers:
                candidates.extend(self._working_tier)
            if MemoryTier.EPISODIC in tiers:
                candidates.extend(self._episodic_tier.values())
            if MemoryTier.SEMANTIC in tiers:
                candidates.extend(self._semantic_tier.values())

            scored = [
                (self._compute_relevance(rec, query_tokens, now), rec)
                for rec in candidates
            ]
            scored.sort(key=lambda x: x[0], reverse=True)

            results: List[MemoryRecord] = []
            for score, rec in scored[:k]:
                rec.access_count += 1
                rec.last_accessed = now
                results.append(rec)

            return results

    async def consolidate(self) -> Dict[str, int]:
        """
        Runs an autonomous memory consolidation cycle:
        - Transfers all working memories to episodic.
        - Identifies high-importance (>= 0.8) episodic records and promotes them to semantic.
        """
        await self.initialize()
        promoted_count = 0
        transferred_count = 0

        async with self._lock:
            # 1. Working -> Episodic
            while self._working_tier:
                w = self._working_tier.pop(0)
                await self._demote_to_episodic(w)
                transferred_count += 1

            # 2. Episodic -> Semantic promotion
            candidates_for_sem = [
                r for r in self._episodic_tier.values()
                if r.importance >= 0.8 or r.access_count >= 5
            ]
            for cand in candidates_for_sem:
                self._episodic_tier.pop(cand.record_id, None)
                sem = MemoryRecord(
                    record_id=f"sem_{uuid.uuid4().hex[:8]}",
                    tier=MemoryTier.SEMANTIC,
                    content=cand.content,
                    importance=cand.importance,
                    tags=cand.tags,
                    metadata={**cand.metadata, "auto_consolidated": True},
                )
                self._semantic_tier[sem.record_id] = sem
                promoted_count += 1

            await self._persist_to_disk()

        logger.info("Consolidation finished: %d transferred, %d promoted", transferred_count, promoted_count)
        return {"transferred": transferred_count, "promoted": promoted_count}
