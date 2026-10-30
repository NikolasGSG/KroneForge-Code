"""
KroneForge v2.0 - Prompt Prefix KV-Cache Checkpointing & Replay Optimizer
Feature Reference: Feature 77 (Prompt Prefix KV-Cache Checkpointing & Replay Optimizer)

Provides prompt prefix caching, longest-common-prefix (LCP) matching,
KV-cache state checkpointing, and TTFT latency optimization across LLM inference passes.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.models.context_caching")


@dataclass
class PrefixCheckpoint:
    prefix_hash: str
    token_ids: List[int]
    kv_state_id: str
    token_count: int
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 1
    tokens_saved_cumulative: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CacheTelemetry:
    total_checkpoints: int
    total_cached_tokens: int
    cache_hits: int
    cache_misses: int
    total_tokens_saved: int
    estimated_latency_ms_saved: float


class ContextCacheOptimizer:
    """
    Manages prompt prefix checkpoints and computes longest-common-prefix (LCP)
    matches to reuse precomputed KV-cache states and accelerate prefill passes.
    """

    def __init__(
        self,
        max_checkpoints: int = 64,
        max_total_cached_tokens: int = 256_000,
        ttl_seconds: float = 3600.0,
        min_prefix_tokens_to_cache: int = 64,
    ) -> None:
        self._max_checkpoints = max_checkpoints
        self._max_total_cached_tokens = max_total_cached_tokens
        self._ttl_seconds = ttl_seconds
        self._min_prefix_tokens = min_prefix_tokens_to_cache

        self._checkpoints: Dict[str, PrefixCheckpoint] = {}
        # Multi-resolution index: length -> dict(hash -> PrefixCheckpoint)
        self._length_index: Dict[int, Dict[str, PrefixCheckpoint]] = {}

        self._cache_hits = 0
        self._cache_misses = 0
        self._total_tokens_saved = 0
        self._lock = asyncio.Lock()

    @staticmethod
    def _compute_prefix_hash(tokens: List[int]) -> str:
        """Computes SHA-256 hash over binary packed token ID sequence."""
        packed = struct.pack(f"<{len(tokens)}i", *tokens)
        return hashlib.sha256(packed).hexdigest()

    async def register_prefix(
        self,
        token_ids: List[int],
        kv_state_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[PrefixCheckpoint]:
        """Registers a newly computed KV-cache prefix sequence."""
        if len(token_ids) < self._min_prefix_tokens:
            return None

        prefix_hash = self._compute_prefix_hash(token_ids)

        async with self._lock:
            # If already exists, update access time
            if prefix_hash in self._checkpoints:
                cp = self._checkpoints[prefix_hash]
                cp.last_accessed = time.time()
                cp.access_count += 1
                return cp

            # Evict if capacity breached
            await self._evict_if_needed(new_tokens_count=len(token_ids))

            checkpoint = PrefixCheckpoint(
                prefix_hash=prefix_hash,
                token_ids=list(token_ids),
                kv_state_id=kv_state_id,
                token_count=len(token_ids),
                metadata=metadata or {},
            )

            self._checkpoints[prefix_hash] = checkpoint
            self._length_index.setdefault(checkpoint.token_count, {})[prefix_hash] = checkpoint

            logger.debug(
                "Registered prefix checkpoint: hash=%s... tokens=%d kv_state=%s",
                prefix_hash[:8],
                len(token_ids),
                kv_state_id,
            )
            return checkpoint

    async def find_longest_prefix_match(
        self,
        token_ids: List[int],
    ) -> Optional[Tuple[PrefixCheckpoint, int]]:
        """
        Finds the longest cached prefix checkpoint matching the start of the token sequence.
        Returns (PrefixCheckpoint, matched_token_count) or None.
        """
        if len(token_ids) < self._min_prefix_tokens:
            async with self._lock:
                self._cache_misses += 1
            return None

        async with self._lock:
            # Sweep sorted lengths in descending order to match longest prefix first
            available_lengths = sorted(self._length_index.keys(), reverse=True)

            for length in available_lengths:
                if length > len(token_ids):
                    continue

                sub_slice = token_ids[:length]
                slice_hash = self._compute_prefix_hash(sub_slice)

                checkpoint = self._length_index[length].get(slice_hash)
                if checkpoint:
                    # Verified match
                    now = time.time()
                    checkpoint.last_accessed = now
                    checkpoint.access_count += 1
                    checkpoint.tokens_saved_cumulative += length

                    self._cache_hits += 1
                    self._total_tokens_saved += length

                    logger.debug(
                        "Context cache HIT: hash=%s matched %d/%d tokens",
                        slice_hash[:8],
                        length,
                        len(token_ids),
                    )
                    return checkpoint, length

            self._cache_misses += 1
            return None

    async def _evict_if_needed(self, new_tokens_count: int) -> None:
        """Evicts expired or least-recently-used checkpoints to make room."""
        now = time.time()

        # 1. Purge expired entries
        expired_hashes = [
            cp_hash
            for cp_hash, cp in self._checkpoints.items()
            if (now - cp.last_accessed) > self._ttl_seconds
        ]
        for h in expired_hashes:
            self._remove_checkpoint(h)

        # 2. Check total tokens and count limits
        current_tokens = sum(cp.token_count for cp in self._checkpoints.values())
        while (
            len(self._checkpoints) >= self._max_checkpoints
            or (current_tokens + new_tokens_count) > self._max_total_cached_tokens
        ) and self._checkpoints:
            # Pick LRU candidate
            lru_hash = min(self._checkpoints.keys(), key=lambda k: self._checkpoints[k].last_accessed)
            evicted = self._checkpoints[lru_hash]
            current_tokens -= evicted.token_count
            self._remove_checkpoint(lru_hash)
            logger.debug("Evicted LRU context prefix checkpoint: %s", lru_hash[:8])

    def _remove_checkpoint(self, prefix_hash: str) -> None:
        cp = self._checkpoints.pop(prefix_hash, None)
        if cp:
            length_bucket = self._length_index.get(cp.token_count)
            if length_bucket:
                length_bucket.pop(prefix_hash, None)
                if not length_bucket:
                    self._length_index.pop(cp.token_count, None)

    async def get_telemetry(self) -> CacheTelemetry:
        """Computes aggregate cache performance metrics."""
        async with self._lock:
            total_tokens = sum(cp.token_count for cp in self._checkpoints.values())
            # Estimate: ~0.15ms per token avoided in prefill pass on standard GPU/CPU
            estimated_ms = self._total_tokens_saved * 0.15
            return CacheTelemetry(
                total_checkpoints=len(self._checkpoints),
                total_cached_tokens=total_tokens,
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
                total_tokens_saved=self._total_tokens_saved,
                estimated_latency_ms_saved=estimated_ms,
            )

    async def clear(self) -> None:
        """Clears all cached prefix checkpoints."""
        async with self._lock:
            self._checkpoints.clear()
            self._length_index.clear()
            logger.info("Context cache optimizer cleared.")
