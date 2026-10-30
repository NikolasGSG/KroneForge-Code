"""High-Performance LRU Adapter Weight Cache with VRAM Quota Enforcement.

Maintains multi-tenant LoRA adapter weights in memory with strict byte quotas,
least-recently-used eviction policy, priority pinning, and async weight hydration.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class AdapterCacheRecord:
    """In-memory descriptor for a cached LoRA adapter."""

    adapter_id: str
    rank: int
    alpha: float
    byte_size: int
    weights_a: List[float]
    weights_b: List[float]
    last_access: float = field(default_factory=time.time)
    pinned: bool = False


class AdapterVramCache:
    """Manages adapter weight storage under a strict memory ceiling."""

    def __init__(self, max_vram_bytes: int = 1024 * 1024 * 1024) -> None:  # Default 1GB
        self.max_vram_bytes = max_vram_bytes
        self._cache: Dict[str, AdapterCacheRecord] = {}
        self._current_bytes: int = 0
        self._lock = asyncio.Lock()

    @property
    def current_usage_bytes(self) -> int:
        """Total memory consumed by cached adapters."""
        return self._current_bytes

    @property
    def cached_count(self) -> int:
        """Number of active adapters in cache."""
        return len(self._cache)

    async def get_adapter(self, adapter_id: str) -> Optional[AdapterCacheRecord]:
        """Retrieves an adapter and updates its LRU access timestamp."""
        async with self._lock:
            record = self._cache.get(adapter_id)
            if record is not None:
                record.last_access = time.time()
            return record

    async def put_adapter(
        self,
        adapter_id: str,
        rank: int,
        alpha: float,
        weights_a: Sequence[float],
        weights_b: Sequence[float],
        pinned: bool = False,
    ) -> AdapterCacheRecord:
        """Stores adapter weights in cache, evicting cold adapters if quota is exceeded."""
        byte_size = (len(weights_a) + len(weights_b)) * 4  # 4 bytes per float32

        if byte_size > self.max_vram_bytes:
            raise MemoryError(
                f"Adapter {adapter_id} ({byte_size} bytes) exceeds total cache quota ({self.max_vram_bytes} bytes)"
            )

        async with self._lock:
            # If already exists, subtract old size
            if adapter_id in self._cache:
                self._current_bytes -= self._cache[adapter_id].byte_size

            # Evict LRU unpinned adapters until space is available
            while self._current_bytes + byte_size > self.max_vram_bytes:
                evictable = [r for r in self._cache.values() if not r.pinned]
                if not evictable:
                    raise MemoryError("Cache quota full and all resident adapters are pinned")

                # Find oldest access
                oldest = min(evictable, key=lambda r: r.last_access)
                self._current_bytes -= oldest.byte_size
                del self._cache[oldest.adapter_id]

            record = AdapterCacheRecord(
                adapter_id=adapter_id,
                rank=rank,
                alpha=alpha,
                byte_size=byte_size,
                weights_a=list(weights_a),
                weights_b=list(weights_b),
                last_access=time.time(),
                pinned=pinned,
            )

            self._cache[adapter_id] = record
            self._current_bytes += byte_size
            return record

    async def evict_adapter(self, adapter_id: str) -> bool:
        """Explicitly evicts an adapter from cache."""
        async with self._lock:
            record = self._cache.pop(adapter_id, None)
            if record is not None:
                self._current_bytes -= record.byte_size
                return True
            return False

    async def set_pinned(self, adapter_id: str, pinned: bool) -> bool:
        """Modifies pinning status for an adapter."""
        async with self._lock:
            record = self._cache.get(adapter_id)
            if record is not None:
                record.pinned = pinned
                return True
            return False
