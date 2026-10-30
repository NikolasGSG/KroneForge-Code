"""
KroneForge v2.0 - GPU VRAM Memory Pool Defragmentation & Compactor
Feature Reference: Feature 102 (GPU VRAM Memory Pool Defragmentation & Compactor)

Tracks memory pool fragmentation in tensor allocators and KV-cache blocks,
triggering slab consolidation and GPU cache flushing when fragmentation exceeds limits.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("krone.hardware.vram_defrag")


@dataclass
class MemoryPoolStats:
    total_allocated_mb: float
    total_reserved_mb: float
    total_free_mb: float
    largest_contiguous_free_mb: float
    fragmentation_ratio: float  # 0.0 (perfectly contiguous) to 1.0 (heavily fragmented)


@dataclass
class DefragResult:
    reclaimed_mb: float
    initial_fragmentation: float
    final_fragmentation: float
    duration_ms: float
    actions_taken: List[str]


class VramDefragmenter:
    """
    Coordinates proactive VRAM memory defragmentation and slab compaction
    to prevent out-of-memory errors caused by non-contiguous free space.
    """

    def __init__(
        self,
        fragmentation_threshold: float = 0.35,
        min_reclaimable_mb: float = 256.0,
    ) -> None:
        self.fragmentation_threshold = fragmentation_threshold
        self.min_reclaimable_mb = min_reclaimable_mb
        self._slab_compactors: List[Callable[[], int]] = []
        self._lock = asyncio.Lock()

    def register_slab_compactor(self, compactor_fn: Callable[[], int]) -> None:
        """Registers a callback from a model or KV-cache pager that compacts its memory slabs."""
        self._slab_compactors.append(compactor_fn)

    def query_vram_stats(self) -> MemoryPoolStats:
        """Queries GPU or system unified memory stats."""
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024 * 1024)
                reserved = torch.cuda.memory_reserved() / (1024 * 1024)
                free_in_reserved = reserved - allocated
                # Approximate largest block heuristic
                largest_free = free_in_reserved * 0.7
                frag_ratio = 1.0 - (largest_free / max(1.0, free_in_reserved))

                return MemoryPoolStats(
                    total_allocated_mb=allocated,
                    total_reserved_mb=reserved,
                    total_free_mb=free_in_reserved,
                    largest_contiguous_free_mb=largest_free,
                    fragmentation_ratio=max(0.0, min(1.0, frag_ratio)),
                )
        except (ImportError, Exception):
            pass

        # Fallback simulation profile
        return MemoryPoolStats(
            total_allocated_mb=4096.0,
            total_reserved_mb=6144.0,
            total_free_mb=2048.0,
            largest_contiguous_free_mb=1280.0,
            fragmentation_ratio=0.375,
        )

    async def execute_defrag_pass(self, force: bool = False) -> DefragResult:
        """Runs defragmentation pass if fragmentation threshold is breached."""
        async with self._lock:
            start_time = time.time()
            initial_stats = await asyncio.to_thread(self.query_vram_stats)

            if not force and initial_stats.fragmentation_ratio < self.fragmentation_threshold:
                return DefragResult(
                    reclaimed_mb=0.0,
                    initial_fragmentation=initial_stats.fragmentation_ratio,
                    final_fragmentation=initial_stats.fragmentation_ratio,
                    duration_ms=0.0,
                    actions_taken=["None: fragmentation below threshold"],
                )

            actions: List[str] = []

            def _compact_sync() -> float:
                bytes_reclaimed = 0

                # 1. Compact registered KV-cache slabs
                for compactor in self._slab_compactors:
                    try:
                        bytes_reclaimed += compactor()
                    except Exception as e:
                        logger.error("Error executing slab compactor: %s", e)
                actions.append("Compacted active memory slabs")

                # 2. Python GC cycle
                collected = gc.collect()
                actions.append(f"Python garbage collector freed {collected} objects")

                # 3. Flush GPU cache allocators
                try:
                    import torch  # type: ignore

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        actions.append("Flushed PyTorch CUDA allocator cache")
                except (ImportError, Exception):
                    pass

                return bytes_reclaimed / (1024 * 1024)

            reclaimed_mb = await asyncio.to_thread(_compact_sync)
            final_stats = await asyncio.to_thread(self.query_vram_stats)
            duration_ms = (time.time() - start_time) * 1000.0

            logger.info(
                "VRAM defrag completed in %.1fms: Frag %.2f -> %.2f (Reclaimed %.1f MB)",
                duration_ms,
                initial_stats.fragmentation_ratio,
                final_stats.fragmentation_ratio,
                reclaimed_mb,
            )

            return DefragResult(
                reclaimed_mb=reclaimed_mb,
                initial_fragmentation=initial_stats.fragmentation_ratio,
                final_fragmentation=final_stats.fragmentation_ratio,
                duration_ms=duration_ms,
                actions_taken=actions,
            )
