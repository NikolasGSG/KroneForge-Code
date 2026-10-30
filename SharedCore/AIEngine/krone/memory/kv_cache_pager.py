import os
import time
import shutil
import asyncio
import logging
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

logger = logging.getLogger("KVCachePager")

class CachePageLocation(Enum):
    VRAM = "vram"
    NVME_DISK = "nvme_disk"
    EVICTED = "evicted"

@dataclass
class PageDescriptor:
    session_id: str
    page_id: int
    location: CachePageLocation
    disk_filepath: Optional[str]
    size_bytes: int
    last_accessed: float
    is_pinned: bool = False

class KVCacheDiskPager:
    """
    KroneForge v2.0 Context KV-Cache Disk Paging System (Feature 7).
    Monitors active VRAM utilization and streams least-recently-used (LRU)
    inactive session KV-caches to NVMe scratch disks when utilization exceeds 92%,
    reclaiming VRAM for in-flight speculative and continuous batching operations.
    """

    def __init__(
        self,
        vram_threshold_pct: float = 92.0,
        scratch_dir: Optional[str] = None,
        session_ttl_sec: float = 3600.0
    ):
        self.vram_threshold_pct = vram_threshold_pct
        self.session_ttl_sec = session_ttl_sec

        temp_base = os.environ.get("TEMP", os.environ.get("TMP", "/tmp"))
        self.scratch_dir = scratch_dir or os.path.join(temp_base, "krone_kv_pager")
        os.makedirs(self.scratch_dir, exist_ok=True)

        self._pages: Dict[str, Dict[int, PageDescriptor]] = {} # session_id -> {page_id -> descriptor}
        self._in_memory_buffers: Dict[str, Dict[int, bytes]] = {}
        self._lock = asyncio.Lock()
        self._stats = {
            "paged_out_bytes": 0,
            "paged_in_bytes": 0,
            "total_page_outs": 0,
            "total_page_ins": 0
        }

    async def register_page(
        self,
        session_id: str,
        page_id: int,
        data: bytes,
        is_pinned: bool = False
    ):
        """Registers a newly allocated KV cache page into in-memory management."""
        async with self._lock:
            if session_id not in self._pages:
                self._pages[session_id] = {}
                self._in_memory_buffers[session_id] = {}

            descriptor = PageDescriptor(
                session_id=session_id,
                page_id=page_id,
                location=CachePageLocation.VRAM,
                disk_filepath=None,
                size_bytes=len(data),
                last_accessed=time.time(),
                is_pinned=is_pinned
            )
            self._pages[session_id][page_id] = descriptor
            self._in_memory_buffers[session_id][page_id] = data

    async def touch(self, session_id: str):
        """Refreshes session access timestamp to protect from LRU eviction."""
        async with self._lock:
            now = time.time()
            if session_id in self._pages:
                for descriptor in self._pages[session_id].values():
                    descriptor.last_accessed = now

    async def check_and_page_out(self, current_vram_pct: float) -> int:
        """
        Evaluates current VRAM utilization. If > threshold (92%), identifies LRU sessions
        and offloads their cache pages to fast NVMe storage asynchronously.
        Returns total bytes paged out to disk.
        """
        if current_vram_pct < self.vram_threshold_pct:
            return 0

        async with self._lock:
            # Rank sessions by oldest last_accessed timestamp (excluding pinned)
            candidates = []
            for s_id, pages in self._pages.items():
                if any(p.is_pinned for p in pages.values()):
                    continue
                # Only sessions currently holding in-memory pages
                if any(p.location == CachePageLocation.VRAM for p in pages.values()):
                    max_accessed = max((p.last_accessed for p in pages.values()), default=0)
                    candidates.append((max_accessed, s_id))

            candidates.sort(key=lambda x: x[0])
            total_evicted_bytes = 0

            for _, s_id in candidates:
                pages = self._pages[s_id]
                session_dir = os.path.join(self.scratch_dir, s_id)
                os.makedirs(session_dir, exist_ok=True)

                for page_id, desc in list(pages.items()):
                    if desc.location == CachePageLocation.VRAM:
                        data = self._in_memory_buffers[s_id].pop(page_id, None)
                        if data is not None:
                            disk_path = os.path.join(session_dir, f"page_{page_id}.bin")
                            # Async non-blocking file write
                            await asyncio.to_thread(self._write_file, disk_path, data)

                            desc.location = CachePageLocation.NVME_DISK
                            desc.disk_filepath = disk_path
                            total_evicted_bytes += desc.size_bytes
                            self._stats["paged_out_bytes"] += desc.size_bytes
                            self._stats["total_page_outs"] += 1

                logger.info(
                    f"VRAM pressure ({current_vram_pct:.1f}% >= {self.vram_threshold_pct}%): "
                    f"Paged out session '{s_id}' ({total_evicted_bytes / (1024**2):.2f} MB) to NVMe"
                )
                break # Evict one session batch per check to re-evaluate pressure

            return total_evicted_bytes

    async def page_in(self, session_id: str) -> Dict[int, bytes]:
        """
        Restores on-disk KV cache pages back into memory when an inactive session resumes.
        """
        async with self._lock:
            if session_id not in self._pages:
                return {}

            restored = {}
            pages = self._pages[session_id]

            for page_id, desc in pages.items():
                if desc.location == CachePageLocation.NVME_DISK and desc.disk_filepath:
                    if os.path.exists(desc.disk_filepath):
                        data = await asyncio.to_thread(self._read_file, desc.disk_filepath)
                        restored[page_id] = data
                        self._in_memory_buffers[session_id][page_id] = data
                        desc.location = CachePageLocation.VRAM
                        desc.last_accessed = time.time()
                        self._stats["paged_in_bytes"] += len(data)
                        self._stats["total_page_ins"] += 1

                        # Clean up scratch file
                        try:
                            os.remove(desc.disk_filepath)
                        except OSError:
                            pass
                        desc.disk_filepath = None
                elif desc.location == CachePageLocation.VRAM:
                    restored[page_id] = self._in_memory_buffers[session_id].get(page_id, b"")
                    desc.last_accessed = time.time()

            return restored

    async def purge_session(self, session_id: str):
        """Purges session from memory and deletes NVMe scratch data."""
        async with self._lock:
            self._in_memory_buffers.pop(session_id, None)
            self._pages.pop(session_id, None)
            session_dir = os.path.join(self.scratch_dir, session_id)
            if os.path.exists(session_dir):
                await asyncio.to_thread(shutil.rmtree, session_dir, True)

    def _write_file(self, path: str, data: bytes):
        with open(path, "wb") as f:
            f.write(data)

    def _read_file(self, path: str) -> bytes:
        with open(path, "rb") as f:
            return f.read()

    def get_stats(self) -> Dict[str, Any]:
        """Returns KV cache paging metrics."""
        return {
            **self._stats,
            "active_sessions": len(self._pages),
            "scratch_directory": self.scratch_dir
        }
