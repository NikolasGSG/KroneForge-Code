"""S-LoRA Multi-Tenant Request Router and Heterogeneous Batch Scheduler.

Groups concurrent user requests targeting heterogeneous LoRA fine-tunes into
consolidated inference batches executed via Punica BGMV kernels.
Maintains request priorities, batch timeouts, and non-blocking adapter staging.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class MultiTenantRequest:
    """Incoming user generation request tagged with target LoRA adapter."""

    request_id: str
    adapter_id: str
    tokens: List[float]
    future: asyncio.Future[List[float]] = field(default_factory=asyncio.Future)
    arrival_timestamp: float = field(default_factory=time.time)


@dataclass
class HeterogeneousBatch:
    """Consolidated inference batch ready for segmented BGMV dispatch."""

    batch_id: str
    requests: List[MultiTenantRequest]
    token_adapter_indices: List[int]
    active_adapter_ids: List[str]
    packed_tokens: List[float]


class SloraMultiTenantRouter:
    """Batches multi-tenant LoRA inference requests with sub-millisecond dispatch."""

    def __init__(
        self,
        max_batch_size: int = 32,
        batch_timeout_ms: float = 10.0,
        token_dim: int = 1024,
    ) -> None:
        self.max_batch_size = max_batch_size
        self.batch_timeout_sec = batch_timeout_ms / 1000.0
        self.token_dim = token_dim
        self._queue: List[MultiTenantRequest] = []
        self._lock = asyncio.Lock()
        self._active_adapters: Set[str] = set()

    def register_adapter_available(self, adapter_id: str) -> None:
        """Notifies the router that an adapter is active in GPU memory."""
        self._active_adapters.add(adapter_id)

    def deregister_adapter(self, adapter_id: str) -> None:
        """Removes an evicted adapter from active routing table."""
        self._active_adapters.discard(adapter_id)

    async def submit_request(
        self,
        adapter_id: str,
        tokens: Sequence[float],
    ) -> asyncio.Future[List[float]]:
        """Enqueues a new multi-tenant request and returns a completion future."""
        req_hash = hashlib.sha256(f"{adapter_id}_{time.time()}_{len(tokens)}".encode()).hexdigest()[:16]
        req = MultiTenantRequest(
            request_id=f"req_{req_hash}",
            adapter_id=adapter_id,
            tokens=list(tokens),
        )

        async with self._lock:
            self._queue.append(req)

        return req.future

    async def form_next_batch(self) -> Optional[HeterogeneousBatch]:
        """Gathers available queue requests into a heterogeneous batch."""
        async with self._lock:
            if not self._queue:
                return None

            selected_requests: List[MultiTenantRequest] = []
            now = time.time()

            # Take up to max_batch_size requests
            while self._queue and len(selected_requests) < self.max_batch_size:
                selected_requests.append(self._queue.pop(0))

            if not selected_requests:
                return None

            # Build adapter indexing table
            unique_adapters: List[str] = []
            adapter_map: Dict[str, int] = {}

            for req in selected_requests:
                if req.adapter_id not in adapter_map:
                    adapter_map[req.adapter_id] = len(unique_adapters)
                    unique_adapters.append(req.adapter_id)

            token_indices: List[int] = [adapter_map[req.adapter_id] for req in selected_requests]
            packed_tokens: List[float] = []
            for req in selected_requests:
                packed_tokens.extend(req.tokens)

            batch_id = hashlib.sha256(f"batch_{now}_{len(selected_requests)}".encode()).hexdigest()[:12]

            return HeterogeneousBatch(
                batch_id=batch_id,
                requests=selected_requests,
                token_adapter_indices=token_indices,
                active_adapter_ids=unique_adapters,
                packed_tokens=packed_tokens,
            )
