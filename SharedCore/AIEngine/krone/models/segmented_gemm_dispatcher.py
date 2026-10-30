"""Segmented GEMM Dispatcher interfacing with Punica BGMV for S-LoRA.

Coordinates heterogeneous batched matrix-vector multiplications for multi-tenant serving.
Interleaves base model linear projections with request-specific LoRA down-up projections:
y_i = W_0 x_i + (alpha_i / r_i) * B_i (A_i x_i)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from krone.models.adapter_vram_cache import AdapterCacheRecord, AdapterVramCache
from krone.models.slora_multi_tenant_router import HeterogeneousBatch


@dataclass(frozen=True)
class SegmentedGemmConfig:
    """Dimensions and configuration for segmented GEMM."""

    d_in: int = 1024
    d_out: int = 1024


class SegmentedGemmDispatcher:
    """Dispatches heterogeneous LoRA segmented forward passes."""

    def __init__(
        self,
        config: SegmentedGemmConfig,
        cache: AdapterVramCache,
    ) -> None:
        self.config = config
        self.cache = cache

    @staticmethod
    def _execute_bgmv_worker(
        packed_tokens: Sequence[float],
        token_indices: Sequence[int],
        adapter_records: Sequence[AdapterCacheRecord],
        d_in: int,
        d_out: int,
    ) -> List[float]:
        """Evaluates segmented LoRA projections per token in batch."""
        batch_size = len(token_indices)
        output = [0.0] * (batch_size * d_out)

        for i in range(batch_size):
            adapter_idx = token_indices[i]
            adapter = adapter_records[adapter_idx]
            r = adapter.rank
            scale = adapter.alpha / float(r) if r > 0 else 1.0

            x_offset = i * d_in
            x_slice = packed_tokens[x_offset : x_offset + d_in]
            y_offset = i * d_out

            # 1. Down-projection: z = A * x: [r, d_in] * [d_in] -> [r]
            z = [0.0] * r
            for row in range(r):
                row_off = row * d_in
                dot_val = 0.0
                for col in range(d_in):
                    dot_val += adapter.weights_a[row_off + col] * x_slice[col]
                z[row] = dot_val

            # 2. Up-projection: y = scale * B * z: [d_out, r] * [r] -> [d_out]
            for row in range(d_out):
                row_off = row * r
                dot_val = 0.0
                for col in range(r):
                    dot_val += adapter.weights_b[row_off + col] * z[col]
                output[y_offset + row] = dot_val * scale

        return output

    async def dispatch_batch_async(
        self,
        batch: HeterogeneousBatch,
    ) -> List[List[float]]:
        """Asynchronously dispatches a heterogeneous batch and resolves individual request futures."""
        # Retrieve adapter records from cache
        adapter_records: List[AdapterCacheRecord] = []
        for ad_id in batch.active_adapter_ids:
            record = await self.cache.get_adapter(ad_id)
            if record is None:
                raise KeyError(f"Adapter {ad_id} not loaded in VRAM cache")
            adapter_records.append(record)

        # Offload segmented GEMM to worker thread
        flat_results = await asyncio.to_thread(
            self._execute_bgmv_worker,
            batch.packed_tokens,
            batch.token_adapter_indices,
            adapter_records,
            self.config.d_in,
            self.config.d_out,
        )

        # Unpack results and fulfill request futures
        per_request_results: List[List[float]] = []
        for i, req in enumerate(batch.requests):
            y_start = i * self.config.d_out
            req_y = flat_results[y_start : y_start + self.config.d_out]
            per_request_results.append(req_y)
            if not req.future.done():
                req.future.set_result(req_y)

        return per_request_results
