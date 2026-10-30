"""FlashDecoding Split-K Engine for Long-Context LLM Generation.

During autoregressive generation (query length = 1), standard attention underutilizes GPU SMs.
Split-K parallelizes the Key/Value sequence dimension into multiple concurrent partition tasks,
computing partial logsumexp statistics and performing a numerically stable logsumexp reduction.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class SplitKAttentionConfig:
    """Configuration for Split-K FlashDecoding execution."""

    num_splits: int = 4
    head_dim: int = 128
    softmax_scale: float = 1.0 / math.sqrt(128)
    is_causal: bool = True


@dataclass(frozen=True)
class PartialAttentionTile:
    """Intermediate reduction state from a single sequence split."""

    split_index: int
    row_max: float
    sum_exp: float
    partial_output: Tuple[float, ...]


class FlashDecodingSplitKEngine:
    """Autonomous Split-K parallelization engine for single-query attention decoding."""

    def __init__(self, config: SplitKAttentionConfig) -> None:
        self.config = config

    @staticmethod
    def _compute_split_worker(
        query: Sequence[float],
        keys: Sequence[float],
        values: Sequence[float],
        split_idx: int,
        k_start: int,
        k_end: int,
        head_dim: int,
        scale: float,
    ) -> PartialAttentionTile:
        """Evaluates attention over a slice of the KV sequence [k_start, k_end)."""
        num_keys = k_end - k_start
        if num_keys <= 0:
            return PartialAttentionTile(
                split_index=split_idx,
                row_max=float("-inf"),
                sum_exp=0.0,
                partial_output=tuple([0.0] * head_dim),
            )

        # 1. Compute dot products: S_j = Q . K_j * scale
        scores: List[float] = [0.0] * num_keys
        local_max = float("-inf")

        for j in range(num_keys):
            k_offset = (k_start + j) * head_dim
            dot = 0.0
            for d in range(head_dim):
                dot += query[d] * keys[k_offset + d]
            s = dot * scale
            scores[j] = s
            if s > local_max:
                local_max = s

        # 2. Exponentiate and accumulate V
        sum_exp = 0.0
        acc = [0.0] * head_dim

        for j in range(num_keys):
            p = math.exp(scores[j] - local_max)
            sum_exp += p
            v_offset = (k_start + j) * head_dim
            for d in range(head_dim):
                acc[d] += p * values[v_offset + d]

        return PartialAttentionTile(
            split_index=split_idx,
            row_max=local_max,
            sum_exp=sum_exp,
            partial_output=tuple(acc),
        )

    @staticmethod
    def _reduce_partials(
        partials: Sequence[PartialAttentionTile],
        head_dim: int,
    ) -> List[float]:
        """Numerically stable reduction over partial logsumexp and accumulator tiles."""
        valid_partials = [p for p in partials if not math.isinf(p.row_max) and p.sum_exp > 0.0]
        if not valid_partials:
            return [0.0] * head_dim

        # Global maximum across all splits
        global_max = max(p.row_max for p in valid_partials)

        total_sum_exp = 0.0
        global_acc = [0.0] * head_dim

        for p in valid_partials:
            # Rescaling factor: alpha = exp(local_max - global_max)
            alpha = math.exp(p.row_max - global_max)
            scaled_sum = p.sum_exp * alpha
            total_sum_exp += scaled_sum

            for d in range(head_dim):
                global_acc[d] += p.partial_output[d] * alpha

        inv_sum = 1.0 / total_sum_exp if total_sum_exp > 0.0 else 0.0
        return [val * inv_sum for val in global_acc]

    async def compute_decoding_attention(
        self,
        query: Sequence[float],
        keys: Sequence[float],
        values: Sequence[float],
        seq_len_kv: int,
    ) -> List[float]:
        """Asynchronously dispatches Split-K attention tasks and reduces results."""
        head_dim = self.config.head_dim
        num_splits = min(self.config.num_splits, max(1, seq_len_kv))
        split_size = (seq_len_kv + num_splits - 1) // num_splits

        tasks: List[asyncio.Task[PartialAttentionTile]] = []

        for s in range(num_splits):
            k_start = s * split_size
            k_end = min(k_start + split_size, seq_len_kv)

            task = asyncio.create_task(
                asyncio.to_thread(
                    self._compute_split_worker,
                    query,
                    keys,
                    values,
                    s,
                    k_start,
                    k_end,
                    head_dim,
                    self.config.softmax_scale,
                )
            )
            tasks.append(task)

        partial_tiles = await asyncio.gather(*tasks)

        # Final reduction offloaded to thread
        return await asyncio.to_thread(self._reduce_partials, partial_tiles, head_dim)
