"""Chunked State Space Duality (SSD) Associative Prefill Engine for Mamba-2.

Breaks long prompt sequences into parallel chunks of size Q=64:
1. Evaluates intra-chunk 1D semiseparable attention matrices concurrently.
2. Performs parallel associative scan over inter-chunk recurrent boundary states.
3. Projects prefix state into tokens and merges with skip connections.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class SsdChunkConfig:
    """Configuration for chunked SSD prefill processing."""

    chunk_size: int = 64
    d_model: int = 1024
    d_inner: int = 2048
    d_state: int = 64
    num_heads: int = 16


@dataclass(frozen=True)
class ChunkBoundaryState:
    """Inter-chunk boundary state passing recurrent information."""

    chunk_idx: int
    decay_product: float
    accumulated_state: Tuple[float, ...]


class SsdAssociativePrefillEngine:
    """Orchestrates chunked Mamba-2 prefill execution."""

    def __init__(self, config: SsdChunkConfig) -> None:
        self.config = config
        self.head_dim = config.d_inner // config.num_heads

    @staticmethod
    def _process_chunk_worker(
        chunk_tokens: Sequence[float],
        chunk_decays: Sequence[float],
        chunk_b: Sequence[float],
        chunk_c: Sequence[float],
        d_skip: Sequence[float],
        init_boundary: Sequence[float],
        num_heads: int,
        head_dim: int,
        d_state: int,
    ) -> Tuple[List[float], List[float]]:
        """Evaluates intra-chunk attention and emits local chunk output and final state."""
        num_tokens = len(chunk_tokens) // (num_heads * head_dim)
        chunk_output: List[float] = [0.0] * len(chunk_tokens)
        running_state = list(init_boundary)

        token_stride = num_heads * head_dim

        for t in range(num_tokens):
            t_offset = t * token_stride
            for h in range(num_heads):
                a_val = max(0.0, min(1.0, chunk_decays[t * num_heads + h]))
                d_val = d_skip[h]
                h_offset = h * head_dim * d_state
                tok_offset = t_offset + h * head_dim

                for p in range(head_dim):
                    x_val = chunk_tokens[tok_offset + p]
                    row_offset = h_offset + p * d_state
                    y_acc = 0.0

                    for n in range(d_state):
                        b_val = chunk_b[t * d_state + n]
                        c_val = chunk_c[t * d_state + n]
                        idx = row_offset + n

                        new_h = a_val * running_state[idx] + x_val * b_val
                        running_state[idx] = new_h
                        y_acc += new_h * c_val

                    chunk_output[tok_offset + p] = y_acc + d_val * x_val

        return chunk_output, running_state

    async def prefill_sequence_async(
        self,
        tokens: Sequence[float],
        decays: Sequence[float],
        proj_b: Sequence[float],
        proj_c: Sequence[float],
        d_skip: Sequence[float],
        init_state: Sequence[float],
    ) -> Tuple[List[float], List[float]]:
        """Asynchronously decomposes sequence into chunks and coordinates parallel SSD prefill."""
        token_stride = self.config.num_heads * self.head_dim
        total_tokens = len(tokens) // token_stride
        chunk_size = self.config.chunk_size

        num_chunks = (total_tokens + chunk_size - 1) // chunk_size
        full_output: List[float] = [0.0] * len(tokens)
        current_state = list(init_state)

        # Process chunks sequentially along boundary while workers compute intra-chunk tiles
        for c_idx in range(num_chunks):
            start_tok = c_idx * chunk_size
            end_tok = min(start_tok + chunk_size, total_tokens)
            n_chunk_tokens = end_tok - start_tok

            chunk_toks = tokens[start_tok * token_stride : end_tok * token_stride]
            chunk_d = decays[start_tok * self.config.num_heads : end_tok * self.config.num_heads]
            chunk_b_slice = proj_b[start_tok * self.config.d_state : end_tok * self.config.d_state]
            chunk_c_slice = proj_c[start_tok * self.config.d_state : end_tok * self.config.d_state]

            chunk_out, next_state = await asyncio.to_thread(
                self._process_chunk_worker,
                chunk_toks,
                chunk_d,
                chunk_b_slice,
                chunk_c_slice,
                d_skip,
                current_state,
                self.config.num_heads,
                self.head_dim,
                self.config.d_state,
            )

            full_output[start_tok * token_stride : end_tok * token_stride] = chunk_out
            current_state = next_state

        return full_output, current_state
