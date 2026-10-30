"""Hybrid KV & Recurrent SSM State Cache Manager for KroneForge v3.0.

Provides unified memory orchestration for hybrid architectures (e.g., Jamba / Krone-Hybrid-v3)
combining constant-size Mamba-2 recurrent states with paged FlashAttention-3 KV-caches.
Eliminates memory leakage across concurrent generation streams and ensures atomic cleanup.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class SequenceHybridState:
    """Consolidated state tracking for a single hybrid inference session."""

    sequence_id: str
    num_mamba_layers: int
    num_attention_layers: int
    # SSM recurrent states: layer_index -> flattened state [num_heads * head_dim * d_state]
    mamba_states: Dict[int, List[float]] = field(default_factory=dict)
    # Paged KV page IDs: layer_index -> list of physical page IDs
    kv_page_mappings: Dict[int, List[int]] = field(default_factory=dict)
    token_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)


class HybridKvRecurrentCache:
    """Unified coordinator for dual-mode SSM recurrence and Attention KV cache memory."""

    def __init__(
        self,
        num_mamba_layers: int = 24,
        num_attention_layers: int = 8,
        num_heads: int = 16,
        head_dim: int = 64,
        d_state: int = 64,
    ) -> None:
        self.num_mamba_layers = num_mamba_layers
        self.num_attention_layers = num_attention_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.d_state = d_state
        self.ssm_elements_per_layer = num_heads * head_dim * d_state

        self._sequences: Dict[str, SequenceHybridState] = {}
        self._lock = asyncio.Lock()

    async def initialize_sequence(self, sequence_id: str) -> SequenceHybridState:
        """Allocates zeroed SSM states and empty KV mappings for a new request."""
        async with self._lock:
            if sequence_id in self._sequences:
                return self._sequences[sequence_id]

            state = SequenceHybridState(
                sequence_id=sequence_id,
                num_mamba_layers=self.num_mamba_layers,
                num_attention_layers=self.num_attention_layers,
            )

            # Pre-populate Mamba recurrent states
            for layer_idx in range(self.num_mamba_layers):
                state.mamba_states[layer_idx] = [0.0] * self.ssm_elements_per_layer

            # Initialize empty attention page lists
            for layer_idx in range(self.num_attention_layers):
                state.kv_page_mappings[layer_idx] = []

            self._sequences[sequence_id] = state
            return state

    async def get_mamba_layer_state(
        self,
        sequence_id: str,
        layer_idx: int,
    ) -> List[float]:
        """Retrieves recurrent SSM state buffer for a specific layer."""
        async with self._lock:
            seq = self._sequences.get(sequence_id)
            if seq is None:
                raise KeyError(f"Sequence {sequence_id} not initialized in cache")
            if layer_idx not in seq.mamba_states:
                raise IndexError(f"Mamba layer {layer_idx} out of range")

            seq.last_accessed = time.time()
            return seq.mamba_states[layer_idx]

    async def update_mamba_layer_state(
        self,
        sequence_id: str,
        layer_idx: int,
        new_state: List[float],
    ) -> None:
        """Updates the recurrent SSM buffer following an autoregressive step."""
        async with self._lock:
            seq = self._sequences.get(sequence_id)
            if seq is None:
                raise KeyError(f"Sequence {sequence_id} not found in cache")
            if len(new_state) != self.ssm_elements_per_layer:
                raise ValueError(
                    f"State length {len(new_state)} != expected {self.ssm_elements_per_layer}"
                )

            seq.mamba_states[layer_idx] = new_state
            seq.last_accessed = time.time()

    async def attach_kv_page(
        self,
        sequence_id: str,
        attention_layer_idx: int,
        physical_page_id: int,
    ) -> None:
        """Associates an allocated KV-cache page with an attention layer."""
        async with self._lock:
            seq = self._sequences.get(sequence_id)
            if seq is None:
                raise KeyError(f"Sequence {sequence_id} not found")

            if attention_layer_idx not in seq.kv_page_mappings:
                seq.kv_page_mappings[attention_layer_idx] = []

            seq.kv_page_mappings[attention_layer_idx].append(physical_page_id)
            seq.last_accessed = time.time()

    async def release_sequence(self, sequence_id: str) -> Optional[List[int]]:
        """Deletes a sequence and returns all attached physical KV page IDs for deallocation."""
        async with self._lock:
            seq = self._sequences.pop(sequence_id, None)
            if seq is None:
                return None

            all_released_pages: List[int] = []
            for page_list in seq.kv_page_mappings.values():
                all_released_pages.extend(page_list)

            return all_released_pages

    def memory_footprint_summary(self) -> Dict[str, float]:
        """Calculates total memory occupied by SSM recurrent states vs Attention KV caches."""
        total_ssm_bytes = 0
        total_kv_pages = 0

        for seq in self._sequences.values():
            total_ssm_bytes += len(seq.mamba_states) * self.ssm_elements_per_layer * 4
            for pages in seq.kv_page_mappings.values():
                total_kv_pages += len(pages)

        return {
            "active_sequences": float(len(self._sequences)),
            "total_ssm_memory_mb": total_ssm_bytes / (1024.0 * 1024.0),
            "total_kv_pages_held": float(total_kv_pages),
        }
