"""
Heavy-Hitter Oracle (H2O) KV-Cache Sparse Retention and Dynamic Eviction Filter.

Implements the H2O sparse attention memory retention algorithm for long-context
transformer inference. Dynamically partitions the key-value cache into:
  1. Heavy-Hitters (tokens with high cumulative historical attention mass)
  2. Recent Window (local recency buffer for adjacent syntactic dependencies)
Evicts non-critical intermediate tokens to constrain KV memory usage while preserving
generation perplexity and retrieval fidelity.
"""

from __future__ import annotations

import heapq
import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("krone.models.kv_sparse_retrieval")


class RetentionStrategy(str, Enum):
    """Eviction heuristics for sparse KV cache management."""
    H2O_HEAVY_HITTERS = "h2o_heavy_hitters"
    LOCAL_RECENCY_ONLY = "local_recency_only"
    HYBRID_BALANCED = "hybrid_balanced"


@dataclass
class TokenAttentionState:
    """Historical attention footprint of an individual cached token position."""
    token_index: int
    cumulative_attention_score: float = 0.0
    access_count: int = 0
    last_accessed_step: int = 0
    is_pinned_prefix: bool = False

    def update_attention(self, step: int, score: float) -> None:
        """Accumulates an observed attention weight at a decoding step."""
        self.cumulative_attention_score += score
        self.access_count += 1
        self.last_accessed_step = step


@dataclass(frozen=True)
class EvictionPlan:
    """Specifies which KV cache token indices to retain and which to evict."""
    layer_idx: int
    head_idx: int
    total_tokens_before: int
    retained_indices: List[int]
    evicted_indices: List[int]
    compression_ratio: float
    heavy_hitter_count: int
    recent_window_count: int


@dataclass
class SparseCacheMetrics:
    """Aggregated memory savings and eviction telemetry."""
    total_tokens_processed: int = 0
    total_tokens_evicted: int = 0
    total_tokens_retained: int = 0
    eviction_cycles_executed: int = 0
    average_compression_ratio: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_tokens_processed": self.total_tokens_processed,
            "total_tokens_evicted": self.total_tokens_evicted,
            "total_tokens_retained": self.total_tokens_retained,
            "eviction_cycles_executed": self.eviction_cycles_executed,
            "average_compression_ratio": round(self.average_compression_ratio, 4),
        }


class H2OKVCacheFilter:
    """
    Thread-safe Heavy-Hitter Oracle KV-cache manager.
    
    Operates per layer and attention head or across grouped query attention (GQA) groups.
    Monitors accumulated attention scores across auto-regressive generation steps.
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        max_cache_budget: int = 2048,
        recent_window_size: int = 256,
        pinned_prefix_length: int = 32,
        strategy: RetentionStrategy = RetentionStrategy.H2O_HEAVY_HITTERS,
        decay_factor: float = 0.995,
    ) -> None:
        self.num_layers = max(1, int(num_layers))
        self.num_heads = max(1, int(num_heads))
        self.max_cache_budget = max(64, int(max_cache_budget))
        self.recent_window_size = min(max_cache_budget // 2, max(16, int(recent_window_size)))
        self.pinned_prefix_length = max(0, int(pinned_prefix_length))
        self.strategy = strategy
        self.decay_factor = min(1.0, max(0.5, float(decay_factor)))
        
        self._lock = threading.RLock()
        self._current_step = 0

        # State storage: [layer_idx][head_idx][token_idx] -> TokenAttentionState
        self._token_states: Dict[Tuple[int, int], Dict[int, TokenAttentionState]] = {
            (l, h): {} for l in range(self.num_layers) for h in range(self.num_heads)
        }
        
        self._metrics = SparseCacheMetrics()

    @property
    def heavy_hitter_budget(self) -> int:
        """Remaining capacity allocated specifically for high-frequency heavy hitters."""
        return max(8, self.max_cache_budget - self.recent_window_size - self.pinned_prefix_length)

    def register_new_tokens(self, num_tokens: int, is_prefix: bool = False) -> None:
        """Registers newly appended token positions across all layers and heads."""
        with self._lock:
            start_idx = self._current_step
            end_idx = start_idx + num_tokens

            for l in range(self.num_layers):
                for h in range(self.num_heads):
                    head_dict = self._token_states[(l, h)]
                    for idx in range(start_idx, end_idx):
                        is_pinned = is_prefix or (idx < self.pinned_prefix_length)
                        head_dict[idx] = TokenAttentionState(
                            token_index=idx,
                            cumulative_attention_score=1.0 if is_pinned else 0.0,
                            is_pinned_prefix=is_pinned,
                        )

            self._current_step = end_idx

    def record_attention_step(
        self,
        layer_idx: int,
        head_idx: int,
        attention_weights: Sequence[float],
        token_indices: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Updates attention accumulation for a single decoding step.
        Applies exponential temporal decay to historical scores to privilege recent relevance.
        """
        with self._lock:
            if (layer_idx, head_idx) not in self._token_states:
                return

            head_dict = self._token_states[(layer_idx, head_idx)]
            
            # Apply decay factor to keep historical weights scaled
            if self.decay_factor < 1.0:
                for state in head_dict.values():
                    if not state.is_pinned_prefix:
                        state.cumulative_attention_score *= self.decay_factor

            # Accumulate current step weights
            if token_indices is not None:
                for idx, weight in zip(token_indices, attention_weights):
                    if idx in head_dict:
                        head_dict[idx].update_attention(self._current_step, float(weight))
            else:
                sorted_keys = sorted(head_dict.keys())
                for idx, weight in zip(sorted_keys[-len(attention_weights):], attention_weights):
                    head_dict[idx].update_attention(self._current_step, float(weight))

    def evaluate_eviction(
        self,
        layer_idx: int,
        head_idx: int,
        apply_eviction: bool = True,
    ) -> EvictionPlan:
        """
        Computes the H2O retention plan for a given layer and attention head.
        If cache size <= max_cache_budget, preserves all tokens.
        Otherwise, separates tokens into:
          - Pinned prompt prefix (always retained)
          - Sliding local recency window (always retained)
          - Heavy Hitters (top-K highest cumulative attention from remainder)
          - Evicted tokens (discarded to reclaim KV memory)
        """
        with self._lock:
            head_dict = self._token_states.get((layer_idx, head_idx), {})
            total_tokens = len(head_dict)

            if total_tokens <= self.max_cache_budget:
                return EvictionPlan(
                    layer_idx=layer_idx,
                    head_idx=head_idx,
                    total_tokens_before=total_tokens,
                    retained_indices=sorted(head_dict.keys()),
                    evicted_indices=[],
                    compression_ratio=1.0,
                    heavy_hitter_count=0,
                    recent_window_count=total_tokens,
                )

            all_indices = sorted(head_dict.keys())
            
            # 1. Pinned Prefix tokens
            pinned_indices: Set[int] = {
                idx for idx, state in head_dict.items() if state.is_pinned_prefix
            }

            # 2. Local Recency Window (the newest tokens)
            recency_slice = set(all_indices[-self.recent_window_size:])

            # Candidate pool for Heavy-Hitter selection (tokens neither in prefix nor recent window)
            candidate_indices = [
                idx for idx in all_indices if idx not in pinned_indices and idx not in recency_slice
            ]

            # 3. Select Heavy Hitters by accumulated attention weight
            hh_budget = self.heavy_hitter_budget
            if len(candidate_indices) > hh_budget:
                # Rank candidates by cumulative attention
                top_candidates = heapq.nlargest(
                    hh_budget,
                    candidate_indices,
                    key=lambda i: head_dict[i].cumulative_attention_score,
                )
                retained_hh = set(top_candidates)
            else:
                retained_hh = set(candidate_indices)

            # Combined retained indices
            final_retained_set = pinned_indices | recency_slice | retained_hh
            retained_sorted = sorted(final_retained_set)
            evicted_sorted = sorted(set(all_indices) - final_retained_set)

            # Apply mutation to internal dictionary if requested
            if apply_eviction:
                for evicted_idx in evicted_sorted:
                    head_dict.pop(evicted_idx, None)

                # Update global metrics
                self._metrics.total_tokens_processed += total_tokens
                self._metrics.total_tokens_evicted += len(evicted_sorted)
                self._metrics.total_tokens_retained += len(retained_sorted)
                self._metrics.eviction_cycles_executed += 1
                
                ratio = len(retained_sorted) / max(1, total_tokens)
                cycles = self._metrics.eviction_cycles_executed
                self._metrics.average_compression_ratio = (
                    (self._metrics.average_compression_ratio * (cycles - 1) + ratio) / cycles
                )

            return EvictionPlan(
                layer_idx=layer_idx,
                head_idx=head_idx,
                total_tokens_before=total_tokens,
                retained_indices=retained_sorted,
                evicted_indices=evicted_sorted,
                compression_ratio=len(retained_sorted) / max(1, total_tokens),
                heavy_hitter_count=len(retained_hh),
                recent_window_count=len(recency_slice),
            )

    def prune_entire_layer(self, layer_idx: int) -> List[EvictionPlan]:
        """Runs H2O sparse eviction across all attention heads of a specific transformer layer."""
        with self._lock:
            plans = []
            for h in range(self.num_heads):
                plan = self.evaluate_eviction(layer_idx, h, apply_eviction=True)
                plans.append(plan)
            return plans

    def prune_all_layers(self) -> List[EvictionPlan]:
        """Runs pruning cycle across all model layers and heads."""
        with self._lock:
            all_plans = []
            for l in range(self.num_layers):
                all_plans.extend(self.prune_entire_layer(l))
            return all_plans

    def reset(self) -> None:
        """Clears all attention statistics and state buffers."""
        with self._lock:
            for d in self._token_states.values():
                d.clear()
            self._current_step = 0
            self._metrics = SparseCacheMetrics()

    def get_status(self) -> Dict[str, Any]:
        """Returns diagnostic health and telemetry stats."""
        with self._lock:
            total_active_entries = sum(len(d) for d in self._token_states.values())
            return {
                "num_layers": self.num_layers,
                "num_heads": self.num_heads,
                "max_cache_budget": self.max_cache_budget,
                "recent_window_size": self.recent_window_size,
                "pinned_prefix_length": self.pinned_prefix_length,
                "total_tracked_token_entries": total_active_entries,
                "current_step": self._current_step,
                "metrics": self._metrics.to_dict(),
            }
