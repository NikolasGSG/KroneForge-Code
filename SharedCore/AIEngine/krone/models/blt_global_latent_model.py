"""Byte Latent Transformer (BLT) Latent Global Model Coordinator.

Coordinates the Latent Global Transformer G with l_G layers, block-causal
document attention masking, and adaptive compute scheduling based on patch entropy.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Final, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PatchComplexityMetrics:
    """Metrics governing adaptive compute scheduling for a byte patch."""

    patch_id: int
    byte_length: int
    entropy_bits: float
    allocated_layers: int
    skip_ratio: float


@dataclass(frozen=True)
class BltGlobalModelConfig:
    """Configuration for Latent Global Transformer G."""

    d_model: int = 512
    num_heads: int = 8
    num_layers: int = 12
    d_ff: int = 2048
    min_layers_per_patch: int = 4
    high_entropy_threshold: float = 3.2
    low_entropy_threshold: float = 1.8
    max_patches_per_seq: int = 2048
    dropout: float = 0.1


class BltGlobalLatentModel:
    """Global Latent Transformer processing variable-length patch representations."""

    def __init__(self, config: Optional[BltGlobalModelConfig] = None) -> None:
        self.config: Final[BltGlobalModelConfig] = config or BltGlobalModelConfig()
        self._head_dim: Final[int] = self.config.d_model // self.config.num_heads
        self._scale: Final[float] = 1.0 / math.sqrt(float(self._head_dim))

    def compute_patch_allocation(
        self,
        patch_entropies: Sequence[float],
        patch_lengths: Sequence[int],
    ) -> List[PatchComplexityMetrics]:
        """Calculates adaptive layer depth allocation per patch complexity."""
        allocations: List[PatchComplexityMetrics] = []
        l_max = self.config.num_layers
        l_min = self.config.min_layers_per_patch
        h_low = self.config.low_entropy_threshold
        h_high = self.config.high_entropy_threshold

        for idx, (h, length) in enumerate(zip(patch_entropies, patch_lengths)):
            if h <= h_low:
                allocated = l_min
            elif h >= h_high:
                allocated = l_max
            else:
                # Linear interpolation between l_min and l_max
                ratio = (h - h_low) / max(h_high - h_low, 1e-6)
                allocated = int(l_min + ratio * (l_max - l_min))
                allocated = max(l_min, min(l_max, allocated))

            skip_ratio = 1.0 - (float(allocated) / float(l_max))
            allocations.append(
                PatchComplexityMetrics(
                    patch_id=idx,
                    byte_length=length,
                    entropy_bits=float(h),
                    allocated_layers=allocated,
                    skip_ratio=skip_ratio,
                )
            )

        return allocations

    def construct_block_causal_mask(
        self,
        num_patches: int,
        document_boundaries: Optional[Sequence[int]] = None,
    ) -> List[List[float]]:
        """Constructs an NxN block-causal attention mask enforcing causality and doc isolation.

        mask[i][j] = 0.0 if patch i can attend to patch j, -inf otherwise.
        """
        mask: List[List[float]] = [
            [-math.inf for _ in range(num_patches)] for _ in range(num_patches)
        ]

        # Determine document ID for each patch
        doc_ids: List[int] = [0] * num_patches
        if document_boundaries:
            current_doc = 0
            boundary_set = set(document_boundaries)
            for p in range(num_patches):
                if p in boundary_set:
                    current_doc += 1
                doc_ids[p] = current_doc

        for i in range(num_patches):
            for j in range(num_patches):
                # Causal: can only attend to preceding or current patches
                # Document: must belong to the exact same document
                if j <= i and doc_ids[i] == doc_ids[j]:
                    mask[i][j] = 0.0

        return mask

    async def forward_latent_patches(
        self,
        patch_embeddings: Sequence[Sequence[float]],
        patch_entropies: Sequence[float],
        patch_lengths: Sequence[int],
        document_boundaries: Optional[Sequence[int]] = None,
    ) -> Tuple[List[List[float]], List[PatchComplexityMetrics]]:
        """Asynchronously processes patch embeddings through adaptive latent Transformer layers."""
        num_patches = len(patch_embeddings)
        if num_patches == 0:
            return [], []

        # Offload CPU compute to async thread
        return await asyncio.to_thread(
            self._forward_sync,
            patch_embeddings,
            patch_entropies,
            patch_lengths,
            document_boundaries,
        )

    def _forward_sync(
        self,
        patch_embeddings: Sequence[Sequence[float]],
        patch_entropies: Sequence[float],
        patch_lengths: Sequence[int],
        document_boundaries: Optional[Sequence[int]] = None,
    ) -> Tuple[List[List[float]], List[PatchComplexityMetrics]]:
        num_patches = len(patch_embeddings)
        allocations = self.compute_patch_allocation(patch_entropies, patch_lengths)
        mask = self.construct_block_causal_mask(num_patches, document_boundaries)

        # Clone state for in-place transformer layer transformations
        h_state: List[List[float]] = [list(vec) for vec in patch_embeddings]

        # Process layer by layer with adaptive compute scheduling
        for layer_idx in range(self.config.num_layers):
            # Self-attention over active patches
            for i in range(num_patches):
                if layer_idx >= allocations[i].allocated_layers:
                    # Early exit / layer skipped for low-entropy patch
                    continue

                # Compute self-attention against all valid preceding patches
                q = h_state[i]
                scores: List[float] = []
                max_score = -math.inf

                for j in range(num_patches):
                    bias = mask[i][j]
                    if bias == -math.inf:
                        scores.append(-math.inf)
                        continue

                    # Dot product between q and k (using h_state[j])
                    dot = sum(
                        q_val * k_val
                        for q_val, k_val in zip(q, h_state[j])
                    ) * self._scale
                    score = dot + bias
                    if score > max_score:
                        max_score = score
                    scores.append(score)

                # Numerically stable softmax
                exp_sum = 0.0
                weights: List[float] = []
                for s in scores:
                    if s == -math.inf:
                        weights.append(0.0)
                    else:
                        w = math.exp(s - max_score)
                        weights.append(w)
                        exp_sum += w

                inv_exp = 1.0 / max(exp_sum, 1e-9)
                normalized_weights = [w * inv_exp for w in weights]

                # Weighted sum over values
                updated_vec = [0.0] * self.config.d_model
                for j, w in enumerate(normalized_weights):
                    if w == 0.0:
                        continue
                    for d_idx, val in enumerate(h_state[j]):
                        updated_vec[d_idx] += w * val

                # Residual connection and normalization
                for d_idx in range(self.config.d_model):
                    h_state[i][d_idx] += updated_vec[d_idx]

                # LayerNorm
                mean = sum(h_state[i]) / float(self.config.d_model)
                variance = sum((x - mean) ** 2 for x in h_state[i]) / float(
                    self.config.d_model
                )
                std = math.sqrt(variance + 1e-5)
                h_state[i] = [(x - mean) / std for x in h_state[i]]

        return h_state, allocations
