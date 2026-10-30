"""
KroneForge v2.0 - Layer-Wise Dynamic Early Exit Speculative Decoder
Feature Reference: Feature 106 (Layer-Wise Dynamic Early Exit Speculative Decoder)

Provides internal early-exit speculative decoding from intermediate transformer layers,
skipping computation on high-confidence tokens and tracking FLOP savings.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.models.speculative_early_exit")


@dataclass
class EarlyExitDecision:
    token_id: int
    exit_layer: int
    confidence: float
    total_layers: int
    is_early_exit: bool
    flops_saved_ratio: float


@dataclass
class EarlyExitTelemetry:
    total_tokens_generated: int
    early_exit_tokens: int
    average_exit_layer: float
    overall_flops_saved_ratio: float
    layer_exit_distribution: Dict[int, int]


class DynamicEarlyExitDecoder:
    """
    Manages layer-wise early exits during autoregressive LLM decoding.
    Evaluates intermediate classification heads and skips deep transformer layers.
    """

    def __init__(
        self,
        total_layers: int = 32,
        exit_layers: Optional[List[int]] = None,
        confidence_threshold: float = 0.85,
    ) -> None:
        self.total_layers = total_layers
        self.exit_layers = exit_layers or [8, 16, 24]
        self.confidence_threshold = confidence_threshold

        self._exit_counts: Dict[int, int] = {lyr: 0 for lyr in self.exit_layers + [self.total_layers]}
        self._total_tokens = 0
        self._lock = asyncio.Lock()

    @staticmethod
    def _compute_top_margin_confidence(logits: List[float]) -> Tuple[int, float]:
        """Calculates (top1_index, confidence_margin) using softmax normalization."""
        if not logits:
            return 0, 0.0

        max_val = max(logits)
        exp_vals = [math.exp(v - max_val) for v in logits]
        sum_exp = sum(exp_vals)
        probs = [e / sum_exp for e in exp_vals]

        # Top 1 and Top 2
        sorted_probs = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
        top1_idx, top1_prob = sorted_probs[0]
        top2_prob = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0

        margin = top1_prob - top2_prob
        return top1_idx, margin

    async def evaluate_step(
        self,
        intermediate_logits_provider: Callable[[int], List[float]],
    ) -> EarlyExitDecision:
        """
        Evaluates intermediate heads sequentially. If confidence >= threshold,
        terminates decoding pass early and returns decision.
        """
        def _evaluate_sync() -> EarlyExitDecision:
            for lyr in self.exit_layers:
                logits = intermediate_logits_provider(lyr)
                top1_idx, conf = self._compute_top_margin_confidence(logits)

                if conf >= self.confidence_threshold:
                    # Early exit hit
                    flops_saved = 1.0 - (lyr / self.total_layers)
                    return EarlyExitDecision(
                        token_id=top1_idx,
                        exit_layer=lyr,
                        confidence=conf,
                        total_layers=self.total_layers,
                        is_early_exit=True,
                        flops_saved_ratio=flops_saved,
                    )

            # Reached final full-depth layer
            final_logits = intermediate_logits_provider(self.total_layers)
            top1_idx, conf = self._compute_top_margin_confidence(final_logits)
            return EarlyExitDecision(
                token_id=top1_idx,
                exit_layer=self.total_layers,
                confidence=conf,
                total_layers=self.total_layers,
                is_early_exit=False,
                flops_saved_ratio=0.0,
            )

        decision = await asyncio.to_thread(_evaluate_sync)

        async with self._lock:
            self._total_tokens += 1
            self._exit_counts[decision.exit_layer] = self._exit_counts.get(decision.exit_layer, 0) + 1

        return decision

    async def get_telemetry(self) -> EarlyExitTelemetry:
        """Returns aggregate early-exit distribution and FLOP savings."""
        async with self._lock:
            if self._total_tokens == 0:
                return EarlyExitTelemetry(
                    total_tokens_generated=0,
                    early_exit_tokens=0,
                    average_exit_layer=float(self.total_layers),
                    overall_flops_saved_ratio=0.0,
                    layer_exit_distribution=dict(self._exit_counts),
                )

            early_count = sum(cnt for lyr, cnt in self._exit_counts.items() if lyr < self.total_layers)
            weighted_layers = sum(lyr * cnt for lyr, cnt in self._exit_counts.items())
            avg_layer = weighted_layers / self._total_tokens
            overall_flops_saved = 1.0 - (avg_layer / self.total_layers)

            return EarlyExitTelemetry(
                total_tokens_generated=self._total_tokens,
                early_exit_tokens=early_count,
                average_exit_layer=round(avg_layer, 2),
                overall_flops_saved_ratio=round(overall_flops_saved, 4),
                layer_exit_distribution=dict(self._exit_counts),
            )
