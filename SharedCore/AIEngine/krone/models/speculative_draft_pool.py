"""
KroneForge v2.0 - Dynamic Multi-Draft Speculative Sampling Pool
Feature Reference: Feature 96 (Dynamic Multi-Draft Speculative Sampling Pool)

Coordinates an ensemble of candidate draft models (N-gram, 0.5B, 1.5B quantized heads)
with dynamic acceptance-rate routing and parallel verification against the primary model.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.models.speculative_draft_pool")


class DraftModelType(str, Enum):
    NGRAM_CACHE = "ngram_cache"
    TRANSFORMER_0_5B = "transformer_0_5b"
    TRANSFORMER_1_5B = "transformer_1_5b"
    EARLY_EXIT_HEAD = "early_exit_head"


@dataclass
class DraftCandidate:
    draft_type: DraftModelType
    tokens: List[int]
    generation_time_ms: float


@dataclass
class SpeculativeVerificationResult:
    accepted_tokens: List[int]
    correction_token: Optional[int]
    acceptance_rate: float
    effective_speedup: float
    verification_time_ms: float


@dataclass
class DraftModelStats:
    draft_type: DraftModelType
    total_draft_tokens: int = 0
    accepted_tokens: int = 0
    total_passes: int = 0
    avg_latency_ms: float = 5.0

    @property
    def acceptance_rate(self) -> float:
        if self.total_draft_tokens == 0:
            return 0.5
        return self.accepted_tokens / self.total_draft_tokens


class SpeculativeDraftPool:
    """
    Dynamic speculative sampling pool managing multiple draft engines,
    routing to the highest-acceptance model, and executing verification passes.
    """

    def __init__(self, k_draft_tokens: int = 4) -> None:
        self.k_draft_tokens = k_draft_tokens
        self._stats: Dict[DraftModelType, DraftModelStats] = {
            t: DraftModelStats(draft_type=t) for t in DraftModelType
        }
        self._lock = asyncio.Lock()

    async def select_best_draft_model(self) -> DraftModelType:
        """Selects the draft model with the highest empirical acceptance rate."""
        async with self._lock:
            # Sort by acceptance rate descending
            sorted_models = sorted(
                self._stats.values(),
                key=lambda s: s.acceptance_rate,
                reverse=True,
            )
            return sorted_models[0].draft_type

    async def generate_draft_tokens(
        self,
        draft_type: DraftModelType,
        context_tokens: List[int],
        draft_generator_fn: Callable[[List[int], int], List[int]],
    ) -> DraftCandidate:
        """Generates k speculative draft tokens."""
        start_time = time.time()
        tokens = await asyncio.to_thread(draft_generator_fn, context_tokens, self.k_draft_tokens)
        duration_ms = (time.time() - start_time) * 1000.0

        return DraftCandidate(
            draft_type=draft_type,
            tokens=tokens,
            generation_time_ms=duration_ms,
        )

    async def verify_draft_tokens(
        self,
        candidate: DraftCandidate,
        primary_verifier_fn: Callable[[List[int], List[int]], Tuple[List[int], Optional[int]]],
        context_tokens: List[int],
    ) -> SpeculativeVerificationResult:
        """
        Runs primary model verification over drafted token sequence.
        Returns accepted tokens and correction token.
        """
        start_time = time.time()
        accepted, correction = await asyncio.to_thread(
            primary_verifier_fn, context_tokens, candidate.tokens
        )
        duration_ms = (time.time() - start_time) * 1000.0

        n_drafted = len(candidate.tokens)
        n_accepted = len(accepted)
        acc_rate = n_accepted / max(1, n_drafted)

        # Theoretical speedup: S = (1 + n_accepted) / (1 + (draft_time / verify_time))
        speedup = (1.0 + n_accepted) / max(1.0, (1.0 + candidate.generation_time_ms / max(1.0, duration_ms)))

        async with self._lock:
            st = self._stats[candidate.draft_type]
            st.total_draft_tokens += n_drafted
            st.accepted_tokens += n_accepted
            st.total_passes += 1
            st.avg_latency_ms = (st.avg_latency_ms * 0.9) + (candidate.generation_time_ms * 0.1)

        logger.debug(
            "Speculative pass (%s): %d/%d accepted (%.1f%%) speedup: %.2fx",
            candidate.draft_type.value,
            n_accepted,
            n_drafted,
            acc_rate * 100.0,
            speedup,
        )

        return SpeculativeVerificationResult(
            accepted_tokens=accepted,
            correction_token=correction,
            acceptance_rate=acc_rate,
            effective_speedup=speedup,
            verification_time_ms=duration_ms,
        )

    async def get_pool_telemetry(self) -> Dict[str, Any]:
        async with self._lock:
            return {
                m.value: {
                    "acceptance_rate": round(st.acceptance_rate, 4),
                    "total_drafted": st.total_draft_tokens,
                    "total_accepted": st.accepted_tokens,
                    "passes": st.total_passes,
                    "avg_draft_latency_ms": round(st.avg_latency_ms, 2),
                }
                for m, st in self._stats.items()
            }
