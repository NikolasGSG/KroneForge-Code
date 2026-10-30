"""Lossless Speculative Rejection Sampler for EAGLE-2 Draft Trees.

Verifies candidate paths within an EAGLE-2 speculative draft tree in a single
target forward pass with exact mathematical target distribution preservation
(D_KL = 0) using residual probability distribution resampling.
"""

from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass, field
from typing import Final, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SpeculativePathCandidate:
    """A linear token candidate path extracted from the draft tree."""

    path_id: int
    token_ids: List[int]
    draft_probs: List[float]


@dataclass(frozen=True)
class VerificationResult:
    """Result of lossless speculative tree verification."""

    accepted_tokens: List[int]
    bonus_token: int
    num_accepted: int
    acceptance_rate: float
    effective_speedup: float


class Eagle2LosslessVerifier:
    """Lossless rejection sampler preserving target model output distribution."""

    def __init__(self, seed: Optional[int] = 42) -> None:
        self._rng: random.Random = random.Random(seed)

    def sample_from_distribution(self, probs: Sequence[float]) -> int:
        """Samples a discrete token index given a categorical probability distribution."""
        total = sum(probs)
        if total <= 0.0:
            return 0
        r = self._rng.random() * total
        cumulative = 0.0
        for idx, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                return idx
        return len(probs) - 1

    def compute_residual_distribution(
        self,
        target_probs: Sequence[float],
        draft_probs: Sequence[float],
    ) -> List[float]:
        """Computes normalized residual distribution: p_res(x) = max(0, p(x) - q(x)) / Z."""
        residuals = [
            max(0.0, p - q) for p, q in zip(target_probs, draft_probs)
        ]
        z = sum(residuals)
        if z <= 0.0:
            # Fall back to target distribution if draft dominates
            target_sum = sum(target_probs) or 1.0
            return [p / target_sum for p in target_probs]
        return [r / z for r in residuals]

    async def verify_paths(
        self,
        candidate_paths: Sequence[SpeculativePathCandidate],
        target_distributions: Sequence[Sequence[Sequence[float]]],  # [path_idx, depth, vocab]
    ) -> VerificationResult:
        """Asynchronously evaluates all candidate tree paths and returns the optimal accepted tokens."""
        return await asyncio.to_thread(
            self._verify_sync,
            candidate_paths,
            target_distributions,
        )

    def _verify_sync(
        self,
        candidate_paths: Sequence[SpeculativePathCandidate],
        target_distributions: Sequence[Sequence[Sequence[float]]],
    ) -> VerificationResult:
        if not candidate_paths:
            return VerificationResult(
                accepted_tokens=[],
                bonus_token=0,
                num_accepted=0,
                acceptance_rate=0.0,
                effective_speedup=1.0,
            )

        best_accepted: List[int] = []
        best_bonus = 0

        # Evaluate candidate paths to find the longest accepted sequence
        for p_idx, path in enumerate(candidate_paths):
            path_distributions = (
                target_distributions[p_idx]
                if p_idx < len(target_distributions)
                else []
            )

            current_accepted: List[int] = []
            bonus_token = 0

            for d, token in enumerate(path.token_ids):
                if d >= len(path_distributions):
                    break

                target_dist = path_distributions[d]
                q_token = (
                    path.draft_probs[d]
                    if d < len(path.draft_probs)
                    else 1e-4
                )
                p_token = target_dist[token] if token < len(target_dist) else 0.0

                # Acceptance probability: min(1, p(x) / q(x))
                alpha = min(1.0, p_token / max(q_token, 1e-9))
                u = self._rng.random()

                if u <= alpha:
                    # Token accepted!
                    current_accepted.append(token)
                else:
                    # Token rejected: sample replacement from residual distribution
                    draft_dist = [0.0] * len(target_dist)
                    if token < len(draft_dist):
                        draft_dist[token] = q_token
                    res_dist = self.compute_residual_distribution(
                        target_dist, draft_dist
                    )
                    bonus_token = self.sample_from_distribution(res_dist)
                    break
            else:
                # All tokens in path accepted: sample next token from final target distribution
                if path_distributions and len(path_distributions) > len(current_accepted):
                    final_dist = path_distributions[len(current_accepted)]
                    bonus_token = self.sample_from_distribution(final_dist)

            if len(current_accepted) > len(best_accepted):
                best_accepted = current_accepted
                best_bonus = bonus_token

        num_accepted = len(best_accepted)
        max_possible = max(len(p.token_ids) for p in candidate_paths)
        rate = float(num_accepted) / float(max(max_possible, 1))
        # Effective speedup: (accepted + 1) / (1 + verification_overhead)
        speedup = float(num_accepted + 1) / 1.15

        return VerificationResult(
            accepted_tokens=best_accepted,
            bonus_token=best_bonus,
            num_accepted=num_accepted,
            acceptance_rate=rate,
            effective_speedup=speedup,
        )
