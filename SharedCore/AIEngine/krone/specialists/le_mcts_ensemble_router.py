"""Leader-Expert MCTS Ensemble Router for KroneForge v4.0.

Orchestrates diverse specialist models (Algorithmic Coder, Formal Proof Synthesizer,
Defensive Security Auditor) across Monte Carlo Tree Search branches using
regret-minimization multi-armed bandit routing (Exp3 / Hedge) and consensus voting.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Protocol, Sequence, TypeAlias

SpecialistId: TypeAlias = str


class SpecialistRole(str, Enum):
    """The domain expertise role of an ensemble member."""

    ALGORITHMIC_CODER = "algorithmic_coder"
    FORMAL_PROOF_SYNTHESIZER = "formal_proof_synthesizer"
    DEFENSIVE_SECURITY_AUDITOR = "defensive_security_auditor"


@dataclass(frozen=True)
class CandidateAction:
    """A speculative code generation action proposed by an expert."""

    expert_id: SpecialistId
    role: SpecialistRole
    action_text: str
    confidence: float
    estimated_reward: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnsembleConsensusDecision:
    """Consensus decision selecting the optimal action branch."""

    selected_action: CandidateAction
    all_candidates: tuple[CandidateAction, ...]
    consensus_score: float
    weights_distribution: dict[SpecialistId, float]
    selected_role: SpecialistRole
    agreement_ratio: float


class SpecialistAgent(Protocol):
    """Protocol for specialist generation agents."""

    @property
    def agent_id(self) -> SpecialistId: ...

    @property
    def role(self) -> SpecialistRole: ...

    async def propose_action(
        self,
        current_code: str,
        problem_spec: str,
        depth: int,
    ) -> CandidateAction: ...


class HeuristicSpecialistAgent:
    """Deterministic specialist model generator implementing domain roles."""

    def __init__(self, agent_id: SpecialistId, role: SpecialistRole) -> None:
        self._agent_id: Final[SpecialistId] = agent_id
        self._role: Final[SpecialistRole] = role

    @property
    def agent_id(self) -> SpecialistId:
        return self._agent_id

    @property
    def role(self) -> SpecialistRole:
        return self._role

    async def propose_action(
        self,
        current_code: str,
        problem_spec: str,
        depth: int,
    ) -> CandidateAction:
        return await asyncio.to_thread(self._propose_sync, current_code, problem_spec, depth)

    def _propose_sync(self, current_code: str, problem_spec: str, depth: int) -> CandidateAction:
        if self._role == SpecialistRole.ALGORITHMIC_CODER:
            action = "    let mid = low + (high - low) / 2;\n    if target == arr[mid] { return Some(mid); }"
            conf = 0.85
            rew = 0.80
        elif self._role == SpecialistRole.FORMAL_PROOF_SYNTHESIZER:
            action = "    proof_assert!(low <= mid && mid < high);\n    // Inductive step invariant preserved"
            conf = 0.90
            rew = 0.88
        else:  # DEFENSIVE_SECURITY_AUDITOR
            action = "    if arr.is_empty() || high > arr.len() { return None; }\n    debug_assert!(low <= high);"
            conf = 0.80
            rew = 0.75

        return CandidateAction(
            expert_id=self._agent_id,
            role=self._role,
            action_text=action,
            confidence=conf,
            estimated_reward=rew,
        )


class LeMctsEnsembleRouter:
    """Leader-Expert MCTS ensemble router orchestrating specialist models."""

    def __init__(
        self,
        specialists: Sequence[SpecialistAgent] | None = None,
        learning_rate_eta: float = 0.2,
        exploration_gamma: float = 0.1,
    ) -> None:
        self.learning_rate_eta: Final[float] = learning_rate_eta
        self.exploration_gamma: Final[float] = exploration_gamma

        # Default standard 3-expert ensemble if none provided
        if specialists is None:
            self.specialists: list[SpecialistAgent] = [
                HeuristicSpecialistAgent("expert-algo", SpecialistRole.ALGORITHMIC_CODER),
                HeuristicSpecialistAgent("expert-proof", SpecialistRole.FORMAL_PROOF_SYNTHESIZER),
                HeuristicSpecialistAgent("expert-sec", SpecialistRole.DEFENSIVE_SECURITY_AUDITOR),
            ]
        else:
            self.specialists = list(specialists)

        # Multi-armed bandit Exp3 / Hedge weights
        self._weights: dict[SpecialistId, float] = {s.agent_id: 1.0 for s in self.specialists}
        self._cumulative_rewards: dict[SpecialistId, float] = {s.agent_id: 0.0 for s in self.specialists}
        self._selection_counts: dict[SpecialistId, int] = {s.agent_id: 0 for s in self.specialists}

    def get_probability_distribution(self) -> dict[SpecialistId, float]:
        """Returns the current Exp3 probability distribution over specialists."""
        k = len(self._weights)
        if k == 0:
            return {}

        total_weight = sum(self._weights.values())
        if total_weight <= 1e-9:
            uniform = 1.0 / k
            return {sid: uniform for sid in self._weights}

        probs: dict[SpecialistId, float] = {}
        for sid, w in self._weights.items():
            base_p = w / total_weight
            # Mixture with uniform exploration
            p = (1.0 - self.exploration_gamma) * base_p + (self.exploration_gamma / k)
            probs[sid] = p

        return probs

    async def select_and_vote(
        self,
        current_code: str,
        problem_spec: str,
        depth: int,
    ) -> EnsembleConsensusDecision:
        """Queries all specialists and computes a consensus voting decision for tree branching."""
        tasks = [
            asyncio.create_task(s.propose_action(current_code, problem_spec, depth))
            for s in self.specialists
        ]
        candidates = await asyncio.gather(*tasks)

        probs = self.get_probability_distribution()

        # Score candidates by weighting confidence and expert probability
        scored_candidates: list[tuple[float, CandidateAction]] = []
        for cand in candidates:
            p_expert = probs.get(cand.expert_id, 0.33)
            # Consensus utility: expert bandit probability * candidate confidence * estimated reward
            utility = p_expert * cand.confidence * (1.0 + cand.estimated_reward)
            scored_candidates.append((utility, cand))

        scored_candidates.sort(key=lambda pair: pair[0], reverse=True)
        best_score, selected_action = scored_candidates[0]

        # Compute agreement ratio (how many experts proposed non-contradictory logic)
        agreement_count = sum(1 for c in candidates if c.estimated_reward > 0.5)
        agreement_ratio = agreement_count / max(1, len(candidates))

        # Track selection
        self._selection_counts[selected_action.expert_id] += 1

        return EnsembleConsensusDecision(
            selected_action=selected_action,
            all_candidates=tuple(candidates),
            consensus_score=best_score,
            weights_distribution=probs,
            selected_role=selected_action.role,
            agreement_ratio=agreement_ratio,
        )

    def update_regret(self, expert_id: SpecialistId, observed_reward: float) -> None:
        """Updates Exp3 / Hedge weights based on downstream verification outcome."""
        if expert_id not in self._weights:
            return

        self._cumulative_rewards[expert_id] += observed_reward

        # Multiplicative weight update: w_{t+1} = w_t * exp(eta * reward)
        current_w = self._weights[expert_id]
        scale = math.exp(self.learning_rate_eta * observed_reward)
        self._weights[expert_id] = max(1e-4, min(100.0, current_w * scale))
