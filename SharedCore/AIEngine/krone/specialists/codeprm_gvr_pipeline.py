"""CodePRM and Generative Verifier Reward (GVR) Pipeline.

Evaluates step-by-step code synthesis rollouts at statement/block granularity.
Emits stepwise advantage estimates (Generalized Advantage Estimation, GAE)
and formal verification guidance to steer Monte Carlo Tree Search (RPM-MCTS).
"""

from __future__ import annotations

import ast
import asyncio
import math
import re
from dataclasses import dataclass, field
from typing import Any, Final, Sequence, TypeAlias

StepIndex: TypeAlias = int


@dataclass(frozen=True)
class StepRewardEstimate:
    """Evaluation score and advantage estimate for a discrete code synthesis step."""

    step_index: StepIndex
    code_fragment: str
    process_reward: float  # r_t in [-1.0, 1.0]
    critic_value: float  # V(s_t) in [-1.0, 1.0]
    advantage_estimate: float  # \hat{A}_t via GAE
    is_syntactically_valid: bool
    heuristic_type_soundness: float
    invariant_progress_score: float
    rationale: str


@dataclass(frozen=True)
class GvrVerificationVerdict:
    """Verdict emitted by the Generative Verifier Reward generator."""

    passed: bool
    confidence: float
    verification_rationale: str
    counterexample_risk: float
    suggested_contract_patch: str | None = None


@dataclass(frozen=True)
class CodePrmRolloutReport:
    """Full rollout report for an MCTS trajectory."""

    steps: tuple[StepRewardEstimate, ...]
    cumulative_reward: float
    final_advantage: float
    mean_step_reward: float
    verdict: GvrVerificationVerdict
    metadata: dict[str, Any] = field(default_factory=dict)


class CodePrmGvrPipeline:
    """Stepwise Process Reward Model and Generative Verifier for code synthesis."""

    def __init__(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        syntax_penalty: float = -0.8,
    ) -> None:
        self.gamma: Final[float] = gamma
        self.gae_lambda: Final[float] = gae_lambda
        self.syntax_penalty: Final[float] = syntax_penalty

    async def evaluate_rollout(
        self,
        code_steps: Sequence[str],
        problem_spec: str = "",
        language: str = "rust",
    ) -> CodePrmRolloutReport:
        """Evaluates an entire sequence of code generation steps, emitting GAE advantages."""
        return await asyncio.to_thread(self._evaluate_rollout_sync, code_steps, problem_spec, language)

    def _evaluate_rollout_sync(
        self,
        code_steps: Sequence[str],
        problem_spec: str,
        language: str,
    ) -> CodePrmRolloutReport:
        if not code_steps:
            verdict = GvrVerificationVerdict(
                passed=False,
                confidence=0.0,
                verification_rationale="Empty code steps sequence",
                counterexample_risk=1.0,
            )
            return CodePrmRolloutReport(
                steps=(),
                cumulative_reward=0.0,
                final_advantage=0.0,
                mean_step_reward=0.0,
                verdict=verdict,
            )

        step_estimates: list[StepRewardEstimate] = []
        rewards: list[float] = []
        values: list[float] = []
        accumulated_code = ""

        # Phase 1: Stepwise evaluation
        for idx, fragment in enumerate(code_steps):
            accumulated_code += fragment + "\n"
            syntax_ok, type_soundness = self._check_step_syntax(accumulated_code, language)
            inv_score = self._compute_invariant_progress(fragment, problem_spec)

            # Process reward r_t
            if not syntax_ok:
                r_t = self.syntax_penalty
            else:
                r_t = 0.2 * type_soundness + 0.8 * inv_score

            # Critic baseline V(s_t)
            v_t = math.tanh(r_t * 1.5)

            rewards.append(r_t)
            values.append(v_t)

            rationale = (
                f"Step {idx}: syntax={'valid' if syntax_ok else 'invalid'}, "
                f"type_soundness={type_soundness:.2f}, inv_progress={inv_score:.2f}"
            )

            step_estimates.append(
                StepRewardEstimate(
                    step_index=idx,
                    code_fragment=fragment,
                    process_reward=r_t,
                    critic_value=v_t,
                    advantage_estimate=0.0,  # calculated in phase 2 via GAE
                    is_syntactically_valid=syntax_ok,
                    heuristic_type_soundness=type_soundness,
                    invariant_progress_score=inv_score,
                    rationale=rationale,
                )
            )

        # Phase 2: Compute Generalized Advantage Estimation (GAE)
        advantages = self._compute_gae(rewards, values)

        # Update estimates with computed GAE
        final_steps: list[StepRewardEstimate] = []
        for est, adv in zip(step_estimates, advantages):
            final_steps.append(
                StepRewardEstimate(
                    step_index=est.step_index,
                    code_fragment=est.code_fragment,
                    process_reward=est.process_reward,
                    critic_value=est.critic_value,
                    advantage_estimate=adv,
                    is_syntactically_valid=est.is_syntactically_valid,
                    heuristic_type_soundness=est.heuristic_type_soundness,
                    invariant_progress_score=est.invariant_progress_score,
                    rationale=est.rationale,
                )
            )

        # Phase 3: Generative Verifier Verdict
        cum_reward = sum(rewards)
        mean_reward = cum_reward / len(rewards)
        verdict = self._synthesize_gvr_verdict(accumulated_code, mean_reward)

        return CodePrmRolloutReport(
            steps=tuple(final_steps),
            cumulative_reward=cum_reward,
            final_advantage=advantages[-1] if advantages else 0.0,
            mean_step_reward=mean_reward,
            verdict=verdict,
        )

    def _compute_gae(self, rewards: Sequence[float], values: Sequence[float]) -> list[float]:
        r"""Computes Generalized Advantage Estimation (GAE) \hat{A}_t."""
        n = len(rewards)
        advantages = [0.0] * n
        last_gae = 0.0

        for t in reversed(range(n)):
            next_value = values[t + 1] if t + 1 < n else 0.0
            delta = rewards[t] + self.gamma * next_value - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[t] = last_gae

        return advantages

    def _check_step_syntax(self, code: str, language: str) -> tuple[bool, float]:
        """Checks structural syntax validity and returns a heuristic type-soundness score."""
        if language == "python":
            try:
                ast.parse(code)
                return True, 1.0
            except SyntaxError:
                return False, 0.0
        else:
            # Rust / C-style lightweight parser heuristic
            open_braces = code.count("{") - code.count("}")
            open_parens = code.count("(") - code.count(")")
            open_brackets = code.count("[") - code.count("]")

            if open_braces < 0 or open_parens < 0 or open_brackets < 0:
                return False, 0.0

            # Check for suspicious unchecked unwrap or panic
            type_soundness = 1.0
            if ".unwrap()" in code or ".expect(" in code or "panic!(" in code:
                type_soundness *= 0.5
            if "unsafe" in code and "// SAFETY:" not in code:
                type_soundness *= 0.3

            return True, type_soundness

    def _compute_invariant_progress(self, fragment: str, problem_spec: str) -> float:
        """Heuristic score measuring inductive progress toward satisfying formal contracts."""
        score = 0.5
        frag_lower = fragment.lower()

        # Invariant / proof assertions boost
        if "invariant" in frag_lower or "proof_assert!" in frag_lower or "requires" in frag_lower:
            score += 0.3
        if "return " in frag_lower or "=> " in frag_lower:
            score += 0.2
        if "while " in frag_lower or "for " in frag_lower:
            score += 0.1
        if "todo!()" in frag_lower or "unimplemented!()" in frag_lower or "pass" == fragment.strip():
            score -= 0.6

        return max(-1.0, min(1.0, score))

    def _synthesize_gvr_verdict(self, full_code: str, mean_reward: float) -> GvrVerificationVerdict:
        """Synthesizes high-level verification verdict and potential contract patch."""
        passed = mean_reward > 0.3 and ("fn " in full_code or "def " in full_code)
        confidence = max(0.0, min(1.0, (mean_reward + 1.0) / 2.0))
        risk = 1.0 - confidence

        patch = None
        if not passed:
            if "invariant" not in full_code:
                patch = "suggest: add loop invariant checking monotonicity and array bounds"
            else:
                patch = "suggest: tighten decreases termination measure"

        return GvrVerificationVerdict(
            passed=passed,
            confidence=confidence,
            verification_rationale=f"GVR evaluation: mean_reward={mean_reward:.3f}, passed={passed}",
            counterexample_risk=risk,
            suggested_contract_patch=patch,
        )
