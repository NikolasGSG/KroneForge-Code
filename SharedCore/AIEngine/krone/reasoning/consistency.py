"""
Self-Consistency Verifier for KroneForge Discrete Reasoning.
Generates candidate solution variants scaled to hardware compute capabilities
with token budgeting, early-stopping consensus detection, and Critic majority voting.
"""

import logging
import re
from typing import List

from krone.hardware.inspector import HardwareInspector

logger = logging.getLogger(__name__)

MAX_VARIANT_CHARS = 2048


class SelfConsistencyVerifier:
    """
    Implements Self-Consistency for complex algorithmic and mathematical tasks.
    Dynamically scales sample count based on hardware capabilities and resolves majority consensus.
    """

    def __init__(self, coder_agent, critic_agent):
        self.coder = coder_agent
        self.critic = critic_agent
        self.inspector = HardwareInspector()
        try:
            self.cpi = self.inspector.calculate_compute_index()
        except Exception as e:
            logger.warning("Failed to calculate compute index, using default baseline: %s", e)
            self.cpi = type("CPI", (), {"score": 60.0})()

    def _determine_samples(self) -> int:
        score = getattr(self.cpi, "score", 50.0)
        if score > 80:
            return 5
        elif score > 50:
            return 3
        return 1

    def _clean_code(self, raw: str) -> str:
        """Strips markdown code fences for consensus normalization."""
        match = re.search(r"```(?:python|[a-zA-Z0-9_\-]+)?\n(.*?)\n```", raw, re.DOTALL)
        return match.group(1).strip() if match else raw.strip()

    def generate_consistent_answer(self, prompt: str) -> str:
        """
        Generates N variants of a solution, checks for early matching consensus,
        and prompts the Critic to select the most sound implementation.
        """
        samples = self._determine_samples()
        logger.info("[Self-Consistency] Hardware CPI Score: %.1f. Generating %d sample(s)...", getattr(self.cpi, "score", 50.0), samples)

        if samples <= 1:
            return self.coder.invoke(prompt)

        variants: List[str] = []
        cleaned_variants: List[str] = []

        # Sequential generation avoids thread contention over llama-cpp single context locks
        for i in range(samples):
            temp = 0.3 + (i * 0.15)
            logger.info("[Self-Consistency] Generating sample variant #%d/%d (temp=%.2f)...", i + 1, samples, temp)
            variant = self.coder.invoke(prompt, temperature=temp)
            cleaned = self._clean_code(variant)

            # Early stopping check: if two distinct non-trivial runs produce identical code
            if cleaned and cleaned in cleaned_variants:
                logger.info("[Self-Consistency] Identical consensus detected early on variant #%d. Bypassing critic.", i + 1)
                return variant

            variants.append(variant)
            cleaned_variants.append(cleaned)

        # If only 1 variant succeeded or was generated
        if len(variants) == 1:
            return variants[0]

        # Build token-budgeted evaluation prompt for the Critic
        eval_prompt = (
            f"You are a Self-Consistency Verifier. You have {len(variants)} generated solutions for this objective:\n"
            f"PROMPT: {prompt[:800]}\n\n"
        )
        for i, v in enumerate(variants):
            truncated_variant = v[:MAX_VARIANT_CHARS]
            eval_prompt += f"--- SOLUTION {i+1} ---\n{truncated_variant}\n\n"

        eval_prompt += (
            "Evaluate these implementations. Select the majority consensus or the most secure, "
            "logically correct solution. Output ONLY the code of the winning implementation."
        )

        try:
            return self.critic.invoke(eval_prompt)
        except Exception as e:
            logger.error("[Self-Consistency] Critic consensus selection failed: %s", e)
            return variants[0]
