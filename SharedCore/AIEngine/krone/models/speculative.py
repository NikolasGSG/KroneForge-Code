import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, AsyncGenerator, Tuple, Callable

logger = logging.getLogger("SpeculativeDecoding")

@dataclass
class SpeculativeMetrics:
    total_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    total_generated_tokens: int = 0
    target_forward_passes: int = 0
    total_elapsed_sec: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        if self.total_draft_tokens == 0:
            return 0.0
        return round(self.accepted_draft_tokens / self.total_draft_tokens, 4)

    @property
    def tokens_per_second(self) -> float:
        if self.total_elapsed_sec <= 0.0:
            return 0.0
        return round(self.total_generated_tokens / self.total_elapsed_sec, 2)

    @property
    def speedup_ratio(self) -> float:
        """Estimated speedup ratio compared to baseline autoregressive decoding."""
        if self.target_forward_passes == 0:
            return 1.0
        return round(self.total_generated_tokens / self.target_forward_passes, 2)

class SpeculativeDecodingOrchestrator:
    """
    KroneForge v2.0 Speculative Decoding Multi-Model Orchestrator (Feature 5).
    Coordinates a fast, lightweight draft model (e.g. 0.5B / 1B) with a high-capacity
    primary model (e.g. 14B) through shared context alignment and speculative verification loops.
    """

    def __init__(
        self,
        draft_model_fn: Callable[[List[int], int], List[int]],
        target_eval_fn: Callable[[List[int], List[int]], Tuple[List[bool], int]],
        draft_k: int = 4,
        temperature: float = 0.7
    ):
        """
        :param draft_model_fn: Callable(context_tokens, k) -> list of k draft token IDs
        :param target_eval_fn: Callable(context_tokens, draft_tokens) -> (acceptance_mask, bonus_token)
        :param draft_k: Number of speculative candidate tokens to propose per iteration
        """
        self.draft_model_fn = draft_model_fn
        self.target_eval_fn = target_eval_fn
        self.draft_k = draft_k
        self.temperature = temperature
        self.metrics = SpeculativeMetrics()

    async def generate_stream(
        self,
        prompt_tokens: List[int],
        max_tokens: int = 512,
        stop_tokens: Optional[List[int]] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Asynchronously streams verified tokens using the speculative decoding loop.
        Yields structured payload per verified batch containing tokens, text delta, and metrics.
        """
        stop_set = set(stop_tokens or [])
        current_context = list(prompt_tokens)
        generated_count = 0
        start_time = time.perf_counter()

        while generated_count < max_tokens:
            # 1. Speculative Draft Phase: propose K tokens via draft model
            loop = asyncio.get_running_loop()
            draft_tokens = await loop.run_in_executor(
                None,
                self.draft_model_fn,
                current_context,
                self.draft_k
            )

            if not draft_tokens:
                break

            self.metrics.total_draft_tokens += len(draft_tokens)

            # 2. Parallel Target Verification Phase: primary 14B model evaluates draft sequence in 1 forward pass
            acceptance_mask, bonus_token = await loop.run_in_executor(
                None,
                self.target_eval_fn,
                current_context,
                draft_tokens
            )

            self.metrics.target_forward_passes += 1

            # 3. Acceptance Verification & Rollback
            accepted_in_step = []
            for token, accepted in zip(draft_tokens, acceptance_mask):
                if accepted:
                    accepted_in_step.append(token)
                    self.metrics.accepted_draft_tokens += 1
                else:
                    break

            # Append accepted tokens to context
            for token in accepted_in_step:
                current_context.append(token)
                generated_count += 1
                yield {
                    "token_id": token,
                    "is_draft_accepted": True,
                    "generated_count": generated_count
                }
                if token in stop_set or generated_count >= max_tokens:
                    break

            if generated_count >= max_tokens or (accepted_in_step and accepted_in_step[-1] in stop_set):
                break

            # 4. If all draft tokens were accepted, accept the target model's bonus token
            if len(accepted_in_step) == len(draft_tokens) and bonus_token is not None:
                current_context.append(bonus_token)
                generated_count += 1
                yield {
                    "token_id": bonus_token,
                    "is_draft_accepted": False,
                    "is_bonus_token": True,
                    "generated_count": generated_count
                }
                if bonus_token in stop_set or generated_count >= max_tokens:
                    break

        self.metrics.total_generated_tokens += generated_count
        self.metrics.total_elapsed_sec = max(0.001, time.perf_counter() - start_time)

        logger.info(
            f"Speculative session completed: {generated_count} tokens generated in {self.metrics.total_elapsed_sec:.2f}s "
            f"({self.metrics.tokens_per_second} t/s, acceptance rate={self.metrics.acceptance_rate * 100:.1f}%, "
            f"speedup={self.metrics.speedup_ratio}x)"
        )

# Factory helper for simulated or local GGUF draft orchestration
def create_mock_speculative_orchestrator(draft_hit_rate: float = 0.75) -> SpeculativeDecodingOrchestrator:
    """Creates a calibrated speculative decoding orchestrator for testing and runtime fallback."""
    import random

    def mock_draft(context: List[int], k: int) -> List[int]:
        # Generate K synthetic draft tokens based on last context token
        last_tok = context[-1] if context else 100
        return [last_tok + i + 1 for i in range(k)]

    def mock_target_eval(context: List[int], draft: List[int]) -> Tuple[List[bool], int]:
        mask = []
        for _ in draft:
            mask.append(random.random() < draft_hit_rate)
        bonus_token = draft[-1] + 99 if draft else 200
        return mask, bonus_token

    return SpeculativeDecodingOrchestrator(
        draft_model_fn=mock_draft,
        target_eval_fn=mock_target_eval,
        draft_k=4
    )
