import logging
from enum import Enum
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

logger = logging.getLogger("TokenBudget")

class VerticalWorkload(str, Enum):
    CODE_INDIVIDUAL = "code_individual"
    CODE_ENTERPRISE = "code_enterprise"
    FINANCE_QUANT = "finance_quant"
    LEGAL_ADVERSARIAL = "legal_adversarial"
    GENERAL_HUB = "general_hub"

@dataclass
class BudgetAllocation:
    max_context_window: int
    prompt_budget: int
    generation_budget: int
    chunked_prefill_size: int
    sliding_window_size: Optional[int]
    emergency_compaction_threshold: float

class TokenBudgetNegotiator:
    """
    KroneForge v2.0 Dynamic Context Window & Token Budget Negotiator (Feature 18).
    Calculates sequence capacity per specialized domain workload, orchestrating
    sliding-window retention, chunked prefill schedules, and emergency context compaction.
    """

    def __init__(self, baseline_model_context: int = 32768):
        self.baseline_model_context = baseline_model_context

    def negotiate_budget(
        self,
        workload: VerticalWorkload,
        available_vram_gb: float = 16.0,
        system_ram_gb: float = 32.0
    ) -> BudgetAllocation:
        """
        Dynamically derives the optimal token allocation based on physical hardware
        headroom and specific domain requirements.
        """
        # Constrain context if physical memory is tight
        if available_vram_gb < 6.0 and system_ram_gb < 16.0:
            scale_factor = 0.25 # 8k cap
        elif available_vram_gb < 12.0 and system_ram_gb < 32.0:
            scale_factor = 0.50 # 16k cap
        else:
            scale_factor = 1.00 # full 32k/64k context

        base_ctx = int(self.baseline_model_context * scale_factor)

        if workload == VerticalWorkload.CODE_ENTERPRISE:
            # Massive context for multi-file AST graphs and distributed swarm logs
            max_ctx = min(65536, base_ctx * 2)
            gen_budget = 4096
            prompt_budget = max_ctx - gen_budget
            chunk_size = 2048
            sliding_window = None

        elif workload == VerticalWorkload.LEGAL_ADVERSARIAL:
            # High retention for statutory precedents and contract redlining
            max_ctx = min(65536, base_ctx * 2)
            gen_budget = 3072
            prompt_budget = max_ctx - gen_budget
            chunk_size = 2048
            sliding_window = None

        elif workload == VerticalWorkload.FINANCE_QUANT:
            # Fast rolling sliding window for time-series streams and backtest ticks
            max_ctx = min(32768, base_ctx)
            gen_budget = 2048
            prompt_budget = max_ctx - gen_budget
            chunk_size = 1024
            sliding_window = 8192

        elif workload == VerticalWorkload.CODE_INDIVIDUAL:
            # Ultra-low latency autocompletion and focused editor diffs
            max_ctx = min(16384, base_ctx)
            gen_budget = 2048
            prompt_budget = max_ctx - gen_budget
            chunk_size = 512
            sliding_window = 4096

        else: # GENERAL_HUB
            max_ctx = min(16384, base_ctx)
            gen_budget = 2048
            prompt_budget = max_ctx - gen_budget
            chunk_size = 1024
            sliding_window = None

        return BudgetAllocation(
            max_context_window=max_ctx,
            prompt_budget=prompt_budget,
            generation_budget=gen_budget,
            chunked_prefill_size=chunk_size,
            sliding_window_size=sliding_window,
            emergency_compaction_threshold=0.92
        )

    def plan_chunked_prefill(self, prompt_tokens: List[int], chunk_size: int) -> List[List[int]]:
        """
        Slices long prompts into sequential sub-batches for progressive evaluation,
        preventing GPU compute spikes and starvation of concurrent decoding streams.
        """
        if not prompt_tokens:
            return []
        if chunk_size <= 0 or len(prompt_tokens) <= chunk_size:
            return [prompt_tokens]

        chunks = []
        for i in range(0, len(prompt_tokens), chunk_size):
            chunks.append(prompt_tokens[i:i + chunk_size])
        return chunks

    def compact_context(
        self,
        tokens: List[int],
        target_budget: int,
        pinned_prefix_length: int = 256
    ) -> List[int]:
        """
        Executes emergency context compaction using attention-sink middle truncation.
        Preserves the leading system instructions (prefix) and latest conversational turns,
        excising obsolete intermediate context.
        """
        if len(tokens) <= target_budget:
            return tokens

        pinned_len = min(pinned_prefix_length, len(tokens) // 4)
        prefix = tokens[:pinned_len]

        tail_budget = max(64, target_budget - pinned_len)
        tail = tokens[-tail_budget:]

        compacted = prefix + tail
        logger.info(
            f"Emergency context compaction applied: reduced sequence from "
            f"{len(tokens)} -> {len(compacted)} tokens (excised {len(tokens) - len(compacted)} tokens)"
        )
        return compacted
