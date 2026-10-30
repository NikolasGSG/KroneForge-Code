"""
Binary Search Token Pruning Algorithm for the Priompt Engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from krone.prompt_compiler.nodes import PromptNode


@dataclass
class PruneResult:
    kept_nodes: List[PromptNode]
    pruned_nodes: List[PromptNode]
    total_tokens_used: int
    token_budget: int
    budget_headroom: int
    prune_threshold_priority: float


class BinarySearchTokenPruner:
    """
    Deterministic priority-weighted binary search token pruner.
    Guarantees mandatory nodes are never shed and finds the optimal
    priority threshold to saturate the available token budget.
    """

    @classmethod
    def prune(cls, nodes: List[PromptNode], token_budget: int) -> PruneResult:
        if not nodes:
            return PruneResult([], [], 0, token_budget, token_budget, 0.0)

        # 1. Separate mandatory and optional nodes
        mandatory_nodes: List[PromptNode] = []
        optional_nodes: List[PromptNode] = []
        mandatory_tokens = 0

        for node in nodes:
            if node.is_mandatory:
                mandatory_nodes.append(node)
                mandatory_tokens += node.token_count
            else:
                optional_nodes.append(node)

        # If mandatory nodes alone exceed or equal the budget, keep only mandatory
        if mandatory_tokens >= token_budget or not optional_nodes:
            pruned = optional_nodes
            return PruneResult(
                kept_nodes=mandatory_nodes,
                pruned_nodes=pruned,
                total_tokens_used=mandatory_tokens,
                token_budget=token_budget,
                budget_headroom=max(0, token_budget - mandatory_tokens),
                prune_threshold_priority=100.0,
            )

        remaining_budget = token_budget - mandatory_tokens

        # Sort optional nodes descending by priority (secondary key: stable index)
        sorted_optional = sorted(
            enumerate(optional_nodes),
            key=lambda item: (-item[1].priority, item[0])
        )

        # 2. Binary search across optional node inclusion count [0..len(optional_nodes)]
        low = 0
        high = len(sorted_optional)
        best_count = 0

        # Cumulative token prefix sums for O(1) evaluation
        prefix_tokens = [0] * (len(sorted_optional) + 1)
        for i in range(len(sorted_optional)):
            prefix_tokens[i + 1] = prefix_tokens[i] + sorted_optional[i][1].token_count

        while low <= high:
            mid = (low + high) // 2
            if prefix_tokens[mid] <= remaining_budget:
                best_count = mid
                low = mid + 1  # Try including more
            else:
                high = mid - 1

        # 3. Assemble results
        kept_optional = [sorted_optional[i][1] for i in range(best_count)]
        pruned_optional = [sorted_optional[i][1] for i in range(best_count, len(sorted_optional))]

        threshold_priority = (
            sorted_optional[best_count - 1][1].priority
            if best_count > 0
            else 100.0
        )

        # Re-sort kept nodes in original structural order for coherent prompt layout
        original_order = {id(n): idx for idx, n in enumerate(nodes)}
        all_kept = mandatory_nodes + kept_optional
        all_kept.sort(key=lambda n: original_order.get(id(n), 0))

        total_tokens = mandatory_tokens + prefix_tokens[best_count]

        return PruneResult(
            kept_nodes=all_kept,
            pruned_nodes=pruned_optional,
            total_tokens_used=total_tokens,
            token_budget=token_budget,
            budget_headroom=token_budget - total_tokens,
            prune_threshold_priority=threshold_priority,
        )
