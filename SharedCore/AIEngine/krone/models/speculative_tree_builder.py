"""
Tree-Based Speculative Decoding Verification DAG Engine.

Constructs multi-branch token speculation trees (e.g. SpecInfer / Medusa) for parallel
verification in a single target model forward pass. Generates 2D tree attention masks,
evaluates branched candidate paths against target logits, and selects the longest
accepted prefix trajectory to maximize token generation throughput (2.5x-4x speedup).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("krone.models.speculative_tree_builder")


@dataclass
class TreeNode:
    """An individual token candidate node within the speculative verification tree."""
    node_id: int
    token_id: int
    depth: int
    parent_id: Optional[int] = None
    child_ids: List[int] = field(default_factory=list)
    cumulative_prob: float = 1.0


@dataclass(frozen=True)
class SpeculativeTreeVerificationDAG:
    """Consolidated speculative tree structure and attention mask."""
    nodes: Dict[int, TreeNode]
    tree_attention_mask: List[List[int]]  # 2D boolean mask [num_nodes, num_nodes]
    position_offsets: List[int]          # Depth offset per node
    flattened_tokens: List[int]          # Tokens in tree sequence order
    all_paths: List[List[int]]           # Root-to-leaf paths as token sequences

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_nodes": len(self.nodes),
            "num_paths": len(self.all_paths),
            "max_depth": max((n.depth for n in self.nodes.values()), default=0),
            "flattened_tokens": self.flattened_tokens,
            "all_paths": self.all_paths,
        }


@dataclass(frozen=True)
class TreeVerificationResult:
    """Result of target model verification over candidate tree."""
    accepted_token_sequence: List[int]
    accepted_path_node_ids: List[int]
    num_tokens_accepted: int
    bonus_token_id: Optional[int]
    effective_speedup_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted_tokens": self.accepted_token_sequence,
            "num_accepted": self.num_tokens_accepted,
            "bonus_token_id": self.bonus_token_id,
            "speedup_ratio": round(self.effective_speedup_ratio, 2),
        }


class SpeculativeTreeBuilder:
    """
    Speculative tree generator and target verifier.
    """

    def __init__(self, max_tree_nodes: int = 64, max_depth: int = 5) -> None:
        self.max_tree_nodes = max(4, int(max_tree_nodes))
        self.max_depth = max(1, int(max_depth))

    def build_tree_from_candidates(
        self,
        draft_branches: Sequence[Sequence[int]],
    ) -> SpeculativeTreeVerificationDAG:
        """
        Builds a unified tree from multiple draft candidate token sequences.
        Merges common prefixes to minimize redundant computation.
        """
        nodes: Dict[int, TreeNode] = {}
        # Root node representing prompt end
        root_node = TreeNode(node_id=0, token_id=-1, depth=0)
        nodes[0] = root_node
        node_counter = 1

        for branch in draft_branches:
            current_parent_id = 0
            for depth, tok in enumerate(branch[:self.max_depth], 1):
                if node_counter >= self.max_tree_nodes:
                    break

                # Check if child with same token already exists under current parent
                matching_child_id = None
                for cid in nodes[current_parent_id].child_ids:
                    if nodes[cid].token_id == tok:
                        matching_child_id = cid
                        break

                if matching_child_id is not None:
                    current_parent_id = matching_child_id
                else:
                    new_id = node_counter
                    node_counter += 1
                    child = TreeNode(
                        node_id=new_id,
                        token_id=tok,
                        depth=depth,
                        parent_id=current_parent_id,
                    )
                    nodes[new_id] = child
                    nodes[current_parent_id].child_ids.append(new_id)
                    current_parent_id = new_id

        # Flatten nodes in topological depth order
        sorted_nodes = sorted(nodes.values(), key=lambda n: (n.depth, n.node_id))
        id_to_idx = {n.node_id: i for i, n in enumerate(sorted_nodes)}
        n_total = len(sorted_nodes)

        # Build 2D tree causal attention mask
        # mask[i][j] = 1 if j is an ancestor of i (or j == i)
        mask = [[0] * n_total for _ in range(n_total)]
        for i, node in enumerate(sorted_nodes):
            # Traverse ancestors back to root
            curr = node
            while curr is not None:
                j = id_to_idx[curr.node_id]
                mask[i][j] = 1
                curr = nodes.get(curr.parent_id) if curr.parent_id is not None else None

        flattened_toks = [n.token_id for n in sorted_nodes]
        pos_offsets = [n.depth for n in sorted_nodes]

        # Extract all root-to-leaf paths
        all_paths: List[List[int]] = []
        leaves = [n for n in sorted_nodes if not n.child_ids and n.node_id != 0]

        for leaf in leaves:
            path: List[int] = []
            curr = leaf
            while curr is not None and curr.node_id != 0:
                path.append(curr.token_id)
                curr = nodes.get(curr.parent_id) if curr.parent_id is not None else None
            all_paths.append(list(reversed(path)))

        return SpeculativeTreeVerificationDAG(
            nodes=nodes,
            tree_attention_mask=mask,
            position_offsets=pos_offsets,
            flattened_tokens=flattened_toks,
            all_paths=all_paths,
        )

    def verify_tree_predictions(
        self,
        tree_dag: SpeculativeTreeVerificationDAG,
        target_model_predictions: Dict[int, int],  # node_id -> target_predicted_next_token
        bonus_token_sampler: Optional[int] = None,
    ) -> TreeVerificationResult:
        """
        Evaluates candidate paths against target model next-token predictions.
        Discovers the maximum length accepted sequence path.
        """
        best_path_tokens: List[int] = []
        best_path_nodes: List[int] = []

        # Find best accepted path by traversing tree from root
        def traverse(curr_node_id: int, current_tokens: List[int], current_nodes: List[int]) -> None:
            nonlocal best_path_tokens, best_path_nodes
            node = tree_dag.nodes[curr_node_id]

            if len(current_tokens) > len(best_path_tokens):
                best_path_tokens = list(current_tokens)
                best_path_nodes = list(current_nodes)

            # Check target model prediction at this node
            target_next = target_model_predictions.get(curr_node_id)
            if target_next is None:
                return

            for cid in node.child_ids:
                child = tree_dag.nodes[cid]
                # If child token matches target model prediction, accept and continue
                if child.token_id == target_next:
                    traverse(cid, current_tokens + [child.token_id], current_nodes + [cid])

        traverse(0, [], [])

        num_accepted = len(best_path_tokens)
        speedup = float(num_accepted + 1)  # Target forward pass verified all plus bonus

        return TreeVerificationResult(
            accepted_token_sequence=best_path_tokens,
            accepted_path_node_ids=best_path_nodes,
            num_tokens_accepted=num_accepted,
            bonus_token_id=bonus_token_sampler,
            effective_speedup_ratio=speedup,
        )
