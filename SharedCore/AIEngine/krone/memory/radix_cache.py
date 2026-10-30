import time
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any

logger = logging.getLogger("RadixCache")

@dataclass
class RadixNode:
    node_id: str
    tokens: List[int]
    kv_block_id: Optional[int]
    children: Dict[int, 'RadixNode'] = field(default_factory=dict)
    parent: Optional['RadixNode'] = None
    ref_count: int = 0
    last_accessed: float = field(default_factory=time.time)

@dataclass
class PrefixMatchResult:
    matched_tokens_count: int
    reusable_kv_blocks: List[int]
    unmatched_tokens: List[int]
    matched_nodes: List[RadixNode]

class RadixKVCacheTree:
    """
    KroneForge v2.0 Radix Tree Context KV-Cache Deduplication (Feature 13).
    Caches and shares identical prompt token prefixes (system instructions,
    tool definitions, shared multi-turn contexts) across concurrent requests,
    eliminating redundant prefill computations and VRAM duplications.
    """

    def __init__(self, max_cached_blocks: int = 16384):
        self.max_cached_blocks = max_cached_blocks
        self._next_node_id = 0
        self.root = self._create_node([], None, None)
        self._total_cached_blocks = 0
        self._stats = {
            "total_queries": 0,
            "prefix_hits": 0,
            "tokens_saved": 0,
            "tokens_evaluated": 0
        }

    def _create_node(self, tokens: List[int], kv_block_id: Optional[int], parent: Optional[RadixNode]) -> RadixNode:
        self._next_node_id += 1
        return RadixNode(
            node_id=f"node_{self._next_node_id}",
            tokens=tokens,
            kv_block_id=kv_block_id,
            parent=parent,
            last_accessed=time.time()
        )

    def match_prefix(self, token_sequence: List[int]) -> PrefixMatchResult:
        """
        Traverses the radix tree to find the longest matching prefix for the incoming token sequence.
        Returns reusable KV cache blocks and remaining tokens that must be computed.
        """
        self._stats["total_queries"] += 1
        curr = self.root
        matched_tokens_count = 0
        reusable_kv_blocks = []
        matched_nodes = []
        idx = 0

        while idx < len(token_sequence):
            first_tok = token_sequence[idx]
            if first_tok not in curr.children:
                break

            child = curr.children[first_tok]
            child_tokens = child.tokens
            match_len = 0

            # Match as many tokens as possible in child node
            while (idx + match_len < len(token_sequence) and 
                   match_len < len(child_tokens) and 
                   token_sequence[idx + match_len] == child_tokens[match_len]):
                match_len += 1

            if match_len == len(child_tokens):
                # Full child match: advance cursor and traverse deeper
                idx += match_len
                matched_tokens_count += match_len
                curr = child
                child.last_accessed = time.time()
                child.ref_count += 1
                matched_nodes.append(child)
                if child.kv_block_id is not None:
                    reusable_kv_blocks.append(child.kv_block_id)
            else:
                # Partial match inside edge: cannot advance further without split
                break

        unmatched = token_sequence[idx:]
        self._stats["tokens_saved"] += matched_tokens_count
        self._stats["tokens_evaluated"] += len(unmatched)
        if matched_tokens_count > 0:
            self._stats["prefix_hits"] += 1

        return PrefixMatchResult(
            matched_tokens_count=matched_tokens_count,
            reusable_kv_blocks=reusable_kv_blocks,
            unmatched_tokens=unmatched,
            matched_nodes=matched_nodes
        )

    def insert(self, token_sequence: List[int], kv_blocks: List[int]):
        """
        Inserts a newly evaluated token sequence and its corresponding KV blocks into the tree.
        Performs node splitting when branches diverge.
        """
        if not token_sequence or len(token_sequence) != len(kv_blocks):
            return

        curr = self.root
        idx = 0

        while idx < len(token_sequence):
            first_tok = token_sequence[idx]
            if first_tok not in curr.children:
                # Leaf insertion: create child for remaining tokens
                new_child = self._create_node(
                    token_sequence[idx:],
                    kv_blocks[-1] if kv_blocks else None,
                    curr
                )
                curr.children[first_tok] = new_child
                self._total_cached_blocks += 1
                return

            child = curr.children[first_tok]
            child_tokens = child.tokens
            match_len = 0

            while (idx + match_len < len(token_sequence) and 
                   match_len < len(child_tokens) and 
                   token_sequence[idx + match_len] == child_tokens[match_len]):
                match_len += 1

            if match_len == len(child_tokens):
                # Exact edge match: descend into child
                idx += match_len
                curr = child
            else:
                # Partial edge match: split child node
                # 1. Create intermediate node for shared prefix
                split_node = self._create_node(
                    child_tokens[:match_len],
                    kv_blocks[idx + match_len - 1] if idx + match_len <= len(kv_blocks) else None,
                    curr
                )
                curr.children[first_tok] = split_node

                # 2. Re-parent existing child with remaining suffix
                child.tokens = child_tokens[match_len:]
                child.parent = split_node
                split_node.children[child.tokens[0]] = child

                # 3. Create new sibling branch for remaining inserted tokens
                if idx + match_len < len(token_sequence):
                    new_branch = self._create_node(
                        token_sequence[idx + match_len:],
                        kv_blocks[-1] if kv_blocks else None,
                        split_node
                    )
                    split_node.children[new_branch.tokens[0]] = new_branch
                    self._total_cached_blocks += 1

                return

    def release_nodes(self, nodes: List[RadixNode]):
        """Decrements reference counters when a generation query completes."""
        for n in nodes:
            n.ref_count = max(0, n.ref_count - 1)

    def evict_lru(self, target_free_blocks: int) -> int:
        """
        Evicts unreferenced leaf nodes with oldest access timestamps to free KV blocks.
        """
        evicted = 0
        leaves = []

        def collect_unreferenced_leaves(node: RadixNode):
            if not node.children and node.ref_count == 0 and node != self.root:
                leaves.append(node)
            for child in node.children.values():
                collect_unreferenced_leaves(child)

        collect_unreferenced_leaves(self.root)
        leaves.sort(key=lambda n: n.last_accessed)

        for leaf in leaves:
            if evicted >= target_free_blocks:
                break
            if leaf.parent and leaf.tokens:
                leaf.parent.children.pop(leaf.tokens[0], None)
                evicted += 1
                self._total_cached_blocks = max(0, self._total_cached_blocks - 1)

        return evicted

    def get_metrics(self) -> Dict[str, Any]:
        """Returns prefix deduplication efficiency metrics."""
        total_q = max(1, self._stats["total_queries"])
        hit_rate = round((self._stats["prefix_hits"] / total_q) * 100, 2)
        total_toks = self._stats["tokens_saved"] + self._stats["tokens_evaluated"]
        compression_ratio = round(self._stats["tokens_saved"] / max(1, total_toks), 4)

        return {
            "cached_blocks_count": self._total_cached_blocks,
            "prefix_hit_rate_pct": hit_rate,
            "tokens_saved": self._stats["tokens_saved"],
            "tokens_evaluated": self._stats["tokens_evaluated"],
            "vram_compression_ratio": compression_ratio
        }
