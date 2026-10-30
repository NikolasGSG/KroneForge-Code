"""Cluster-Wide Cryptographic Rolling Hash Prefix Deduplicator for Mooncake.

Enables multi-instance zero-copy KV cache block reuse across multi-turn agentic
traces by computing causal chained cryptographic hashes and isolating cache-hit
prefixes from newly generated prompt suffixes.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from typing import Final, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CachedKvBlockEntry:
    """Metadata record for a deduplicated KV cache block resident in Mooncake."""

    block_hash: str
    block_index: int
    token_count: int
    tokens: List[int]
    memory_handle_key: int
    tier: str
    access_count: int
    timestamp_ms: float


@dataclass(frozen=True)
class PrefixMatchResult:
    """Result of searching the cluster registry for cached prompt prefixes."""

    matched_tokens_count: int
    unmatched_suffix_tokens: List[int]
    reused_block_hashes: List[str]
    reused_memory_keys: List[int]
    cache_hit_ratio: float


class HashPrefixDeduplicator:
    """Cluster-wide causal rolling hash prefix matcher for disaggregated KV caches."""

    def __init__(self, block_size: int = 16) -> None:
        self.block_size: Final[int] = block_size
        self._block_registry: dict[str, CachedKvBlockEntry] = {}
        self._root_salt: Final[bytes] = b"krone_mooncake_v4_prefix_salt"

    def compute_causal_block_hashes(
        self,
        tokens: Sequence[int],
    ) -> List[Tuple[str, List[int]]]:
        """Splits token sequence into fixed-size blocks and computes chained SHA-256 hashes.

        H_0 = SHA256(Salt || Block_0)
        H_i = SHA256(H_{i-1} || Block_i)
        """
        if not tokens:
            return []

        chained_hashes: List[Tuple[str, List[int]]] = []
        prev_hash = self._root_salt

        num_blocks = len(tokens) // self.block_size
        for b_idx in range(num_blocks):
            start = b_idx * self.block_size
            block_tokens = list(tokens[start : start + self.block_size])

            hasher = hashlib.sha256()
            hasher.update(prev_hash)
            for t in block_tokens:
                hasher.update(int(t).to_bytes(4, byteorder="little", signed=False))

            block_hash = hasher.hexdigest()
            chained_hashes.append((block_hash, block_tokens))
            prev_hash = block_hash.encode("ascii")

        return chained_hashes

    def register_block(
        self,
        block_hash: str,
        block_index: int,
        tokens: Sequence[int],
        memory_handle_key: int,
        tier: str = "HbmVram",
    ) -> None:
        """Registers a newly computed KV cache block into the cluster-wide deduplication registry."""
        entry = CachedKvBlockEntry(
            block_hash=block_hash,
            block_index=block_index,
            token_count=len(tokens),
            tokens=list(tokens),
            memory_handle_key=memory_handle_key,
            tier=tier,
            access_count=1,
            timestamp_ms=0.0,
        )
        self._block_registry[block_hash] = entry

    async def match_prefix(
        self,
        incoming_tokens: Sequence[int],
    ) -> PrefixMatchResult:
        """Asynchronously matches an incoming prompt sequence against registered KV blocks."""
        return await asyncio.to_thread(self._match_sync, incoming_tokens)

    def _match_sync(
        self,
        incoming_tokens: Sequence[int],
    ) -> PrefixMatchResult:
        total_tokens = len(incoming_tokens)
        if total_tokens == 0:
            return PrefixMatchResult(
                matched_tokens_count=0,
                unmatched_suffix_tokens=[],
                reused_block_hashes=[],
                reused_memory_keys=[],
                cache_hit_ratio=0.0,
            )

        chained = self.compute_causal_block_hashes(incoming_tokens)
        reused_hashes: List[str] = []
        reused_keys: List[int] = []
        matched_tokens = 0

        # Greedy longest prefix traversal: blocks must match contiguously from index 0
        for b_hash, b_tokens in chained:
            if b_hash in self._block_registry:
                entry = self._block_registry[b_hash]
                reused_hashes.append(b_hash)
                reused_keys.append(entry.memory_handle_key)
                matched_tokens += len(b_tokens)
            else:
                break

        suffix_tokens = list(incoming_tokens[matched_tokens:])
        hit_ratio = float(matched_tokens) / float(max(total_tokens, 1))

        return PrefixMatchResult(
            matched_tokens_count=matched_tokens,
            unmatched_suffix_tokens=suffix_tokens,
            reused_block_hashes=reused_hashes,
            reused_memory_keys=reused_keys,
            cache_hit_ratio=hit_ratio,
        )
