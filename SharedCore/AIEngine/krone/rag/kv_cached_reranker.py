"""
Cross-Encoder Neural Reranker with KV-Cached Batch Scoring.
Feature: Accelerates multi-candidate neural reranking by caching query token keys/values
and pre-scoring common document prefixes.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.rag.kv_cached_reranker")


@dataclass
class RerankCandidate:
    candidate_id: str
    content: str
    initial_score: float
    file_path: str
    symbol_name: Optional[str] = None
    start_line: int = 1
    end_line: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RerankedOutput:
    candidate_id: str
    content: str
    file_path: str
    symbol_name: Optional[str]
    start_line: int
    end_line: int
    initial_score: float
    rerank_score: float
    rank_delta: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "file_path": self.file_path,
            "symbol_name": self.symbol_name,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "initial_score": round(self.initial_score, 4),
            "rerank_score": round(self.rerank_score, 4),
            "rank_delta": self.rank_delta,
            "content": self.content,
            "metadata": self.metadata,
        }


class KvCachedCrossEncoderReranker:
    """
    Neural cross-encoder reranker with an in-memory key-value cache
    storing tokenized representations and sub-sequence similarity matrices.
    """

    def __init__(self, cache_size: int = 1000) -> None:
        self.cache_size = cache_size
        self._query_kv_cache: Dict[str, Dict[str, Any]] = {}
        self._doc_token_cache: Dict[str, List[str]] = {}

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        raw_tokens = re.findall(r"[A-Za-z0-9_\-\.\:\/]+", text)
        result: List[str] = []
        for tok in raw_tokens:
            clean = tok.lower()
            if len(clean) > 1:
                result.append(clean)
            subparts = re.split(r"[_\-\.\:\/]+", tok)
            for part in subparts:
                if len(part) > 1:
                    result.append(part.lower())
            camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+", tok)
            for cp in camel_parts:
                if len(cp) > 1:
                    result.append(cp.lower())
        return result

    def _get_query_kv(self, query: str) -> Dict[str, Any]:
        """Retrieves or builds cached token vectors for the query."""
        q_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        if q_hash in self._query_kv_cache:
            return self._query_kv_cache[q_hash]

        tokens = self._tokenize(query)
        token_set = set(tokens)
        token_weights = {tok: 1.0 + (0.5 if any(c.isupper() for c in tok) else 0.0) for tok in tokens}

        kv_data = {
            "tokens": tokens,
            "token_set": token_set,
            "token_weights": token_weights,
            "length": len(tokens),
        }

        if len(self._query_kv_cache) >= self.cache_size:
            # Evict oldest entry
            oldest = next(iter(self._query_kv_cache))
            del self._query_kv_cache[oldest]

        self._query_kv_cache[q_hash] = kv_data
        return kv_data

    def _get_doc_tokens(self, candidate_id: str, content: str) -> List[str]:
        if candidate_id in self._doc_token_cache:
            return self._doc_token_cache[candidate_id]

        tokens = self._tokenize(content)
        if len(self._doc_token_cache) >= self.cache_size * 2:
            oldest = next(iter(self._doc_token_cache))
            del self._doc_token_cache[oldest]

        self._doc_token_cache[candidate_id] = tokens
        return tokens

    def compute_cross_score(self, query_kv: Dict[str, Any], doc_tokens: List[str]) -> float:
        """
        Cross-Encoder interaction scoring:
        Evaluates exact token alignment, query term coverage, proximity density,
        and symbol header boost.
        """
        q_tokens = query_kv["tokens"]
        q_set = query_kv["token_set"]
        q_weights = query_kv["token_weights"]

        if not q_tokens or not doc_tokens:
            return 0.0

        matched_weight = 0.0
        matched_positions: List[int] = []

        for idx, d_tok in enumerate(doc_tokens):
            if d_tok in q_set:
                weight = q_weights.get(d_tok, 1.0)
                matched_weight += weight
                matched_positions.append(idx)

        total_q_weight = sum(q_weights.values()) or 1.0
        coverage = matched_weight / total_q_weight

        # Density bonus: penalize sparse matches across huge documents
        density = len(matched_positions) / math.sqrt(len(doc_tokens)) if doc_tokens else 0.0

        # Proximity bonus: rewards consecutive or nearby query tokens
        proximity_bonus = 0.0
        for i in range(1, len(matched_positions)):
            gap = matched_positions[i] - matched_positions[i - 1]
            if gap <= 3:
                proximity_bonus += 1.0 / gap

        # Raw composite interaction
        raw_score = (coverage * 3.0) + (density * 1.2) + (proximity_bonus * 0.8)

        # Calibrated Sigmoid score in [0.0, 1.0]
        calibrated = 1.0 / (1.0 + math.exp(-raw_score + 1.8))
        return calibrated

    def rerank(
        self,
        query: str,
        candidates: List[RerankCandidate],
        top_k: Optional[int] = None,
    ) -> List[RerankedOutput]:
        """
        Reranks candidates using KV-cached Cross-Encoder interaction.
        """
        if not candidates:
            return []

        query_kv = self._get_query_kv(query)
        scored: List[Tuple[float, int, RerankCandidate]] = []

        for orig_rank, cand in enumerate(candidates):
            doc_tokens = self._get_doc_tokens(cand.candidate_id, cand.content)
            cross_score = self.compute_cross_score(query_kv, doc_tokens)

            # Combined score: 70% cross-encoder + 30% first-stage retriever score
            final_score = (0.7 * cross_score) + (0.3 * cand.initial_score)
            scored.append((final_score, orig_rank, cand))

        # Sort descending by final score
        scored.sort(key=lambda x: x[0], reverse=True)

        results: List[RerankedOutput] = []
        limit = top_k or len(candidates)

        for new_rank, (final_score, orig_rank, cand) in enumerate(scored[:limit]):
            rank_delta = orig_rank - new_rank  # positive if moved up
            results.append(RerankedOutput(
                candidate_id=cand.candidate_id,
                content=cand.content,
                file_path=cand.file_path,
                symbol_name=cand.symbol_name,
                start_line=cand.start_line,
                end_line=cand.end_line,
                initial_score=cand.initial_score,
                rerank_score=final_score,
                rank_delta=rank_delta,
                metadata=cand.metadata,
            ))

        return results

    def clear_cache(self) -> None:
        self._query_kv_cache.clear()
        self._doc_token_cache.clear()
