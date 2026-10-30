"""
Hybrid Dense-Sparse Vector Retriever and BM25 Fusion Engine.
Feature 45: Multi-stage RAG retrieval engine combining dense vector cosine similarity
with sparse Okapi BM25 lexical ranking via Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.rag.vector_retriever")


@dataclass
class DocumentChunk:
    chunk_id: str
    file_path: str
    line_start: int
    line_end: int
    content: str
    symbol_name: Optional[str] = None
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    dense_score: float
    sparse_score: float
    rrf_score: float
    combined_score: float
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "file_path": self.chunk.file_path,
            "line_start": self.chunk.line_start,
            "line_end": self.chunk.line_end,
            "symbol_name": self.chunk.symbol_name,
            "content": self.chunk.content,
            "dense_score": round(self.dense_score, 4),
            "sparse_score": round(self.sparse_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "combined_score": round(self.combined_score, 4),
            "rank": self.rank,
        }


class BM25Index:
    """Okapi BM25 sparse indexer with token length normalization."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_lengths: Dict[str, int] = {}
        self.doc_term_freqs: Dict[str, Counter[str]] = {}
        self.doc_frequencies: Dict[str, int] = defaultdict(int)
        self.total_docs: int = 0
        self.avg_doc_len: float = 0.0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Extracts normalized alphanumeric tokens."""
        return [t.lower() for t in re.findall(r"\w+", text) if len(t) > 1]

    def add_document(self, doc_id: str, text: str) -> None:
        tokens = self.tokenize(text)
        doc_len = len(tokens)
        self.doc_lengths[doc_id] = doc_len
        tf = Counter(tokens)
        self.doc_term_freqs[doc_id] = tf

        for term in tf.keys():
            self.doc_frequencies[term] += 1

        self.total_docs += 1
        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / self.total_docs if self.total_docs > 0 else 0.0

    def remove_document(self, doc_id: str) -> None:
        if doc_id not in self.doc_lengths:
            return
        tf = self.doc_term_freqs.pop(doc_id, Counter())
        del self.doc_lengths[doc_id]
        for term in tf.keys():
            self.doc_frequencies[term] = max(0, self.doc_frequencies[term] - 1)
        self.total_docs -= 1
        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / self.total_docs if self.total_docs > 0 else 0.0

    def score(self, query_tokens: List[str], doc_id: str) -> float:
        """Calculates BM25 score for a document given query tokens."""
        if doc_id not in self.doc_term_freqs:
            return 0.0

        doc_len = self.doc_lengths.get(doc_id, 0)
        tf_dict = self.doc_term_freqs[doc_id]
        score = 0.0

        for term in query_tokens:
            if term not in tf_dict:
                continue

            tf = tf_dict[term]
            df = self.doc_frequencies.get(term, 0)
            # Standard Lucene/BM25 IDF formula
            idf = math.log(1.0 + (self.total_docs - df + 0.5) / (df + 0.5))
            num = tf * (self.k1 + 1.0)
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / (self.avg_doc_len or 1.0)))
            score += idf * (num / denom)

        return score


class HybridVectorRetriever:
    """
    Combines dense neural embeddings and sparse BM25 scoring with
    Reciprocal Rank Fusion (RRF) for optimal codebase context retrieval.
    """

    def __init__(
        self,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> None:
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k

        self._chunks: Dict[str, DocumentChunk] = {}
        self._bm25 = BM25Index()
        self._lock = asyncio.Lock()

    async def add_chunk(self, chunk: DocumentChunk) -> None:
        """Indexes a document chunk into both dense and sparse storage."""
        async with self._lock:
            self._chunks[chunk.chunk_id] = chunk
            self._bm25.add_document(chunk.chunk_id, chunk.content)

    async def add_chunks_batch(self, chunks: List[DocumentChunk]) -> None:
        """Batch indexes multiple code chunks."""
        async with self._lock:
            for c in chunks:
                self._chunks[c.chunk_id] = c
                self._bm25.add_document(c.chunk_id, c.content)

    async def remove_chunk(self, chunk_id: str) -> None:
        """Removes a chunk from dense and sparse indices."""
        async with self._lock:
            self._chunks.pop(chunk_id, None)
            self._bm25.remove_document(chunk_id)

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a, b in zip(vec_a, vec_b)))  # sum(a*a)
        norm_b = math.sqrt(sum(b * b for a, b in zip(vec_a, vec_b)))  # sum(b*b)
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _dense_search_sync(
        self,
        query_embedding: List[float],
        top_k: int,
    ) -> List[Tuple[str, float]]:
        scores: List[Tuple[str, float]] = []
        q_norm = math.sqrt(sum(x * x for x in query_embedding))
        if q_norm == 0.0:
            return []

        for cid, chunk in self._chunks.items():
            if chunk.embedding is None or len(chunk.embedding) != len(query_embedding):
                continue
            dot = sum(a * b for a, b in zip(query_embedding, chunk.embedding))
            c_norm = math.sqrt(sum(x * x for x in chunk.embedding))
            if c_norm > 0.0:
                sim = dot / (q_norm * c_norm)
                scores.append((cid, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def _sparse_search_sync(
        self,
        query_text: str,
        top_k: int,
    ) -> List[Tuple[str, float]]:
        tokens = BM25Index.tokenize(query_text)
        if not tokens:
            return []

        scores: List[Tuple[str, float]] = []
        for cid in self._chunks.keys():
            s = self._bm25.score(tokens, cid)
            if s > 0.0:
                scores.append((cid, s))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    async def search(
        self,
        query_text: str,
        query_embedding: Optional[List[float]] = None,
        top_k: int = 10,
    ) -> List[RetrievalResult]:
        """
        Executes hybrid search across dense embeddings and BM25 tokens,
        merging rankings using Reciprocal Rank Fusion (RRF).
        """
        async with self._lock:
            # 1. Sparse BM25 retrieval
            sparse_ranked = await asyncio.to_thread(self._sparse_search_sync, query_text, top_k * 2)

            # 2. Dense semantic retrieval
            dense_ranked: List[Tuple[str, float]] = []
            if query_embedding:
                dense_ranked = await asyncio.to_thread(self._dense_search_sync, query_embedding, top_k * 2)

            # 3. Reciprocal Rank Fusion
            rrf_scores: Dict[str, float] = defaultdict(float)
            dense_map: Dict[str, float] = dict(dense_ranked)
            sparse_map: Dict[str, float] = dict(sparse_ranked)

            # Score dense ranks
            for rank_idx, (cid, _) in enumerate(dense_ranked):
                rank = rank_idx + 1
                rrf_scores[cid] += self.dense_weight * (1.0 / (self.rrf_k + rank))

            # Score sparse ranks
            for rank_idx, (cid, _) in enumerate(sparse_ranked):
                rank = rank_idx + 1
                rrf_scores[cid] += self.sparse_weight * (1.0 / (self.rrf_k + rank))

            # Sort candidate IDs by fused RRF score
            sorted_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

            results: List[RetrievalResult] = []
            for rank_pos, (cid, rrf) in enumerate(sorted_candidates):
                chunk = self._chunks.get(cid)
                if not chunk:
                    continue

                d_score = dense_map.get(cid, 0.0)
                s_score = sparse_map.get(cid, 0.0)
                combined = (self.dense_weight * d_score) + (self.sparse_weight * s_score)

                results.append(
                    RetrievalResult(
                        chunk=chunk,
                        dense_score=d_score,
                        sparse_score=s_score,
                        rrf_score=rrf,
                        combined_score=combined,
                        rank=rank_pos + 1,
                    )
                )

            return results
