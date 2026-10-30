"""
KroneForge v2.0 - BM25+ & Sublinear Term Frequency Sparse Text Engine
Feature Reference: Feature 115 (BM25+ & Sublinear Term Frequency Sparse Text Engine)

Provides high-performance lexical retrieval using BM25+ with delta lower-bound
normalization, sublinear term frequency scaling, and incremental inverted indices.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.rag.bm25_plus")


@dataclass
class BM25SearchResult:
    doc_id: str
    score: float


class SparseBM25PlusEngine:
    """
    BM25+ inverted index retrieval engine preventing severe length penalties
    on long source code modules and documentation files.
    """

    def __init__(
        self,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 1.0,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta

        self._doc_lengths: Dict[str, int] = {}
        self._doc_term_freqs: Dict[str, Dict[str, int]] = {}
        self._inverted_index: Dict[str, Set[str]] = collections.defaultdict(set)
        self._total_doc_length: int = 0
        self._lock = asyncio.Lock()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b[a-zA-Z0-9_\-\.]+\b", text.lower())

    @property
    def avg_doc_len(self) -> float:
        n = len(self._doc_lengths)
        return (self._total_doc_length / n) if n > 0 else 1.0

    async def add_document(self, doc_id: str, content: str) -> None:
        """Indexes a single document."""
        await self.add_documents([(doc_id, content)])

    async def add_documents(self, documents: List[Tuple[str, str]]) -> None:
        """Batch indexes multiple documents."""
        def _index_sync() -> None:
            for doc_id, text in documents:
                # Remove if existing
                if doc_id in self._doc_lengths:
                    self._remove_doc_sync(doc_id)

                tokens = self._tokenize(text)
                length = len(tokens)
                term_counts: Dict[str, int] = collections.defaultdict(int)

                for tok in tokens:
                    term_counts[tok] += 1
                    self._inverted_index[tok].add(doc_id)

                self._doc_lengths[doc_id] = length
                self._doc_term_freqs[doc_id] = term_counts
                self._total_doc_length += length

        async with self._lock:
            await asyncio.to_thread(_index_sync)

    def _remove_doc_sync(self, doc_id: str) -> None:
        old_len = self._doc_lengths.pop(doc_id, 0)
        self._total_doc_length -= old_len
        tf_map = self._doc_term_freqs.pop(doc_id, {})
        for term in tf_map:
            self._inverted_index[term].discard(doc_id)
            if not self._inverted_index[term]:
                self._inverted_index.pop(term, None)

    async def remove_document(self, doc_id: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._remove_doc_sync, doc_id)

    def _compute_idf(self, term: str) -> float:
        total_docs = len(self._doc_lengths)
        df = len(self._inverted_index.get(term, set()))
        if df == 0:
            return 0.0
        # Standard Lucene/BM25 IDF formula
        return math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))

    async def query(self, query_text: str, top_k: int = 10) -> List[BM25SearchResult]:
        """Calculates BM25+ scores across matching candidate documents."""
        def _score_sync() -> List[BM25SearchResult]:
            query_tokens = self._tokenize(query_text)
            if not query_tokens or not self._doc_lengths:
                return []

            candidate_docs: Set[str] = set()
            for q in query_tokens:
                candidate_docs.update(self._inverted_index.get(q, set()))

            scores: Dict[str, float] = collections.defaultdict(float)
            avgdl = self.avg_doc_len

            for q in query_tokens:
                idf = self._compute_idf(q)
                if idf <= 0.0:
                    continue

                for doc_id in self._inverted_index.get(q, set()):
                    tf = self._doc_term_freqs[doc_id].get(q, 0)
                    doc_len = self._doc_lengths[doc_id]

                    # BM25+ formula: TF * (k1 + 1) / (TF + k1 * (1 - b + b * (|D| / avgdl))) + delta
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                    term_score = (tf * (self.k1 + 1.0) / denom) + self.delta
                    scores[doc_id] += idf * term_score

            sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            return [BM25SearchResult(doc_id=did, score=sc) for did, sc in sorted_docs[:top_k]]

        async with self._lock:
            return await asyncio.to_thread(_score_sync)
