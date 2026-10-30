"""
High-Speed BM25+ Lexical Indexer with Symbol-Aware Tokenization.
Feature: Fast exact symbol, error string, identifier, and path lookup
pairing with dense vector embeddings.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class BM25Hit:
    doc_id: str
    score: float
    matched_terms: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


class BM25LexicalIndex:
    """
    Enhanced Okapi BM25+ inverted indexer optimized for codebases.
    Preserves exact symbols, handles CamelCase/snake_case splitting,
    and supports sub-linear term frequency saturation.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, delta: float = 1.0) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta

        self.doc_lengths: Dict[str, int] = {}
        self.doc_term_freqs: Dict[str, Counter[str]] = {}
        self.inverted_index: Dict[str, Set[str]] = defaultdict(set)
        self.doc_metadata: Dict[str, Dict[str, Any]] = {}
        self.doc_contents: Dict[str, str] = {}
        self.total_docs: int = 0
        self.avg_doc_len: float = 0.0

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        """
        Symbol-aware tokenization:
        Splits CamelCase, snake_case, paths, and retains compound terms.
        """
        raw_tokens = re.findall(r"[A-Za-z0-9_\-\.\:\/]+", text)
        result: List[str] = []

        for tok in raw_tokens:
            clean = tok.lower()
            if len(clean) > 1:
                result.append(clean)

            # Split snake_case / kebab-case
            subparts = re.split(r"[_\-\.\:\/]+", tok)
            for part in subparts:
                if len(part) > 1:
                    result.append(part.lower())

            # Split CamelCase: UserProfile -> User, Profile
            camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+", tok)
            for cp in camel_parts:
                if len(cp) > 1:
                    result.append(cp.lower())

        return result

    def add_document(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Indexes a document into the inverted index."""
        tokens = self.tokenize(text)
        doc_len = len(tokens)

        self.doc_lengths[doc_id] = doc_len
        tf = Counter(tokens)
        self.doc_term_freqs[doc_id] = tf
        self.doc_metadata[doc_id] = metadata or {}
        self.doc_contents[doc_id] = text

        for term in tf.keys():
            self.inverted_index[term].add(doc_id)

        self.total_docs += 1
        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / self.total_docs if self.total_docs > 0 else 0.0

    def remove_document(self, doc_id: str) -> None:
        """Removes a document from the inverted index."""
        if doc_id not in self.doc_lengths:
            return

        del self.doc_lengths[doc_id]
        tf = self.doc_term_freqs.pop(doc_id, Counter())
        self.doc_metadata.pop(doc_id, None)
        self.doc_contents.pop(doc_id, None)

        for term in tf.keys():
            if term in self.inverted_index:
                self.inverted_index[term].discard(doc_id)
                if not self.inverted_index[term]:
                    del self.inverted_index[term]

        self.total_docs -= 1
        total_len = sum(self.doc_lengths.values())
        self.avg_doc_len = total_len / self.total_docs if self.total_docs > 0 else 0.0

    def search(self, query: str, top_k: int = 20) -> List[BM25Hit]:
        """
        Executes Okapi BM25+ scoring for query terms across the inverted index.
        """
        query_tokens = self.tokenize(query)
        if not query_tokens or self.total_docs == 0:
            return []

        doc_scores: Dict[str, float] = defaultdict(float)
        matched_terms: Dict[str, List[str]] = defaultdict(list)

        for term in query_tokens:
            if term not in self.inverted_index:
                continue

            posting_list = self.inverted_index[term]
            df = len(posting_list)

            # IDF computation with Robertson-Spärck Jones formula
            idf = math.log(1.0 + (self.total_docs - df + 0.5) / (df + 0.5))
            if idf <= 0.0:
                idf = 0.01

            for doc_id in posting_list:
                tf = self.doc_term_freqs[doc_id].get(term, 0)
                doc_len = self.doc_lengths.get(doc_id, 1)

                # BM25+ term frequency saturation with delta floor
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / (self.avg_doc_len or 1.0)))
                term_score = idf * (((tf * (self.k1 + 1.0)) / denom) + self.delta)

                doc_scores[doc_id] += term_score
                matched_terms[doc_id].append(term)

        # Sort descending by score
        sorted_docs = sorted(doc_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        hits: List[BM25Hit] = []
        for doc_id, score in sorted_docs:
            hits.append(BM25Hit(
                doc_id=doc_id,
                score=round(score, 4),
                matched_terms=matched_terms[doc_id],
                metadata=self.doc_metadata.get(doc_id, {}),
            ))

        return hits

    def get_content(self, doc_id: str) -> Optional[str]:
        return self.doc_contents.get(doc_id)

    def clear(self) -> None:
        self.doc_lengths.clear()
        self.doc_term_freqs.clear()
        self.inverted_index.clear()
        self.doc_metadata.clear()
        self.doc_contents.clear()
        self.total_docs = 0
        self.avg_doc_len = 0.0
