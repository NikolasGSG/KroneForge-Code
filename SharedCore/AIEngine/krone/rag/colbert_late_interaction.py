"""
ColBERTv2 Multi-Vector Late-Interaction Token-Level MaxSim Engine.

Implements token-level multi-vector retrieval with the late-interaction MaxSim operator:
    Score(Q, D) = sum_{q in Q} max_{d in D} (q · d)
Preserves fine-grained contextual token representations (e.g. 128-dim vectors) without
collapsing passage information into a single dense vector.
Provides explainable query-to-document token alignment heatmaps.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("krone.rag.colbert_late_interaction")


@dataclass(frozen=True)
class TokenAlignment:
    """Explains which document token provided maximum similarity for a query token."""
    query_token_index: int
    matched_doc_token_index: int
    similarity_score: float
    query_token_text: Optional[str] = None
    matched_doc_token_text: Optional[str] = None


@dataclass(frozen=True)
class MaxSimResult:
    """Outcome of ColBERT MaxSim late interaction scoring for a document."""
    doc_id: str
    total_score: float
    normalized_score: float
    token_alignments: List[TokenAlignment]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "total_score": round(self.total_score, 4),
            "normalized_score": round(self.normalized_score, 4),
            "top_alignments": [
                {
                    "q_idx": a.query_token_index,
                    "d_idx": a.matched_doc_token_index,
                    "sim": round(a.similarity_score, 4),
                    "q_text": a.query_token_text,
                    "d_text": a.matched_doc_token_text,
                }
                for a in self.token_alignments[:10]
            ],
        }


class ColBERTLateInteractionEngine:
    """
    Token-level late interaction scoring engine.
    
    Operates on collections of normalized multi-vector embeddings
    where each query and document is represented as an array of token vectors.
    """

    def __init__(self, vector_dim: int = 128) -> None:
        self.vector_dim = max(16, int(vector_dim))

    @staticmethod
    def dot_product(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        """Calculates inner dot product between two unit-normalized vectors."""
        return sum(a * b for a, b in zip(vec_a, vec_b))

    def compute_maxsim(
        self,
        doc_id: str,
        query_token_vectors: Sequence[Sequence[float]],
        doc_token_vectors: Sequence[Sequence[float]],
        query_tokens_text: Optional[Sequence[str]] = None,
        doc_tokens_text: Optional[Sequence[str]] = None,
    ) -> MaxSimResult:
        """
        Computes ColBERT MaxSim operator:
          Score = sum_{q in Q} max_{d in D} (q . d)
        """
        if not query_token_vectors or not doc_token_vectors:
            return MaxSimResult(
                doc_id=doc_id,
                total_score=0.0,
                normalized_score=0.0,
                token_alignments=[],
            )

        total_score = 0.0
        alignments: List[TokenAlignment] = []

        # For every query token embedding q_i
        for q_idx, q_vec in enumerate(query_token_vectors):
            max_sim = -float("inf")
            best_d_idx = 0

            # Scan all document token embeddings d_j to find maximum similarity
            for d_idx, d_vec in enumerate(doc_token_vectors):
                sim = self.dot_product(q_vec, d_vec)
                if sim > max_sim:
                    max_sim = sim
                    best_d_idx = d_idx

            total_score += max_sim

            alignments.append(
                TokenAlignment(
                    query_token_index=q_idx,
                    matched_doc_token_index=best_d_idx,
                    similarity_score=max_sim,
                    query_token_text=query_tokens_text[q_idx] if query_tokens_text and q_idx < len(query_tokens_text) else None,
                    matched_doc_token_text=doc_tokens_text[best_d_idx] if doc_tokens_text and best_d_idx < len(doc_tokens_text) else None,
                )
            )

        # Normalize score by number of query tokens
        num_q = max(1, len(query_token_vectors))
        normalized = total_score / num_q

        return MaxSimResult(
            doc_id=doc_id,
            total_score=total_score,
            normalized_score=normalized,
            token_alignments=alignments,
        )

    def rerank_passages(
        self,
        query_token_vectors: Sequence[Sequence[float]],
        candidate_docs: Sequence[Tuple[str, Sequence[Sequence[float]]]],
        query_tokens_text: Optional[Sequence[str]] = None,
    ) -> List[MaxSimResult]:
        """
        Scores and ranks candidate document passages using MaxSim.
        Returns results sorted descending by relevance score.
        """
        results: List[MaxSimResult] = []

        for doc_id, doc_vectors in candidate_docs:
            res = self.compute_maxsim(
                doc_id=doc_id,
                query_token_vectors=query_token_vectors,
                doc_token_vectors=doc_vectors,
                query_tokens_text=query_tokens_text,
            )
            results.append(res)

        results.sort(key=lambda r: r.total_score, reverse=True)
        return results

    @staticmethod
    def l2_normalize(vector: Sequence[float]) -> List[float]:
        """Normalizes vector to unit Euclidean length."""
        norm_sq = sum(x * x for x in vector)
        if norm_sq < 1e-12:
            return list(vector)
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return [x * inv_norm for x in vector]
