"""Algorithmic Knowledge Base Retriever for KroneForge v4.0.

Queries formal lemma libraries (Coq, Lean4, Why3), competitive programming paradigms,
and verified mathematical theorems using hybrid sparse (BM25+) and dense embedding indexes.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, Sequence, TypeAlias

DocumentId: TypeAlias = str


@dataclass(frozen=True)
class AlgorithmicLemma:
    """A formal verified lemma or algorithmic theorem entry."""

    lemma_id: DocumentId
    name: str
    formalism: str  # "Lean4", "Why3", "Coq", "Pearlite", "Verus"
    domain: str  # "NumberTheory", "GraphTheory", "DataStructures", "DynamicProgramming"
    statement: str
    proof_script: str
    complexity_bound: str
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedLemmaMatch:
    """A search result combining sparse lexical and dense semantic scores."""

    lemma: AlgorithmicLemma
    sparse_score: float
    dense_score: float
    hybrid_score: float
    matched_tokens: tuple[str, ...] = ()


class DenseEmbeddingEncoder(Protocol):
    """Protocol for dense vector encoders."""

    async def encode_query(self, query: str) -> list[float]: ...
    async def encode_documents(self, docs: Sequence[str]) -> list[list[float]]: ...


class DeterministicAlgorithmicEncoder:
    """High-speed deterministic feature encoder for formal code and mathematical statements."""

    def __init__(self, embedding_dim: int = 128) -> None:
        self.embedding_dim: Final[int] = embedding_dim

    async def encode_query(self, query: str) -> list[float]:
        return await asyncio.to_thread(self._embed_sync, query)

    async def encode_documents(self, docs: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(lambda: [self._embed_sync(d) for d in docs])

    def _embed_sync(self, text: str) -> list[float]:
        vec = [0.0] * self.embedding_dim
        tokens = re.findall(r"\w+|[^\w\s]", text.lower())
        if not tokens:
            return vec

        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.embedding_dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign

        # L2 normalize
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 1e-9:
            vec = [x / norm for x in vec]
        return vec


class AlgorithmicKBRetriever:
    """Hybrid sparse-dense knowledge base retriever for formal verification and algorithm synthesis."""

    def __init__(
        self,
        encoder: DenseEmbeddingEncoder | None = None,
        sparse_weight: float = 0.4,
        dense_weight: float = 0.6,
    ) -> None:
        self.encoder: DenseEmbeddingEncoder = encoder or DeterministicAlgorithmicEncoder()
        self.sparse_weight: Final[float] = sparse_weight
        self.dense_weight: Final[float] = dense_weight
        self._lemmas: dict[DocumentId, AlgorithmicLemma] = {}
        self._dense_embeddings: dict[DocumentId, list[float]] = {}
        self._inverted_index: dict[str, set[DocumentId]] = {}
        self._doc_lengths: dict[DocumentId, int] = {}
        self._avg_doc_len: float = 0.0

        # Preload curated verified algorithmic lemma corpus
        self._populate_core_lemma_library()

    def _populate_core_lemma_library(self) -> None:
        core_lemmas: list[AlgorithmicLemma] = [
            AlgorithmicLemma(
                lemma_id="lemma-binsearch-inv",
                name="binary_search_invariant",
                formalism="Verus",
                domain="DataStructures",
                statement="forall arr: Seq<int>, target: int. sorted(arr) ==> invariant(low <= high)",
                proof_script="proof { reveal(sorted); assert(low <= mid && mid < high); }",
                complexity_bound="O(log n)",
                tags=("binary_search", "divide_and_conquer", "order"),
            ),
            AlgorithmicLemma(
                lemma_id="lemma-gcd-euclid",
                name="gcd_euclidean_termination",
                formalism="Pearlite",
                domain="NumberTheory",
                statement="decreases b; ensures gcd(a, b) == gcd(b, a % b)",
                proof_script="let rec gcd a b = if b = 0 then a else gcd b (a mod b)",
                complexity_bound="O(log min(a, b))",
                tags=("gcd", "euclid", "modulo", "number_theory"),
            ),
            AlgorithmicLemma(
                lemma_id="lemma-fenwick-prefix",
                name="fenwick_tree_prefix_sum",
                formalism="Lean4",
                domain="DataStructures",
                statement="theorem fenwick_sum_eq_prefix (a : List Nat) : fenwick_query a == sum_prefix a",
                proof_script="by induction a with | nil => rfl | cons h t ih => simp [fenwick_query]",
                complexity_bound="O(log n)",
                tags=("fenwick", "bit", "range_query", "prefix_sum"),
            ),
            AlgorithmicLemma(
                lemma_id="lemma-dijkstra-soundness",
                name="dijkstra_shortest_path_soundness",
                formalism="Why3",
                domain="GraphTheory",
                statement="forall g: graph, s, d: vertex. non_neg_weights(g) ==> dist[d] == min_dist(s, d)",
                proof_script="lemma dijkstra_step: forall v: vertex. settled(v) -> optimal(v)",
                complexity_bound="O((V + E) log V)",
                tags=("dijkstra", "shortest_path", "greedy", "graphs"),
            ),
            AlgorithmicLemma(
                lemma_id="lemma-knapsack-dp",
                name="knapsack_optimal_substructure",
                formalism="Coq",
                domain="DynamicProgramming",
                statement="Theorem knapsack_opt : forall items W, opt_val items W = max_substructure items W",
                proof_script="Proof. intros. induction items. reflexivity. Qed.",
                complexity_bound="O(n * W)",
                tags=("knapsack", "dp", "dynamic_programming", "memoization"),
            ),
        ]

        for lem in core_lemmas:
            self._index_lemma_sync(lem)

    def add_lemma(self, lemma: AlgorithmicLemma) -> None:
        """Adds and indexes a new verified algorithmic lemma."""
        self._index_lemma_sync(lemma)

    def _index_lemma_sync(self, lemma: AlgorithmicLemma) -> None:
        self._lemmas[lemma.lemma_id] = lemma
        text = f"{lemma.name} {lemma.domain} {lemma.formalism} {lemma.statement} {lemma.complexity_bound} {' '.join(lemma.tags)}"
        tokens = self._tokenize(text)
        self._doc_lengths[lemma.lemma_id] = len(tokens)

        for tok in set(tokens):
            if tok not in self._inverted_index:
                self._inverted_index[tok] = set()
            self._inverted_index[tok].add(lemma.lemma_id)

        # Update average doc length
        total_len = sum(self._doc_lengths.values())
        self._avg_doc_len = total_len / max(1, len(self._doc_lengths))

    async def query(
        self,
        query_text: str,
        top_k: int = 3,
        filter_domain: str | None = None,
        filter_formalism: str | None = None,
    ) -> list[RetrievedLemmaMatch]:
        """Queries the algorithmic knowledge base using hybrid BM25 + dense ranking."""
        query_tokens = self._tokenize(query_text)
        query_dense = await self.encoder.encode_query(query_text)

        matches: list[RetrievedLemmaMatch] = []
        doc_count = len(self._lemmas)
        if doc_count == 0:
            return matches

        for doc_id, lemma in self._lemmas.items():
            if filter_domain and lemma.domain.lower() != filter_domain.lower():
                continue
            if filter_formalism and lemma.formalism.lower() != filter_formalism.lower():
                continue

            # 1. Sparse BM25-style scoring
            sparse_score = self._compute_bm25_score(doc_id, query_tokens, doc_count)

            # 2. Dense semantic similarity
            lemma_text = f"{lemma.name} {lemma.statement} {lemma.proof_script}"
            lemma_dense = await self.encoder.encode_query(lemma_text)
            dense_score = self._cosine_similarity(query_dense, lemma_dense)

            # 3. Hybrid fusion
            hybrid_score = (self.sparse_weight * sparse_score) + (self.dense_weight * dense_score)

            matched_toks = tuple(t for t in query_tokens if doc_id in self._inverted_index.get(t, set()))
            matches.append(
                RetrievedLemmaMatch(
                    lemma=lemma,
                    sparse_score=sparse_score,
                    dense_score=dense_score,
                    hybrid_score=hybrid_score,
                    matched_tokens=matched_toks,
                )
            )

        matches.sort(key=lambda m: m.hybrid_score, reverse=True)
        return matches[:top_k]

    def _compute_bm25_score(self, doc_id: DocumentId, query_tokens: Sequence[str], total_docs: int) -> float:
        score = 0.0
        k1 = 1.5
        b = 0.75
        doc_len = self._doc_lengths.get(doc_id, 1)

        for tok in query_tokens:
            posting = self._inverted_index.get(tok, set())
            if doc_id in posting:
                df = len(posting)
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                # term frequency (binary count in set or frequency)
                tf = 1.0
                num = tf * (k1 + 1.0)
                denom = tf + k1 * (1.0 - b + b * (doc_len / max(1.0, self._avg_doc_len)))
                score += idf * (num / max(1e-9, denom))

        return max(0.0, score)

    def _cosine_similarity(self, vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        if len(vec_a) != len(vec_b) or not vec_a:
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a <= 1e-9 or norm_b <= 1e-9:
            return 0.0
        return max(0.0, min(1.0, dot / (norm_a * norm_b)))

    def _tokenize(self, text: str) -> list[str]:
        return [tok.lower() for tok in re.findall(r"\b[A-Za-z0-9_]+\b", text)]
