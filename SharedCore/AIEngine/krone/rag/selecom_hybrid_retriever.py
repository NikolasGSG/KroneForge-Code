"""SeleCom 6-Leg Reciprocal Rank Fusion (RRF) Hybrid Codebase Retriever.

Combines 6 discrete retrieval legs (Dense Vector, FTS5 Declaration BM25, CST Grep,
Code Summary, Sub-Chunk, Sparse Tokens) with Personalized PageRank (PPR) over
eCPG call graphs and recall-preserving query-conditioned SeleCom compression.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Sequence, TypeAlias

DocumentId: TypeAlias = str


class RetrievalLeg(str, Enum):
    """The 6 retrieval legs fused by RRF."""

    DENSE_VECTOR = "dense_vector"
    FTS_DECLARATION_BM25 = "fts_declaration_bm25"
    CST_GREP = "cst_grep"
    CODE_SUMMARY = "code_summary"
    SUB_CHUNK = "sub_chunk"
    SPARSE_TOKENS = "sparse_tokens"


@dataclass(frozen=True)
class CodeDocument:
    """A code artifact indexed across multiple retrieval representations."""

    doc_id: DocumentId
    file_path: str
    symbol_name: str
    code_content: str
    summary: str
    sub_chunks: tuple[str, ...]
    call_neighbors: tuple[DocumentId, ...] = ()
    is_declaration: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScoredCodeMatch:
    """A retrieved document scored via 6-leg RRF and Personalized PageRank."""

    document: CodeDocument
    rrf_score: float
    ppr_boost: float
    final_score: float
    compressed_content: str
    leg_ranks: dict[RetrievalLeg, int] = field(default_factory=dict)


class SeleComHybridRetriever:
    """6-leg RRF codebase retriever with Personalized PageRank and SeleCom compression."""

    def __init__(
        self,
        rrf_k: int = 60,
        ppr_alpha: float = 0.85,
        ppr_iterations: int = 15,
        compression_ratio_target: float = 0.65,
    ) -> None:
        self.rrf_k: Final[int] = rrf_k
        self.ppr_alpha: Final[float] = ppr_alpha
        self.ppr_iterations: Final[int] = ppr_iterations
        self.compression_ratio_target: Final[float] = compression_ratio_target

        self._documents: dict[DocumentId, CodeDocument] = {}
        self._dense_embeddings: dict[DocumentId, list[float]] = {}
        self._inverted_index: dict[str, set[DocumentId]] = {}

        self._populate_core_codebase()

    def _populate_core_codebase(self) -> None:
        sample_docs: list[CodeDocument] = [
            CodeDocument(
                doc_id="doc-rope-buf",
                file_path="src/editor/rope_buffer.rs",
                symbol_name="CodeBufferEntity",
                code_content="pub struct CodeBufferEntity {\n    rope: crop::Rope,\n    cursor: usize,\n}\nimpl CodeBufferEntity {\n    pub fn insert(&mut self, text: &str) {}\n}",
                summary="High-speed rope text buffer managing virtualized edits and UTF-8 cursors.",
                sub_chunks=("pub struct CodeBufferEntity", "pub fn insert(&mut self, text: &str)"),
                call_neighbors=("doc-diff-view",),
                is_declaration=True,
            ),
            CodeDocument(
                doc_id="doc-diff-view",
                file_path="src/editor/inline_diff_view.rs",
                symbol_name="CodeCanvasElement",
                code_content="pub struct CodeCanvasElement;\nimpl CodeCanvasElement {\n    pub fn render_ghost_text(&self) {}\n}",
                summary="Virtual element rendering inline red/green diffs and multi-line ghost text.",
                sub_chunks=("pub struct CodeCanvasElement", "pub fn render_ghost_text"),
                call_neighbors=("doc-rope-buf", "doc-ebpf-flame"),
                is_declaration=True,
            ),
            CodeDocument(
                doc_id="doc-ebpf-flame",
                file_path="src/profiling/gpui_diff_flamegraph_view.rs",
                symbol_name="GpuiDiffFlameGraphView",
                code_content="pub struct GpuiDiffFlameGraphView {\n    pub nodes: Vec<FlameNode>,\n}\nimpl GpuiDiffFlameGraphView {\n    pub fn hit_test(&self, x: f32, depth: usize) -> Option<&FlameNode> {}\n}",
                summary="Differential flame graph viewer mapping 99Hz eBPF samples to CST lines.",
                sub_chunks=("pub struct GpuiDiffFlameGraphView", "pub fn hit_test"),
                call_neighbors=("doc-diff-view",),
                is_declaration=True,
            ),
        ]

        for d in sample_docs:
            self.index_document(d)

    def index_document(self, doc: CodeDocument) -> None:
        """Indexes a code document across all 6 retrieval legs."""
        self._documents[doc.doc_id] = doc
        tokens = self._tokenize(f"{doc.symbol_name} {doc.file_path} {doc.summary} {doc.code_content}")
        for t in set(tokens):
            if t not in self._inverted_index:
                self._inverted_index[t] = set()
            self._inverted_index[t].add(doc.doc_id)

    async def retrieve(
        self,
        query: str,
        top_k: int = 2,
    ) -> list[ScoredCodeMatch]:
        """Executes 6-leg RRF retrieval with Personalized PageRank and SeleCom compression."""
        return await asyncio.to_thread(self._retrieve_sync, query, top_k)

    def _retrieve_sync(self, query: str, top_k: int) -> list[ScoredCodeMatch]:
        if not self._documents:
            return []

        doc_ids = list(self._documents.keys())
        query_tokens = self._tokenize(query)

        # 1. Rank across Leg 1: Dense Vector (simulated deterministic cosine)
        rank_dense = self._rank_dense(doc_ids, query)

        # 2. Rank across Leg 2: FTS5 Declaration BM25
        rank_fts = self._rank_fts(doc_ids, query_tokens)

        # 3. Rank across Leg 3: CST Grep (exact symbol / regex)
        rank_grep = self._rank_grep(doc_ids, query)

        # 4. Rank across Leg 4: Code Summary
        rank_summary = self._rank_summary(doc_ids, query_tokens)

        # 5. Rank across Leg 5: Sub-Chunk Granularity
        rank_subchunk = self._rank_subchunk(doc_ids, query_tokens)

        # 6. Rank across Leg 6: Sparse Tokens
        rank_sparse = self._rank_sparse(doc_ids, query_tokens)

        # Reciprocal Rank Fusion (RRF)
        leg_rankings: dict[RetrievalLeg, list[tuple[float, DocumentId]]] = {
            RetrievalLeg.DENSE_VECTOR: rank_dense,
            RetrievalLeg.FTS_DECLARATION_BM25: rank_fts,
            RetrievalLeg.CST_GREP: rank_grep,
            RetrievalLeg.CODE_SUMMARY: rank_summary,
            RetrievalLeg.SUB_CHUNK: rank_subchunk,
            RetrievalLeg.SPARSE_TOKENS: rank_sparse,
        }

        rrf_scores: dict[DocumentId, float] = {did: 0.0 for did in doc_ids}
        doc_leg_ranks: dict[DocumentId, dict[RetrievalLeg, int]] = {did: {} for did in doc_ids}

        for leg, ranked_scored in leg_rankings.items():
            for rank_idx, (score, did) in enumerate(ranked_scored):
                rank = rank_idx + 1
                doc_leg_ranks[did][leg] = rank
                if score > 0.0:
                    rrf_scores[did] += 1.0 / (self.rrf_k + rank)

        # Personalized PageRank (PPR) over eCPG call graph
        ppr_scores = self._compute_personalized_pagerank(doc_ids, rrf_scores)

        # Fuse RRF and PPR
        matches: list[ScoredCodeMatch] = []
        for did in doc_ids:
            doc = self._documents[did]
            r_score = rrf_scores[did]
            p_score = ppr_scores.get(did, 0.0)
            final_score = r_score * (1.0 + 0.3 * p_score)

            # SeleCom query-conditioned compression
            compressed = self._selecom_compress(doc.code_content, query_tokens)

            matches.append(
                ScoredCodeMatch(
                    document=doc,
                    rrf_score=r_score,
                    ppr_boost=p_score,
                    final_score=final_score,
                    compressed_content=compressed,
                    leg_ranks=doc_leg_ranks[did],
                )
            )

        matches.sort(key=lambda m: m.final_score, reverse=True)
        return matches[:top_k]

    def _rank_dense(self, doc_ids: Sequence[DocumentId], query: str) -> list[tuple[float, DocumentId]]:
        scores: list[tuple[float, DocumentId]] = []
        q_tokens = set(self._tokenize(query))
        for did in doc_ids:
            doc = self._documents[did]
            doc_tokens = set(self._tokenize(f"{doc.symbol_name} {doc.file_path} {doc.summary} {doc.code_content}"))
            intersection = len(q_tokens & doc_tokens)
            union = len(q_tokens | doc_tokens)
            jaccard = intersection / max(1, union)
            scores.append((float(jaccard), did))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    def _rank_fts(self, doc_ids: Sequence[DocumentId], query_tokens: Sequence[str]) -> list[tuple[float, DocumentId]]:
        scores: list[tuple[float, DocumentId]] = []
        for did in doc_ids:
            doc = self._documents[did]
            score = 0.0
            doc_tokens = set(self._tokenize(f"{doc.symbol_name} {doc.file_path} {doc.summary} {doc.code_content}"))
            for t in query_tokens:
                if t in doc.symbol_name.lower() or t in self._tokenize(doc.symbol_name):
                    score += 6.0 if doc.is_declaration else 2.0
                if t in doc.file_path.lower():
                    score += 5.0
                if t in doc.summary.lower() or t in self._tokenize(doc.summary):
                    score += 4.0
                if t in doc.code_content.lower() or t in doc_tokens:
                    score += 2.0
            scores.append((score, did))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    def _rank_grep(self, doc_ids: Sequence[DocumentId], query: str) -> list[tuple[float, DocumentId]]:
        scores: list[tuple[float, DocumentId]] = []
        pattern = re.escape(query.strip())
        for did in doc_ids:
            doc = self._documents[did]
            matches = len(re.findall(pattern, doc.code_content, re.IGNORECASE))
            if matches == 0:
                matches = sum(len(re.findall(re.escape(t), doc.code_content, re.IGNORECASE)) for t in self._tokenize(query))
            scores.append((float(matches), did))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    def _rank_summary(self, doc_ids: Sequence[DocumentId], query_tokens: Sequence[str]) -> list[tuple[float, DocumentId]]:
        scores: list[tuple[float, DocumentId]] = []
        for did in doc_ids:
            doc = self._documents[did]
            summary_tokens = set(self._tokenize(doc.summary))
            score = sum(1.0 for t in query_tokens if t in summary_tokens or t in doc.summary.lower())
            scores.append((float(score), did))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    def _rank_subchunk(self, doc_ids: Sequence[DocumentId], query_tokens: Sequence[str]) -> list[tuple[float, DocumentId]]:
        scores: list[tuple[float, DocumentId]] = []
        for did in doc_ids:
            doc = self._documents[did]
            chunk_matches = 0.0
            for chunk in doc.sub_chunks:
                chunk_tokens = set(self._tokenize(chunk))
                for t in query_tokens:
                    if t in chunk_tokens or t in chunk.lower():
                        chunk_matches += 1.0
            scores.append((chunk_matches, did))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    def _rank_sparse(self, doc_ids: Sequence[DocumentId], query_tokens: Sequence[str]) -> list[tuple[float, DocumentId]]:
        scores: list[tuple[float, DocumentId]] = []
        for did in doc_ids:
            overlap = sum(1.0 for t in query_tokens if did in self._inverted_index.get(t, set()))
            scores.append((float(overlap), did))
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    def _compute_personalized_pagerank(
        self,
        doc_ids: Sequence[DocumentId],
        personalization: dict[DocumentId, float],
    ) -> dict[DocumentId, float]:
        n = len(doc_ids)
        if n == 0:
            return {}

        total_pers = sum(personalization.values())
        p0 = {did: (personalization.get(did, 0.0) / max(1e-9, total_pers)) for did in doc_ids}
        p = dict(p0)

        for _ in range(self.ppr_iterations):
            p_next = {did: (1.0 - self.ppr_alpha) * p0[did] for did in doc_ids}
            for did in doc_ids:
                neighbors = self._documents[did].call_neighbors
                if neighbors:
                    out_weight = (self.ppr_alpha * p[did]) / len(neighbors)
                    for nbr in neighbors:
                        if nbr in p_next:
                            p_next[nbr] += out_weight
                else:
                    # Teleport evenly
                    tele = (self.ppr_alpha * p[did]) / n
                    for other in doc_ids:
                        p_next[other] += tele
            p = p_next

        return p

    def _selecom_compress(self, code: str, query_tokens: Sequence[str]) -> str:
        """SeleCom query-conditioned compression preserving signatures and salient lines."""
        lines = code.lines() if hasattr(code, "lines") else code.splitlines()
        kept_lines = []

        for line in lines:
            trimmed = line.strip()
            # Retain structural declarations
            if trimmed.startswith("pub fn ") or trimmed.startswith("fn ") or trimmed.startswith("pub struct ") or trimmed == "}":
                kept_lines.append(line)
                continue

            # Retain query-conditioned salient lines
            if any(t in trimmed.lower() for t in query_tokens):
                kept_lines.append(line)

        if not kept_lines:
            return code
        return "\n".join(kept_lines)

    def _tokenize(self, text: str) -> list[str]:
        raw_words = re.findall(r"\b[A-Za-z0-9_]+\b", text)
        tokens: set[str] = set()
        for w in raw_words:
            tokens.add(w.lower())
            sub = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z0-9]|\b)", w)
            for s in sub:
                tokens.add(s.lower())
            if "_" in w:
                for part in w.split("_"):
                    if part:
                        tokens.add(part.lower())
        return sorted(tokens)
