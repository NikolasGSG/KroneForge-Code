"""
Tri-Modal Context Retrieval & Assembly Engine.
Feature: Tri-modal search combining Dense Vector Search, Sparse BM25, and
LSP Call Graph Augmentation, followed by Cross-Encoder reranking and surgical
13,000-token context packing.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from krone.rag.bm25_lexical_index import BM25LexicalIndex
from krone.rag.kv_cached_reranker import (
    KvCachedCrossEncoderReranker,
    RerankCandidate,
    RerankedOutput,
)
from krone.rag.lancedb_store import LanceDbVectorStore, VectorChunkRecord
from krone.rag.onnx_embedder import LocalOnnxEmbedder

logger = logging.getLogger("krone.rag.tri_modal_retriever")


@dataclass
class TriModalRetrievalOutput:
    query: str
    total_candidates_considered: int
    selected_chunks_count: int
    total_tokens_assembled: int
    max_token_budget: int
    assembled_context: str
    chunks: List[Dict[str, Any]]
    call_graph_augmented_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TriModalRetriever:
    """
    Coordinates Dense Vector Retrieval, Sparse Lexical BM25, and LSP Call-Graph
    traversal, followed by Cross-Encoder neural reranking and surgical context packing.
    """

    def __init__(
        self,
        embedder: Optional[LocalOnnxEmbedder] = None,
        vector_store: Optional[LanceDbVectorStore] = None,
        lexical_index: Optional[BM25LexicalIndex] = None,
        reranker: Optional[KvCachedCrossEncoderReranker] = None,
    ) -> None:
        self.embedder = embedder or LocalOnnxEmbedder()
        self.vector_store = vector_store or LanceDbVectorStore()
        self.lexical_index = lexical_index or BM25LexicalIndex()
        self.reranker = reranker or KvCachedCrossEncoderReranker()

    def index_ast_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Embeds and indexes AST chunks across both dense vector storage
        and sparse lexical index.
        """
        if not chunks:
            return 0

        texts_to_embed = [
            f"{c.get('symbol_name', '')}\n{c.get('signature', '')}\n{c.get('content', '')}"
            for c in chunks
        ]
        vectors = self.embedder.embed_batch(texts_to_embed)

        vector_records: List[VectorChunkRecord] = []
        indexed_count = 0

        for idx, c in enumerate(chunks):
            cid = c.get("chunk_id") or f"chunk_{idx}"
            file_path = c.get("file_path", "unknown")
            symbol_name = c.get("symbol_name", "unnamed")
            language = c.get("language", "unknown")
            start_line = int(c.get("start_line", 1))
            end_line = int(c.get("end_line", 1))
            content = c.get("content", "")

            # 1. Dense record
            vector_records.append(VectorChunkRecord(
                id=cid,
                file_path=file_path,
                symbol_name=symbol_name,
                language=str(language),
                start_line=start_line,
                end_line=end_line,
                content=content,
                vector=vectors[idx],
                metadata=c,
            ))

            # 2. Sparse index
            lexical_text = f"{file_path} {symbol_name} {c.get('signature', '')} {content}"
            self.lexical_index.add_document(cid, lexical_text, metadata=c)
            indexed_count += 1

        self.vector_store.add_chunks(vector_records)
        return indexed_count

    def retrieve(
        self,
        query: str,
        top_k: int = 25,
        max_tokens: int = 13000,
        call_graph_neighbors: Optional[List[Dict[str, Any]]] = None,
        file_path_filter: Optional[str] = None,
    ) -> TriModalRetrievalOutput:
        """
        Executes parallel Tri-Modal retrieval, Reciprocal Rank Fusion,
        neural cross-encoder reranking, and 13K-token budget context assembly.
        """
        # Step 1: Run Dense Vector Search
        q_vector = self.embedder.embed_text(query)
        dense_hits = self.vector_store.search_vector(
            query_vector=q_vector,
            top_k=top_k * 2,
            file_path_filter=file_path_filter,
        )

        # Step 2: Run Sparse BM25 Search
        sparse_hits = self.lexical_index.search(query=query, top_k=top_k * 2)

        # Step 3: Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[str, float] = {}
        candidate_meta: Dict[str, Dict[str, Any]] = {}
        rrf_k = 60.0

        for rank, hit in enumerate(dense_hits):
            cid = hit["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))
            candidate_meta[cid] = hit

        for rank, hit in enumerate(sparse_hits):
            cid = hit.doc_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank + 1))
            if cid not in candidate_meta:
                content = self.lexical_index.get_content(cid) or ""
                candidate_meta[cid] = {
                    "chunk_id": cid,
                    "file_path": hit.metadata.get("file_path", "unknown"),
                    "symbol_name": hit.metadata.get("symbol_name", "unnamed"),
                    "start_line": hit.metadata.get("start_line", 1),
                    "end_line": hit.metadata.get("end_line", 1),
                    "content": content,
                    "metadata": hit.metadata,
                }

        # Step 4: Augment with LSP Call Graph Neighbors
        augmented_count = 0
        if call_graph_neighbors:
            for neighbor in call_graph_neighbors:
                cid = neighbor.get("node_id") or neighbor.get("symbol_name", "lsp_neighbor")
                cid_str = f"lsp_{cid}"
                sym = neighbor.get("symbol_name", "")
                sig = neighbor.get("signature", "")
                uri = neighbor.get("document_uri", "")
                line = neighbor.get("line_number", 1)

                content = f"// LSP Call-Graph Neighbor: {sym} (Hop: {neighbor.get('hop_distance', 1)})\n{sig}"
                rrf_scores[cid_str] = rrf_scores.get(cid_str, 0.0) + 0.025  # High priority injection
                candidate_meta[cid_str] = {
                    "chunk_id": cid_str,
                    "file_path": uri,
                    "symbol_name": sym,
                    "start_line": line,
                    "end_line": line + content.count("\n"),
                    "content": content,
                    "metadata": neighbor,
                }
                augmented_count += 1

        # Step 5: Convert to RerankCandidates
        rerank_candidates: List[RerankCandidate] = []
        for cid, initial_score in rrf_scores.items():
            meta = candidate_meta[cid]
            rerank_candidates.append(RerankCandidate(
                candidate_id=cid,
                content=meta.get("content", ""),
                initial_score=initial_score,
                file_path=meta.get("file_path", "unknown"),
                symbol_name=meta.get("symbol_name"),
                start_line=int(meta.get("start_line", 1)),
                end_line=int(meta.get("end_line", 1)),
                metadata=meta.get("metadata", {}),
            ))

        # Step 6: Neural Cross-Encoder Rerank
        reranked_results = self.reranker.rerank(query=query, candidates=rerank_candidates, top_k=top_k)

        # Step 7: Surgical 13,000-Token Budget Context Assembly
        assembled_blocks: List[str] = []
        selected_chunks: List[Dict[str, Any]] = []
        current_tokens = 0

        for r in reranked_results:
            estimated_chunk_tokens = max(1, len(r.content) // 4)
            if current_tokens + estimated_chunk_tokens > max_tokens:
                # Do not cut function or class in half; stop packing when budget reached
                continue

            current_tokens += estimated_chunk_tokens
            selected_chunks.append(r.to_dict())

            header = f"--- [{r.file_path} L{r.start_line}-L{r.end_line}] Symbol: {r.symbol_name or 'block'} (Rerank Score: {r.rerank_score:.4f}) ---"
            assembled_blocks.append(f"{header}\n{r.content}\n")

        assembled_text = "\n".join(assembled_blocks)

        return TriModalRetrievalOutput(
            query=query,
            total_candidates_considered=len(rrf_scores),
            selected_chunks_count=len(selected_chunks),
            total_tokens_assembled=current_tokens,
            max_token_budget=max_tokens,
            assembled_context=assembled_text,
            chunks=selected_chunks,
            call_graph_augmented_count=augmented_count,
        )
