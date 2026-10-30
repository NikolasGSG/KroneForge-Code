"""
Comprehensive Unit Test Suite for KroneForge Local Hybrid RAG Engine.
Tests: ONNX Embedder, LanceDB Store, BM25 Index, KV-Cached Reranker, Tri-Modal Retriever.
"""

import asyncio
import os
import shutil
import tempfile
import pytest

from krone.rag.onnx_embedder import LocalOnnxEmbedder
from krone.rag.lancedb_store import LanceDbVectorStore, VectorChunkRecord
from krone.rag.bm25_lexical_index import BM25LexicalIndex
from krone.rag.kv_cached_reranker import KvCachedCrossEncoderReranker, RerankCandidate
from krone.rag.tri_modal_retriever import TriModalRetriever


def test_onnx_embedder():
    embedder = LocalOnnxEmbedder(embedding_dim=384)
    v1 = embedder.embed_text("fn calculate_hash(data: &[u8]) -> String")
    assert len(v1) == 384
    # Check L2 unit normalization
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-3

    batch = embedder.embed_batch(["function alpha", "function beta", "struct Gamma"])
    assert len(batch) == 3
    assert len(batch[0]) == 384


def test_lancedb_store():
    temp_dir = tempfile.mkdtemp()
    try:
        store = LanceDbVectorStore(storage_dir=temp_dir, table_name="test_ast")
        embedder = LocalOnnxEmbedder(embedding_dim=128)

        v1 = embedder.embed_text("function query_database(user_id: int)")
        v2 = embedder.embed_text("struct WindowConfig { width: u32, height: u32 }")

        chunk1 = VectorChunkRecord(
            id="c1",
            file_path="src/db.rs",
            symbol_name="query_database",
            language="rust",
            start_line=10,
            end_line=25,
            content="fn query_database(user_id: int) -> Result<User, DbError>",
            vector=v1,
        )
        chunk2 = VectorChunkRecord(
            id="c2",
            file_path="src/ui.rs",
            symbol_name="WindowConfig",
            language="rust",
            start_line=1,
            end_line=5,
            content="struct WindowConfig { width: u32, height: u32 }",
            vector=v2,
        )

        assert store.add_chunks([chunk1, chunk2]) == 2
        assert store.count() == 2

        # Search for database query
        q_vec = embedder.embed_text("how to query user from db")
        results = store.search_vector(q_vec, top_k=2)
        assert len(results) == 2
        assert results[0]["chunk_id"] == "c1"
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_bm25_lexical_index():
    index = BM25LexicalIndex()
    index.add_document("doc1", "pub fn verify_signature(pubkey: &[u8], sig: &[u8]) -> bool")
    index.add_document("doc2", "pub fn calculate_merkle_root(nodes: &[Node]) -> Sha256Hash")

    hits = index.search("verify_signature")
    assert len(hits) >= 1
    assert hits[0].doc_id == "doc1"
    assert "verify_signature" in hits[0].matched_terms or "verify" in hits[0].matched_terms


def test_kv_cached_reranker():
    reranker = KvCachedCrossEncoderReranker(cache_size=50)
    candidates = [
        RerankCandidate(
            candidate_id="c1",
            content="def compute_fibonacci(n: int) -> int:\n    if n <= 1: return n\n    return compute_fibonacci(n-1) + compute_fibonacci(n-2)",
            initial_score=0.5,
            file_path="math.py",
            symbol_name="compute_fibonacci",
        ),
        RerankCandidate(
            candidate_id="c2",
            content="def render_html_navbar(title: str) -> str:\n    return f'<nav>{title}</nav>'",
            initial_score=0.6,
            file_path="ui.py",
            symbol_name="render_html_navbar",
        ),
    ]

    out = reranker.rerank("fibonacci recursive formula in python", candidates)
    assert len(out) == 2
    # The fibonacci candidate should be ranked first despite lower initial score
    assert out[0].candidate_id == "c1"
    assert out[0].rerank_score > out[1].rerank_score


def test_tri_modal_retriever():
    temp_dir = tempfile.mkdtemp()
    try:
        retriever = TriModalRetriever(
            embedder=LocalOnnxEmbedder(embedding_dim=128),
            vector_store=LanceDbVectorStore(storage_dir=temp_dir, table_name="test_trimodal"),
            lexical_index=BM25LexicalIndex(),
            reranker=KvCachedCrossEncoderReranker(),
        )

        test_chunks = [
            {
                "chunk_id": "auth_1",
                "file_path": "auth/token.rs",
                "symbol_name": "generate_jwt_token",
                "language": "rust",
                "start_line": 15,
                "end_line": 35,
                "signature": "fn generate_jwt_token(user: &User) -> String",
                "content": "pub fn generate_jwt_token(user: &User) -> String {\n    encode_jwt(&user.id, &SECRET_KEY)\n}",
            },
            {
                "chunk_id": "auth_2",
                "file_path": "auth/guard.rs",
                "symbol_name": "validate_bearer_token",
                "language": "rust",
                "start_line": 40,
                "end_line": 60,
                "signature": "fn validate_bearer_token(header: &str) -> bool",
                "content": "pub fn validate_bearer_token(header: &str) -> bool {\n    header.starts_with(\"Bearer \")\n}",
            },
        ]

        indexed = retriever.index_ast_chunks(test_chunks)
        assert indexed == 2

        call_graph_neighbors = [
            {
                "node_id": 99,
                "symbol_name": "check_token_expiration",
                "signature": "fn check_token_expiration(timestamp: u64) -> bool",
                "document_uri": "auth/claims.rs",
                "line_number": 12,
                "hop_distance": 1,
            }
        ]

        result = retriever.retrieve(
            query="how to validate bearer auth jwt token",
            top_k=5,
            max_tokens=13000,
            call_graph_neighbors=call_graph_neighbors,
        )

        assert result.selected_chunks_count > 0
        assert result.total_tokens_assembled > 0
        assert result.total_tokens_assembled <= 13000
        assert "auth" in result.assembled_context.lower()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
