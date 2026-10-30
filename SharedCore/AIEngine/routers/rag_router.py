"""
FastAPI Router for KroneForge Tri-Modal Hybrid RAG & Local Embeddings.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from krone.rag.tri_modal_retriever import (
    TriModalRetriever,
    TriModalRetrievalOutput,
)

logger = logging.getLogger("krone.routers.rag_router")

router = APIRouter(prefix="/api/rag", tags=["RAG & Retrieval"])

# Global singleton retriever instance
_retriever_instance: Optional[TriModalRetriever] = None


def get_retriever() -> TriModalRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = TriModalRetriever()
    return _retriever_instance


# Pydantic Schemas
class IndexChunkItem(BaseModel):
    chunk_id: str
    file_path: str
    symbol_name: str
    language: str
    start_line: int
    end_line: int
    content: str
    signature: Optional[str] = ""
    dependencies: Optional[List[str]] = Field(default_factory=list)


class IndexChunksRequest(BaseModel):
    chunks: List[IndexChunkItem]


class IndexChunksResponse(BaseModel):
    success: bool
    indexed_count: int
    total_stored: int


class SearchRagRequest(BaseModel):
    query: str
    top_k: Optional[int] = 20
    max_tokens: Optional[int] = 13000
    file_path_filter: Optional[str] = None
    call_graph_neighbors: Optional[List[Dict[str, Any]]] = Field(default_factory=list)


class SearchRagResponse(BaseModel):
    query: str
    total_candidates_considered: int
    selected_chunks_count: int
    total_tokens_assembled: int
    max_token_budget: int
    assembled_context: str
    chunks: List[Dict[str, Any]]
    call_graph_augmented_count: int


class RerankRequest(BaseModel):
    query: str
    candidates: List[Dict[str, Any]]
    top_k: Optional[int] = None


class RagStatusResponse(BaseModel):
    vector_store_chunks: int
    bm25_documents: int
    embedding_dimension: int
    is_ready: bool


@router.post("/index_chunks", response_model=IndexChunksResponse)
async def index_chunks(req: IndexChunksRequest):
    try:
        retriever = get_retriever()
        chunk_dicts = [c.model_dump() for c in req.chunks]
        indexed_count = retriever.index_ast_chunks(chunk_dicts)
        total_stored = retriever.vector_store.count()

        return IndexChunksResponse(
            success=True,
            indexed_count=indexed_count,
            total_stored=total_stored,
        )
    except Exception as e:
        logger.error(f"Error indexing chunks: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index chunks: {str(e)}",
        )


@router.post("/search", response_model=SearchRagResponse)
async def search_rag(req: SearchRagRequest):
    try:
        retriever = get_retriever()
        result: TriModalRetrievalOutput = retriever.retrieve(
            query=req.query,
            top_k=req.top_k or 20,
            max_tokens=req.max_tokens or 13000,
            call_graph_neighbors=req.call_graph_neighbors,
            file_path_filter=req.file_path_filter,
        )

        return SearchRagResponse(
            query=result.query,
            total_candidates_considered=result.total_candidates_considered,
            selected_chunks_count=result.selected_chunks_count,
            total_tokens_assembled=result.total_tokens_assembled,
            max_token_budget=result.max_token_budget,
            assembled_context=result.assembled_context,
            chunks=result.chunks,
            call_graph_augmented_count=result.call_graph_augmented_count,
        )
    except Exception as e:
        logger.error(f"Error executing RAG search: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG search execution failed: {str(e)}",
        )


@router.get("/status", response_model=RagStatusResponse)
async def get_rag_status():
    retriever = get_retriever()
    return RagStatusResponse(
        vector_store_chunks=retriever.vector_store.count(),
        bm25_documents=retriever.lexical_index.total_docs,
        embedding_dimension=retriever.embedder.embedding_dim,
        is_ready=True,
    )
