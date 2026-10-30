import re
import uuid
import asyncio
import logging
from typing import Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from config import settings, get_current_user, AuthenticatedUser

logger = logging.getLogger("MemoryRouter")

def get_memory_store():
    """Lazy dependency injection for MemoryStore singleton."""
    try:
        from krone.memory.store import MemoryStore
        return MemoryStore.get_instance()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Memory store service unavailable: {e}"
        )

def get_time_machine():
    """Lazy dependency injection for TimeMachine singleton."""
    try:
        from krone.memory.time_machine import time_machine_instance
        return time_machine_instance
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Time Machine service unavailable: {e}"
        )

def get_omni_search():
    """Lazy dependency injection for OmniSearchEngine singleton."""
    try:
        from krone.rag.omni import omni_search_engine
        return omni_search_engine
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Omni search engine service unavailable: {e}"
        )

router = APIRouter(prefix="/api/memory", tags=["memory"])

class ForkPayload(BaseModel):
    parent_id: Optional[str] = Field(default=None, description="Identifier of the conversation state to fork from.")

class DocumentPayload(BaseModel):
    filename: str = Field(min_length=1, max_length=255, description="Source filename for the ingested document.")
    content: str = Field(min_length=1, max_length=10_485_760, description="Textual document payload (max 10MB).")

class OmniSearchQuery(BaseModel):
    query: str = Field(min_length=1, max_length=4096, description="Search query string.")

@router.post("/time_machine/fork")
async def time_machine_fork(
    payload: ForkPayload,
    time_machine = Depends(get_time_machine),
    current_user: AuthenticatedUser = Depends(get_current_user)
):
    """Forks or initializes a new conversational branch in Time Machine."""
    try:
        state_id = await time_machine.create_state(payload.parent_id)
        logger.info(f"Time Machine branch '{state_id}' created by user '{current_user.user_id}' (parent: {payload.parent_id})")
        return {"status": "success", "state_id": state_id, "user_id": current_user.user_id}
    except Exception as e:
        logger.error(f"Time machine fork failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to fork conversation state in Time Machine."
        )

@router.get("/time_machine/compare")
async def time_machine_compare(
    state_id_1: str,
    state_id_2: str,
    time_machine = Depends(get_time_machine),
    current_user: AuthenticatedUser = Depends(get_current_user)
):
    """Compares two historical conversation branches to detect semantic drift."""
    try:
        diff = await time_machine.compare_states(state_id_1, state_id_2)
        if isinstance(diff, dict) and "error" in diff:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=diff["error"])
        return {"status": "success", "comparison": diff}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Time machine comparison failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to compare specified conversation branches."
        )

@router.post("/document")
async def add_document_to_rag(
    payload: DocumentPayload,
    memory_store = Depends(get_memory_store),
    current_user: AuthenticatedUser = Depends(get_current_user)
):
    """
    Ingests a document into the RAG vector store and records episodic memory.
    Enforces multi-user isolation, payload size limits, and collision-free UUID document IDs.
    """
    # Sanitize filename (strip directory components)
    safe_filename = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', payload.filename)
    unique_doc_id = f"doc_{uuid.uuid4().hex[:12]}_{safe_filename}"

    def _sync_ingest():
        success = memory_store.add_document(
            doc_id=unique_doc_id,
            content=payload.content,
            metadata={"source": "user_upload", "user_id": current_user.user_id, "filename": safe_filename}
        )
        if success:
            memory_store.add_episodic_memory(
                user_id=current_user.user_id,
                content=f"User uploaded document: {safe_filename} (ID: {unique_doc_id})"
            )
        return success

    try:
        success = await asyncio.to_thread(_sync_ingest)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Underlying memory store failed to index document."
            )
        
        logger.info(f"AUDIT: Document '{safe_filename}' indexed as '{unique_doc_id}' for user '{current_user.user_id}'")
        return {
            "status": "success",
            "doc_id": unique_doc_id,
            "filename": safe_filename,
            "user_id": current_user.user_id,
            "message": f"Successfully ingested {safe_filename} into sovereign RAG memory."
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"RAG document ingestion failure: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to ingest document into sovereign knowledge base."
        )

@router.post("/search/omni")
async def execute_omni_search(
    payload: OmniSearchQuery,
    omni_search = Depends(get_omni_search),
    current_user: AuthenticatedUser = Depends(get_current_user)
):
    """
    Executes cross-vertical semantic search across all local indices.
    Offloads synchronous search computation to prevent event loop blocking.
    """
    try:
        results = await asyncio.to_thread(omni_search.search_all, payload.query)
        return {
            "status": "success",
            "query": payload.query,
            "user_id": current_user.user_id,
            "results": results
        }
    except Exception as e:
        logger.error(f"OmniSearch query failure: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to complete cross-vertical omni search query."
        )
