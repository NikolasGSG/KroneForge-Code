"""
FastAPI Router for Priompt Priority Prompt Compilation & Token Budget Optimization.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from krone.prompt_compiler.compiler import PriomptCompiler, CompiledPrompt
from krone.prompt_compiler.token_estimator import estimate_tokens

logger = logging.getLogger("krone.routers.prompt_router")

router = APIRouter(prefix="/api/prompt", tags=["Priompt Compiler"])


class EstimateTokensRequest(BaseModel):
    text: str


class EstimateTokensResponse(BaseModel):
    token_count: int
    char_count: int


class CompilePromptRequest(BaseModel):
    token_budget: int = Field(default=8192, ge=256, le=1000000)
    system_instruction: Optional[str] = None
    rules: Optional[List[str]] = Field(default_factory=list)
    cursor_context: Optional[Dict[str, Any]] = None
    lsp_diagnostics: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    call_graph_neighbors: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    retrieved_chunks: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    recent_edits: Optional[List[Dict[str, Any]]] = Field(default_factory=list)
    terminal_output: Optional[str] = None
    conversation_history: Optional[List[Dict[str, str]]] = Field(default_factory=list)
    user_query: Optional[str] = None


class CompilePromptResponse(BaseModel):
    system_prompt: str
    user_prompt: str
    messages: List[Dict[str, str]]
    full_compiled_text: str
    total_tokens: int
    token_budget: int
    budget_headroom: int
    budget_utilization_percent: float
    kept_nodes_count: int
    pruned_nodes_count: int
    kept_nodes: List[Dict[str, Any]]
    pruned_nodes: List[Dict[str, Any]]


@router.post("/estimate_tokens", response_model=EstimateTokensResponse)
async def estimate_prompt_tokens(req: EstimateTokensRequest):
    count = estimate_tokens(req.text)
    return EstimateTokensResponse(
        token_count=count,
        char_count=len(req.text),
    )


@router.post("/compile", response_model=CompilePromptResponse)
async def compile_prompt(req: CompilePromptRequest):
    try:
        compiler = PriomptCompiler()

        if req.system_instruction:
            compiler.add_system_instruction(req.system_instruction)

        if req.rules:
            compiler.add_rules(req.rules)

        if req.cursor_context:
            compiler.add_cursor_context(
                file_path=req.cursor_context.get("file_path", "unknown"),
                line_number=req.cursor_context.get("line_number", 1),
                content=req.cursor_context.get("content", ""),
            )

        if req.lsp_diagnostics:
            compiler.add_lsp_diagnostics(req.lsp_diagnostics)

        if req.call_graph_neighbors:
            compiler.add_call_graph(req.call_graph_neighbors)

        if req.retrieved_chunks:
            compiler.add_retrieved_chunks(req.retrieved_chunks)

        if req.recent_edits:
            compiler.add_recent_edits(req.recent_edits)

        if req.terminal_output:
            compiler.add_terminal_output(req.terminal_output)

        if req.conversation_history:
            compiler.add_conversation_history(req.conversation_history)

        if req.user_query:
            compiler.add_user_query(req.user_query)

        compiled: CompiledPrompt = compiler.compile(token_budget=req.token_budget)

        return CompilePromptResponse(
            system_prompt=compiled.system_prompt,
            user_prompt=compiled.user_prompt,
            messages=compiled.messages,
            full_compiled_text=compiled.full_compiled_text,
            total_tokens=compiled.total_tokens,
            token_budget=compiled.token_budget,
            budget_headroom=compiled.budget_headroom,
            budget_utilization_percent=compiled.budget_utilization_percent,
            kept_nodes_count=len(compiled.kept_nodes),
            pruned_nodes_count=len(compiled.pruned_nodes),
            kept_nodes=compiled.kept_nodes,
            pruned_nodes=compiled.pruned_nodes,
        )
    except Exception as e:
        logger.error(f"Error compiling prompt: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prompt compilation failed: {str(e)}",
        )
