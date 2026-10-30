"""
Unified Multi-Modal Context Assembler and Token Allocator.
Feature 47: Coordinates active editor buffers, semantic knowledge graphs, git diffs,
and RAG retrieval into structured prompts strictly satisfying target LLM token budgets.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from krone.rag.context_compressor import DynamicContextCompressor

logger = logging.getLogger("krone.orchestrator.context_orchestrator")


@dataclass
class ContextAllocationPlan:
    system_tokens: int
    buffer_tokens: int
    rag_tokens: int
    graph_tokens: int
    generation_headroom: int
    total_budget: int

    @classmethod
    def create(cls, total_budget: int = 8192) -> ContextAllocationPlan:
        """Computes proportional token partition according to architectural priority."""
        sys_tok = int(total_budget * 0.15)
        buf_tok = int(total_budget * 0.35)
        rag_tok = int(total_budget * 0.25)
        graph_tok = int(total_budget * 0.15)
        gen_tok = total_budget - (sys_tok + buf_tok + rag_tok + graph_tok)
        return cls(
            system_tokens=sys_tok,
            buffer_tokens=buf_tok,
            rag_tokens=rag_tok,
            graph_tokens=graph_tok,
            generation_headroom=gen_tok,
            total_budget=total_budget,
        )


@dataclass
class AssembledPromptPackage:
    system_prompt: str
    user_prompt: str
    context_blocks: List[Dict[str, Any]]
    total_estimated_tokens: int
    allocation_plan: ContextAllocationPlan
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "context_blocks": self.context_blocks,
            "total_estimated_tokens": self.total_estimated_tokens,
            "allocation_plan": asdict(self.allocation_plan),
            "metadata": self.metadata,
        }


class ContextOrchestrator:
    """
    Assembles multi-layer context streams into an optimal prompt structure
    with guaranteed token budget enforcement and priority preservation.
    """

    def __init__(self, compressor: Optional[DynamicContextCompressor] = None) -> None:
        self.compressor = compressor or DynamicContextCompressor()

    def _extract_cursor_slice(self, full_text: str, cursor_line: int, max_tokens: int) -> str:
        """Extracts a focused sliding window centered on the developer's cursor position."""
        lines = full_text.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return ""

        # Target approximately max_tokens worth of lines
        max_lines = max(20, int(max_tokens * 0.25))
        half_window = max_lines // 2

        start_idx = max(0, cursor_line - half_window)
        end_idx = min(total_lines, cursor_line + half_window)

        slice_lines = lines[start_idx:end_idx]
        return "\n".join(slice_lines)

    async def assemble_context(
        self,
        task_description: str,
        active_file_path: str,
        buffer_content: str,
        cursor_line: int = 1,
        total_budget: int = 8192,
        retriever: Optional[Any] = None,
        graph_memory: Optional[Any] = None,
        git_time_machine: Optional[Any] = None,
    ) -> AssembledPromptPackage:
        """
        Coordinates and compresses all active subsystems into a structured prompt package.
        """
        plan = ContextAllocationPlan.create(total_budget)
        context_blocks: List[Dict[str, Any]] = []
        total_tokens_accumulated = 0

        # 1. System Prompt Construction
        system_prompt = (
            "You are the KroneForge Autonomous Code Engine v2.0.\n"
            "Deliver complete, production-grade implementations adhering to strict zero-panic guarantees,\n"
            "asynchronous concurrency best practices, and typed architectural contracts.\n"
            "Follow all local codebase conventions demonstrated in the attached context."
        )
        sys_tokens = self.compressor.estimate_tokens(system_prompt)
        total_tokens_accumulated += sys_tokens

        # 2. Active Buffer Layer (Highest Priority)
        buffer_tokens_raw = self.compressor.estimate_tokens(buffer_content)
        if buffer_tokens_raw > plan.buffer_tokens:
            # Extract cursor window and compress
            focused_slice = self._extract_cursor_slice(buffer_content, cursor_line, plan.buffer_tokens)
            comp_res = await self.compressor.compress(
                raw_context=focused_slice,
                focus_query=task_description,
                target_token_budget=plan.buffer_tokens,
                is_python_code=active_file_path.endswith(".py"),
            )
            processed_buffer = comp_res.compressed_text
            used_buf_tokens = comp_res.compressed_tokens
        else:
            processed_buffer = buffer_content
            used_buf_tokens = buffer_tokens_raw

        context_blocks.append({
            "layer": "active_editor_buffer",
            "file_path": active_file_path,
            "cursor_line": cursor_line,
            "content": processed_buffer,
            "estimated_tokens": used_buf_tokens,
        })
        total_tokens_accumulated += used_buf_tokens

        # 3. Hybrid RAG Retrieval Layer
        rag_tokens_used = 0
        if retriever is not None:
            try:
                rag_results = await retriever.search(
                    query_text=task_description,
                    top_k=5,
                )
                rag_chunks: List[str] = []
                for res in rag_results:
                    c_text = f"// File: {res.chunk.file_path} (Lines {res.chunk.line_start}-{res.chunk.line_end})\n{res.chunk.content}"
                    rag_chunks.append(c_text)

                combined_rag = "\n\n---\n\n".join(rag_chunks)
                rag_comp = await self.compressor.compress(
                    raw_context=combined_rag,
                    focus_query=task_description,
                    target_token_budget=plan.rag_tokens,
                    is_python_code=False,
                )
                context_blocks.append({
                    "layer": "hybrid_rag_knowledge",
                    "content": rag_comp.compressed_text,
                    "estimated_tokens": rag_comp.compressed_tokens,
                    "retrieved_count": len(rag_results),
                })
                rag_tokens_used = rag_comp.compressed_tokens
                total_tokens_accumulated += rag_tokens_used
            except Exception as e:
                logger.warning("RAG retrieval failed in context orchestrator: %s", e)

        # 4. Semantic Graph / Dependency Memory Layer
        graph_tokens_used = 0
        if graph_memory is not None:
            try:
                # Query localized 2-hop neighborhood of active file
                subgraph = await graph_memory.get_subgraph(
                    start_ids=[active_file_path],
                    max_hops=2,
                )
                nodes = subgraph.get("nodes", [])
                edges = subgraph.get("edges", [])

                graph_summary = (
                    f"Architectural Relations for `{active_file_path}`:\n"
                    f"- Related Entities: {len(nodes)}\n"
                    f"- Dependencies: {', '.join(e.get('relation', '') + ' -> ' + e.get('target_id', '') for e in edges[:8])}"
                )
                g_tokens = self.compressor.estimate_tokens(graph_summary)
                context_blocks.append({
                    "layer": "semantic_graph_memory",
                    "content": graph_summary,
                    "estimated_tokens": g_tokens,
                })
                graph_tokens_used = g_tokens
                total_tokens_accumulated += g_tokens
            except Exception as e:
                logger.warning("Graph memory query failed in context orchestrator: %s", e)

        # 5. Git Micro-Snapshot Diff Layer
        if git_time_machine is not None and (total_tokens_accumulated + 300 <= total_budget):
            try:
                repo_root = Path(active_file_path).parent
                snaps = await git_time_machine.list_snapshots(repo_root, limit=1)
                if snaps:
                    latest_snap = snaps[0]
                    diff_text = await git_time_machine.diff_snapshot(repo_root, latest_snap.snapshot_id)
                    diff_summary = f"Pre-modification snapshot ({latest_snap.snapshot_id}) Diff:\n{diff_text[:800]}"
                    d_tokens = self.compressor.estimate_tokens(diff_summary)
                    context_blocks.append({
                        "layer": "git_micro_snapshot_diff",
                        "content": diff_summary,
                        "estimated_tokens": d_tokens,
                    })
                    total_tokens_accumulated += d_tokens
            except Exception as e:
                logger.warning("Git time machine inspection failed in context orchestrator: %s", e)

        # 6. User Prompt Assembly
        user_prompt = (
            f"TASK DIRECTIVE: {task_description}\n\n"
            f"TARGET FILE: {active_file_path} (Cursor at line {cursor_line})\n\n"
            f"CONTEXT SUMMARY: {len(context_blocks)} layers assembled ({total_tokens_accumulated} tokens)."
        )

        return AssembledPromptPackage(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            context_blocks=context_blocks,
            total_estimated_tokens=total_tokens_accumulated,
            allocation_plan=plan,
            metadata={
                "target_file": active_file_path,
                "cursor_line": cursor_line,
                "headroom_tokens": plan.generation_headroom,
            },
        )
