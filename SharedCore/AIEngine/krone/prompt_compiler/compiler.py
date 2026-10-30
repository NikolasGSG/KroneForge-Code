"""
Declarative Priompt Compiler for KroneForge Local AI Daemon.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from krone.prompt_compiler.nodes import (
    DEFAULT_PRIORITIES,
    PromptNode,
    PromptNodeKind,
)
from krone.prompt_compiler.pruner import BinarySearchTokenPruner, PruneResult
from krone.prompt_compiler.token_estimator import estimate_tokens

logger = logging.getLogger("krone.prompt_compiler")


@dataclass
class CompiledPrompt:
    system_prompt: str
    user_prompt: str
    messages: List[Dict[str, str]]
    full_compiled_text: str
    total_tokens: int
    token_budget: int
    budget_headroom: int
    budget_utilization_percent: float
    kept_nodes: List[Dict[str, Any]]
    pruned_nodes: List[Dict[str, Any]]


class PriomptCompiler:
    """
    Declarative priority-weighted prompt compiler based on Anysphere's Priompt.
    Manages structured prompt construction, deterministic binary-search token pruning,
    and model-ready serialization.
    """

    def __init__(self) -> None:
        self.nodes: List[PromptNode] = []
        self._node_counter = 0

    def _next_id(self, prefix: str) -> str:
        self._node_counter += 1
        return f"{prefix}_{self._node_counter}"

    def add_node(self, node: PromptNode) -> PriomptCompiler:
        self.nodes.append(node)
        return self

    def add_system_instruction(
        self,
        content: str,
        priority: Optional[float] = None,
        is_mandatory: bool = True,
    ) -> PriomptCompiler:
        node = PromptNode(
            id=self._next_id("sys"),
            kind=PromptNodeKind.SystemInstruction,
            content=content,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.SystemInstruction],
            is_mandatory=is_mandatory,
            header="SYSTEM INSTRUCTION",
        )
        return self.add_node(node)

    def add_rules(
        self,
        rules: List[str],
        priority: Optional[float] = None,
    ) -> PriomptCompiler:
        if not rules:
            return self
        content = "\n".join(f"- {r}" for r in rules)
        node = PromptNode(
            id=self._next_id("rules"),
            kind=PromptNodeKind.KroneForgeRules,
            content=content,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.KroneForgeRules],
            is_mandatory=False,
            header="KRONEFORGE ARCHITECTURAL RULES",
        )
        return self.add_node(node)

    def add_cursor_context(
        self,
        file_path: str,
        line_number: int,
        content: str,
        priority: Optional[float] = None,
        is_mandatory: bool = True,
    ) -> PriomptCompiler:
        header = f"ACTIVE CURSOR EXCERPT ({file_path} @ Line {line_number})"
        node = PromptNode(
            id=self._next_id("cursor"),
            kind=PromptNodeKind.ActiveCursorExcerpt,
            content=content,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.ActiveCursorExcerpt],
            is_mandatory=is_mandatory,
            header=header,
            metadata={"file_path": file_path, "line_number": line_number},
        )
        return self.add_node(node)

    def add_lsp_diagnostics(
        self,
        diagnostics: List[Dict[str, Any]],
        priority: Optional[float] = None,
    ) -> PriomptCompiler:
        if not diagnostics:
            return self
        lines = []
        for d in diagnostics:
            lines.append(f"Line {d.get('line', '?')}: [{d.get('severity', 'ERROR')}] {d.get('message', '')}")
        content = "\n".join(lines)
        node = PromptNode(
            id=self._next_id("lsp_diag"),
            kind=PromptNodeKind.LspLintDiagnostics,
            content=content,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.LspLintDiagnostics],
            is_mandatory=False,
            header="ACTIVE LSP COMPILER & LINT DIAGNOSTICS",
        )
        return self.add_node(node)

    def add_call_graph(
        self,
        neighbors: List[Dict[str, Any]],
        priority: Optional[float] = None,
    ) -> PriomptCompiler:
        if not neighbors:
            return self
        lines = []
        for n in neighbors:
            lines.append(f"- {n.get('symbol_name', '')} in {n.get('document_uri', '')} (Hop {n.get('hop_distance', 1)}): {n.get('signature', '')}")
        content = "\n".join(lines)
        node = PromptNode(
            id=self._next_id("call_graph"),
            kind=PromptNodeKind.LspCallGraph,
            content=content,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.LspCallGraph],
            is_mandatory=False,
            header="LSP CALL-GRAPH NEIGHBORHOOD & TYPE SIGNATURES",
        )
        return self.add_node(node)

    def add_retrieved_chunks(
        self,
        chunks: List[Dict[str, Any]],
        priority: Optional[float] = None,
    ) -> PriomptCompiler:
        if not chunks:
            return self
        p = priority or DEFAULT_PRIORITIES[PromptNodeKind.RetrievedAstChunk]
        for c in chunks:
            cid = c.get("chunk_id", self._next_id("rag"))
            file_path = c.get("file_path", "")
            lines = f"L{c.get('start_line', 1)}-L{c.get('end_line', 1)}"
            header = f"RELEVANT AST CHUNK: {file_path} {lines} [{c.get('symbol_name', '')}]"
            node = PromptNode(
                id=cid,
                kind=PromptNodeKind.RetrievedAstChunk,
                content=c.get("content", ""),
                priority=p,
                is_mandatory=False,
                header=header,
                metadata=c,
            )
            self.add_node(node)
        return self

    def add_recent_edits(
        self,
        edits: List[Dict[str, Any]],
        priority: Optional[float] = None,
    ) -> PriomptCompiler:
        if not edits:
            return self
        lines = []
        for e in edits:
            lines.append(f"Edit on {e.get('file_path', '')}: {e.get('diff_summary', '')}")
        content = "\n".join(lines)
        node = PromptNode(
            id=self._next_id("edits"),
            kind=PromptNodeKind.RecentEditHistory,
            content=content,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.RecentEditHistory],
            is_mandatory=False,
            header="RECENT DEVELOPER EDITS & UNCOMMITTED CHANGES",
        )
        return self.add_node(node)

    def add_terminal_output(
        self,
        output: str,
        priority: Optional[float] = None,
    ) -> PriomptCompiler:
        if not output.strip():
            return self
        node = PromptNode(
            id=self._next_id("term"),
            kind=PromptNodeKind.TerminalOutput,
            content=output,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.TerminalOutput],
            is_mandatory=False,
            header="RECENT TERMINAL EXECUTION OUTPUT",
        )
        return self.add_node(node)

    def add_conversation_history(
        self,
        history: List[Dict[str, str]],
        priority: Optional[float] = None,
    ) -> PriomptCompiler:
        if not history:
            return self
        p = priority or DEFAULT_PRIORITIES[PromptNodeKind.ConversationHistory]
        # Assign decaying recency priority
        for idx, turn in enumerate(history):
            role = turn.get("role", "user")
            content = turn.get("content", "")
            # More recent turns have slightly higher priority
            turn_priority = p + (idx * 0.5)
            node = PromptNode(
                id=self._next_id(f"turn_{role}"),
                kind=PromptNodeKind.ConversationHistory,
                content=f"{role.upper()}: {content}",
                priority=turn_priority,
                is_mandatory=False,
                header=f"CONVERSATION TURN ({role.upper()})",
            )
            self.add_node(node)
        return self

    def add_user_query(
        self,
        query: str,
        priority: Optional[float] = None,
        is_mandatory: bool = True,
    ) -> PriomptCompiler:
        node = PromptNode(
            id=self._next_id("user_query"),
            kind=PromptNodeKind.UserQuery,
            content=query,
            priority=priority or DEFAULT_PRIORITIES[PromptNodeKind.UserQuery],
            is_mandatory=is_mandatory,
            header="DEVELOPER REQUEST",
        )
        return self.add_node(node)

    def compile(self, token_budget: int = 8192) -> CompiledPrompt:
        """
        Executes priority compilation with binary-search token pruning.
        """
        prune_result: PruneResult = BinarySearchTokenPruner.prune(self.nodes, token_budget)

        system_parts = []
        user_parts = []
        messages = []

        for node in prune_result.kept_nodes:
            formatted = node.to_formatted_string()
            if node.kind in (PromptNodeKind.SystemInstruction, PromptNodeKind.KroneForgeRules):
                system_parts.append(formatted)
            elif node.kind == PromptNodeKind.ConversationHistory:
                role = "assistant" if "ASSISTANT:" in formatted else "user"
                clean_content = formatted.split(":", 1)[-1].strip()
                messages.append({"role": role, "content": clean_content})
            else:
                user_parts.append(formatted)

        final_system_prompt = "\n\n".join(system_parts)
        final_user_prompt = "\n\n".join(user_parts)

        # Standard OpenAI / ChatML message sequence
        final_messages = []
        if final_system_prompt:
            final_messages.append({"role": "system", "content": final_system_prompt})
        final_messages.extend(messages)
        if final_user_prompt:
            final_messages.append({"role": "user", "content": final_user_prompt})

        full_compiled = f"{final_system_prompt}\n\n{final_user_prompt}".strip()
        utilization = (prune_result.total_tokens_used / token_budget * 100.0) if token_budget > 0 else 0.0

        return CompiledPrompt(
            system_prompt=final_system_prompt,
            user_prompt=final_user_prompt,
            messages=final_messages,
            full_compiled_text=full_compiled,
            total_tokens=prune_result.total_tokens_used,
            token_budget=token_budget,
            budget_headroom=prune_result.budget_headroom,
            budget_utilization_percent=round(utilization, 2),
            kept_nodes=[n.to_dict() for n in prune_result.kept_nodes],
            pruned_nodes=[n.to_dict() for n in prune_result.pruned_nodes],
        )
