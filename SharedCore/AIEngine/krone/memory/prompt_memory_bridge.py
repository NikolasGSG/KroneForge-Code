"""
Memory-to-Priompt Bridge for Session Continuity and Recency Weighting.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from krone.prompt_compiler.compiler import PriomptCompiler
from krone.prompt_compiler.nodes import PromptNode, PromptNodeKind

logger = logging.getLogger("krone.memory.prompt_bridge")


class PromptMemoryBridge:
    """
    Supplies contextual memories, conversation sessions, and active file
    diff histories into the PriomptCompiler with recency decay priorities.
    """

    def __init__(self, memory_store: Optional[Any] = None) -> None:
        self.memory_store = memory_store

    def attach_conversation_history(
        self,
        compiler: PriomptCompiler,
        turns: List[Dict[str, str]],
        base_priority: float = 25.0,
    ) -> None:
        """Injects past conversation turns with recency priority ramp."""
        total_turns = len(turns)
        for idx, turn in enumerate(turns):
            role = turn.get("role", "user")
            content = turn.get("content", "")
            # More recent turns have higher priority
            recency_boost = (idx / max(1, total_turns)) * 15.0
            turn_priority = base_priority + recency_boost

            node = PromptNode(
                id=f"history_turn_{idx}_{role}",
                kind=PromptNodeKind.ConversationHistory,
                content=f"{role.upper()}: {content}",
                priority=round(turn_priority, 2),
                is_mandatory=False,
                header=f"PAST CONVERSATION ({role.upper()})",
            )
            compiler.add_node(node)

    def attach_recent_file_edits(
        self,
        compiler: PriomptCompiler,
        recent_edits: List[Dict[str, Any]],
        base_priority: float = 45.0,
    ) -> None:
        """Injects recent uncommitted edits and diff summaries."""
        for idx, edit in enumerate(recent_edits):
            file_path = edit.get("file_path", "unknown")
            diff_text = edit.get("diff", edit.get("content", ""))
            node = PromptNode(
                id=f"recent_edit_{idx}",
                kind=PromptNodeKind.RecentEditHistory,
                content=f"File: {file_path}\n{diff_text}",
                priority=base_priority + idx,
                is_mandatory=False,
                header=f"RECENT EDIT ({file_path})",
                metadata=edit,
            )
            compiler.add_node(node)
