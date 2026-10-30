"""
Structured Priority-Weighted Prompt Nodes for the Priompt Engine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from krone.prompt_compiler.token_estimator import estimate_tokens


class PromptNodeKind(str, Enum):
    SystemInstruction = "system_instruction"
    KroneForgeRules = "kroneforge_rules"
    ActiveCursorExcerpt = "active_cursor_excerpt"
    RecentEditHistory = "recent_edit_history"
    LspLintDiagnostics = "lsp_lint_diagnostics"
    LspCallGraph = "lsp_call_graph"
    RetrievedAstChunk = "retrieved_ast_chunk"
    TerminalOutput = "terminal_output"
    ConversationHistory = "conversation_history"
    UserQuery = "user_query"


# Default priority tiers (0.0 - 100.0)
DEFAULT_PRIORITIES: Dict[PromptNodeKind, float] = {
    PromptNodeKind.UserQuery: 100.0,
    PromptNodeKind.ActiveCursorExcerpt: 95.0,
    PromptNodeKind.KroneForgeRules: 90.0,
    PromptNodeKind.SystemInstruction: 85.0,
    PromptNodeKind.LspLintDiagnostics: 75.0,
    PromptNodeKind.LspCallGraph: 65.0,
    PromptNodeKind.RetrievedAstChunk: 55.0,
    PromptNodeKind.RecentEditHistory: 45.0,
    PromptNodeKind.TerminalOutput: 35.0,
    PromptNodeKind.ConversationHistory: 25.0,
}


@dataclass
class PromptNode:
    id: str
    kind: PromptNodeKind
    content: str
    priority: float
    is_mandatory: bool = False
    header: Optional[str] = None
    token_count: int = field(init=False)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        formatted = self.to_formatted_string()
        self.token_count = estimate_tokens(formatted)

    def to_formatted_string(self) -> str:
        if self.header:
            return f"=== {self.header} ===\n{self.content}"
        return self.content

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            "priority": self.priority,
            "is_mandatory": self.is_mandatory,
            "header": self.header,
            "token_count": self.token_count,
            "metadata": self.metadata,
        }
