"""
Hierarchical Multi-Index RAG Router & Semantic Query Dispatcher.

Routes developer queries to specialized knowledge indices:
  1. AST Code Index: definitions, classes, functions, struct implementations
  2. Architecture & Design Index: system masterplans, data flows, invariants
  3. Git History & Diff Index: commit logs, recent regressions, author provenance
  4. Diagnostic & Error Index: exception logs, test failures, compiler diagnostics
Applies intent classification and executes Reciprocal Rank Fusion (RRF) across
multi-index retrieval responses.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("krone.rag.hierarchical_rag_router")


class IndexTarget(str, Enum):
    """Specialized knowledge retrieval domains."""
    CODE_AST = "code_ast"
    ARCHITECTURE_DESIGN = "architecture_design"
    GIT_HISTORY = "git_history"
    DIAGNOSTICS_ERRORS = "diagnostics_errors"
    GENERAL_KNOWLEDGE = "general_knowledge"


@dataclass(frozen=True)
class IndexRouteDecision:
    """Routing plan specifying target indices and relative search weights."""
    primary_target: IndexTarget
    secondary_targets: List[IndexTarget]
    target_weights: Dict[IndexTarget, float]
    classified_intent: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_target": self.primary_target.value,
            "secondary_targets": [t.value for t in self.secondary_targets],
            "target_weights": {k.value: round(v, 2) for k, v in self.target_weights.items()},
            "classified_intent": self.classified_intent,
            "confidence": round(self.confidence, 3),
        }


@dataclass(frozen=True)
class RoutedRetrievedChunk:
    """Document snippet retrieved from a specific index."""
    chunk_id: str
    source_index: IndexTarget
    text: str
    initial_score: float
    fused_score: float = 0.0


class HierarchicalRAGRouter:
    """
    Semantic query intent classifier and multi-index dispatcher.
    """

    # Keyword heuristics for fast, zero-dependency routing
    AST_KEYWORDS = {
        "class", "def", "fn", "struct", "enum", "function", "method", "trait",
        "implementation", "interface", "signature", "parameter", "return", "type",
    }
    ARCH_KEYWORDS = {
        "architecture", "design", "data flow", "masterplan", "subsystem", "diagram",
        "protocol", "topology", "pipeline", "invariants", "overview", "system",
    }
    GIT_KEYWORDS = {
        "commit", "diff", "blame", "history", "recent", "author", "merge",
        "branch", "revert", "changelog", "pr", "pull request",
    }
    DIAG_KEYWORDS = {
        "error", "exception", "failed", "panic", "crash", "bug", "traceback",
        "timeout", "deadlock", "test failure", "compile error", "assert",
    }

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = max(1, int(rrf_k))

    def route_query(self, query: str) -> IndexRouteDecision:
        """
        Classifies incoming query into primary and secondary target indices.
        """
        lower = query.lower()
        words = set(re.findall(r"[a-z0-9_]+", lower))

        scores: Dict[IndexTarget, float] = {
            IndexTarget.CODE_AST: len(words & self.AST_KEYWORDS) * 1.5,
            IndexTarget.ARCHITECTURE_DESIGN: len(words & self.ARCH_KEYWORDS) * 1.5,
            IndexTarget.GIT_HISTORY: len(words & self.GIT_KEYWORDS) * 2.0,
            IndexTarget.DIAGNOSTICS_ERRORS: len(words & self.DIAG_KEYWORDS) * 2.0,
            IndexTarget.GENERAL_KNOWLEDGE: 0.5,
        }

        # Check for path-like references (e.g. .py, .rs, /)
        if any(ext in lower for ext in (".py", ".rs", ".ts", ".toml", "/", "\\")):
            scores[IndexTarget.CODE_AST] += 3.0

        # Sort targets by score
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary = ranked[0][0]
        primary_score = ranked[0][1]

        # Determine secondaries with non-zero scores
        secondaries = [
            t for t, s in ranked[1:] if s > 0.5 and t != IndexTarget.GENERAL_KNOWLEDGE
        ]

        # Calculate normalized weights
        total_score = sum(s for _, s in ranked[:3]) or 1.0
        weights = {t: max(0.1, s / total_score) for t, s in ranked[:3]}

        intent_desc = f"Search targeting {primary.value}"
        conf = min(0.99, max(0.50, primary_score / (total_score + 1.0)))

        return IndexRouteDecision(
            primary_target=primary,
            secondary_targets=secondaries,
            target_weights=weights,
            classified_intent=intent_desc,
            confidence=conf,
        )

    def fuse_multi_index_results(
        self,
        index_results: Dict[IndexTarget, Sequence[Tuple[str, str, float]]],
        route_decision: IndexRouteDecision,
    ) -> List[RoutedRetrievedChunk]:
        """
        Merges results from multiple indices using Reciprocal Rank Fusion (RRF):
          RRF_Score = sum_{idx} (weight_idx / (k + rank_i))
        """
        fused_scores: Dict[str, float] = {}
        chunk_map: Dict[str, RoutedRetrievedChunk] = {}

        for index_target, results in index_results.items():
            idx_weight = route_decision.target_weights.get(index_target, 0.5)

            for rank, (chunk_id, text, orig_score) in enumerate(results, 1):
                rrf_contrib = idx_weight / (self.rrf_k + rank)
                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + rrf_contrib

                if chunk_id not in chunk_map:
                    chunk_map[chunk_id] = RoutedRetrievedChunk(
                        chunk_id=chunk_id,
                        source_index=index_target,
                        text=text,
                        initial_score=orig_score,
                        fused_score=0.0,
                    )

        # Sort descending by fused RRF score
        sorted_ids = sorted(fused_scores.keys(), key=lambda cid: fused_scores[cid], reverse=True)

        final_chunks: List[RoutedRetrievedChunk] = []
        for cid in sorted_ids:
            chunk = chunk_map[cid]
            final_chunks.append(
                RoutedRetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source_index=chunk.source_index,
                    text=chunk.text,
                    initial_score=chunk.initial_score,
                    fused_score=fused_scores[cid],
                )
            )

        return final_chunks
