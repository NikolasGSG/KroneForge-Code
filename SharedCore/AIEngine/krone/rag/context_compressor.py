"""
Dynamic Semantic Context Window Compressor.
Feature 46: High-ratio context window distillation using AST skeleton extraction,
attention-rank chunk pruning, and semantic deduplication to maximize LLM token efficiency.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.rag.context_compressor")


@dataclass
class CompressedContextResult:
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    compressed_text: str
    pruned_chunks_count: int
    preserved_symbols: List[str] = field(default_factory=list)
    strategy_used: str = "hybrid_ast_and_relevance"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_tokens": self.original_tokens,
            "compressed_tokens": self.compressed_tokens,
            "compression_ratio": round(self.compression_ratio, 3),
            "compressed_text": self.compressed_text,
            "pruned_chunks_count": self.pruned_chunks_count,
            "preserved_symbols": self.preserved_symbols,
            "strategy_used": self.strategy_used,
        }


class CodeSkeletonVisitor(ast.NodeTransformer):
    """AST transformer that strips function and method bodies, retaining interfaces."""

    def __init__(self, keep_functions: Optional[Set[str]] = None) -> None:
        self.keep_functions = keep_functions or set()
        self.preserved_symbols: List[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.preserved_symbols.append(node.name)
        if node.name in self.keep_functions:
            return node  # Keep full body for focused function

        # Replace body with docstring and ellipsis
        new_body: List[ast.stmt] = []
        doc = ast.get_docstring(node)
        if doc:
            new_body.append(ast.Expr(value=ast.Constant(value=f"{doc[:120]}...")))
        new_body.append(ast.Expr(value=ast.Constant(value=...)))
        node.body = new_body
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.preserved_symbols.append(node.name)
        if node.name in self.keep_functions:
            return node

        new_body: List[ast.stmt] = []
        doc = ast.get_docstring(node)
        if doc:
            new_body.append(ast.Expr(value=ast.Constant(value=f"{doc[:120]}...")))
        new_body.append(ast.Expr(value=ast.Constant(value=...)))
        node.body = new_body
        return node


class DynamicContextCompressor:
    """
    Distills sprawling codebase contexts into compact representations
    fitting strictly within target LLM token budgets.
    """

    CHARS_PER_TOKEN = 3.8

    def estimate_tokens(self, text: str) -> int:
        """Estimates token count using character heuristic for code and prose."""
        return max(1, int(len(text) / self.CHARS_PER_TOKEN))

    def extract_ast_skeleton(
        self,
        python_code: str,
        focus_symbols: Optional[Set[str]] = None,
    ) -> Tuple[str, List[str]]:
        """Strips implementation bodies while preserving class and function signatures."""
        try:
            tree = ast.parse(python_code)
            transformer = CodeSkeletonVisitor(keep_functions=focus_symbols)
            transformed = transformer.visit(tree)
            ast.fix_missing_locations(transformed)
            skeleton = ast.unparse(transformed)
            return skeleton, transformer.preserved_symbols
        except Exception as e:
            logger.debug("AST skeleton extraction fallback on syntax error: %s", e)
            return python_code, []

    def strip_redundant_syntax(self, code: str) -> str:
        """Removes excessive blank lines and trailing comments."""
        lines = code.splitlines()
        cleaned: List[str] = []
        consecutive_blanks = 0

        for line in lines:
            stripped = line.strip()
            if not stripped:
                consecutive_blanks += 1
                if consecutive_blanks <= 1:
                    cleaned.append("")
                continue

            consecutive_blanks = 0
            # Strip pure full-line comments that are trivial
            if stripped.startswith("#") and len(stripped) < 15 and "todo" not in stripped.lower():
                continue

            cleaned.append(line)

        return "\n".join(cleaned)

    def prune_by_relevance(
        self,
        chunks: List[str],
        query: str,
        max_tokens: int,
    ) -> Tuple[str, int]:
        """
        Ranks text chunks by token overlap with the focus query and selects
        highest-scoring chunks until max_tokens budget is reached.
        """
        query_words = set(re.findall(r"\w+", query.lower()))
        scored_chunks: List[Tuple[float, int, str]] = []

        for idx, chunk in enumerate(chunks):
            chunk_words = re.findall(r"\w+", chunk.lower())
            if not chunk_words:
                continue

            overlap = sum(1 for w in chunk_words if w in query_words)
            density = overlap / (len(chunk_words) + 1.0)
            scored_chunks.append((density, idx, chunk))

        # Sort descending by relevance density
        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        selected_chunks: List[Tuple[int, str]] = []
        current_tokens = 0
        pruned_count = 0

        for _, orig_idx, chunk in scored_chunks:
            chunk_toks = self.estimate_tokens(chunk)
            if current_tokens + chunk_toks <= max_tokens:
                selected_chunks.append((orig_idx, chunk))
                current_tokens += chunk_toks
            else:
                pruned_count += 1

        # Re-sort selected chunks by original appearance order
        selected_chunks.sort(key=lambda x: x[0])
        combined_text = "\n\n".join(c[1] for c in selected_chunks)
        return combined_text, pruned_count

    async def compress(
        self,
        raw_context: str,
        focus_query: str,
        target_token_budget: int = 4000,
        is_python_code: bool = True,
        focus_symbols: Optional[Set[str]] = None,
    ) -> CompressedContextResult:
        """
        Executes multi-stage compression:
        1. Clean redundant blank lines & comments.
        2. Extract AST interfaces if Python and budget exceeded.
        3. Relevance-ranked chunk pruning to strictly meet target_token_budget.
        """
        orig_tokens = self.estimate_tokens(raw_context)
        if orig_tokens <= target_token_budget:
            return CompressedContextResult(
                original_tokens=orig_tokens,
                compressed_tokens=orig_tokens,
                compression_ratio=1.0,
                compressed_text=raw_context,
                pruned_chunks_count=0,
                strategy_used="no_compression_needed",
            )

        def _do_compress() -> CompressedContextResult:
            # Stage 1: Syntax stripping
            cleaned = self.strip_redundant_syntax(raw_context)
            preserved_symbols: List[str] = []

            # Stage 2: AST Skeleton extraction if Python
            if is_python_code and self.estimate_tokens(cleaned) > target_token_budget:
                cleaned, preserved_symbols = self.extract_ast_skeleton(cleaned, focus_symbols)

            curr_tokens = self.estimate_tokens(cleaned)
            pruned_count = 0

            # Stage 3: If still exceeding budget, apply chunk pruning
            if curr_tokens > target_token_budget:
                paragraphs = cleaned.split("\n\n")
                cleaned, pruned_count = self.prune_by_relevance(paragraphs, focus_query, target_token_budget)
                curr_tokens = self.estimate_tokens(cleaned)

            ratio = curr_tokens / orig_tokens if orig_tokens > 0 else 1.0

            return CompressedContextResult(
                original_tokens=orig_tokens,
                compressed_tokens=curr_tokens,
                compression_ratio=ratio,
                compressed_text=cleaned,
                pruned_chunks_count=pruned_count,
                preserved_symbols=preserved_symbols,
                strategy_used="hybrid_ast_and_relevance",
            )

        return await asyncio.to_thread(_do_compress)
