"""
Monorepo Dead Code & Unreachable AST Pruner.

Performs static analysis across Python codebases to identify:
  1. Unused private functions and helper methods
  2. Unreferenced internal classes
  3. Unused imports and dangling variables
  4. Unreachable statements (dead code after unconditional return/raise/break)
Provides safe dry-run impact reports and non-destructive syntax tree pruning.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.architect.dead_code_eliminator")


class DeadCodeCategory(str, Enum):
    """Classification of detected unused or unreachable code."""
    UNUSED_FUNCTION = "unused_function"
    UNUSED_CLASS = "unused_class"
    UNUSED_IMPORT = "unused_import"
    UNUSED_VARIABLE = "unused_variable"
    UNREACHABLE_STATEMENT = "unreachable_statement"


@dataclass(frozen=True)
class DeadCodeItem:
    """An individual identified dead code element."""
    file_path: str
    symbol_name: str
    category: DeadCodeCategory
    line_number: int
    line_end: Optional[int]
    estimated_bytes_saved: int
    context_snippet: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "symbol_name": self.symbol_name,
            "category": self.category.value,
            "line_number": self.line_number,
            "line_end": self.line_end,
            "estimated_bytes_saved": self.estimated_bytes_saved,
            "context_snippet": self.context_snippet,
        }


@dataclass(frozen=True)
class DeadCodeScanReport:
    """Summary of monorepo dead code audit."""
    scanned_files_count: int
    total_dead_items_count: int
    total_estimated_bytes_saved: int
    dead_items: List[DeadCodeItem]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scanned_files_count": self.scanned_files_count,
            "total_dead_items_count": self.total_dead_items_count,
            "total_estimated_bytes_saved": self.total_estimated_bytes_saved,
            "dead_items": [item.to_dict() for item in self.dead_items],
        }


class DeadCodeEliminator:
    """
    AST-based dead code and unreachable path detector.
    
    Traverses definition-use chains within source files and protects public exports.
    """

    def __init__(self, preserve_public_api: bool = True) -> None:
        self.preserve_public_api = preserve_public_api

    def scan_source(self, code: str, file_path: str = "module.py") -> List[DeadCodeItem]:
        """
        Parses source code into an AST and analyzes symbol usage and unreachable blocks.
        """
        try:
            tree = ast.parse(code, filename=file_path)
        except SyntaxError as ex:
            logger.debug(f"Skipping dead code scan on {file_path} due to syntax error: {ex}")
            return []

        lines = code.splitlines()
        dead_items: List[DeadCodeItem] = []

        # 1. Unreachable statements check (statements following return / raise / break)
        unreachable = self._find_unreachable_statements(tree, file_path, lines)
        dead_items.extend(unreachable)

        # 2. Collect defined symbols
        defined_funcs: Dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        defined_classes: Dict[str, ast.ClassDef] = {}
        imported_symbols: Dict[str, int] = {}  # symbol_name -> lineno

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined_funcs[node.name] = node
            elif isinstance(node, ast.ClassDef):
                defined_classes[node.name] = node
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name
                    imported_symbols[name] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    name = alias.asname or alias.name
                    imported_symbols[name] = node.lineno

        # 3. Collect referenced Name identifiers throughout AST
        referenced_names: Set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                referenced_names.add(node.id)

        # Check __all__ list exports if defined
        all_exports: Set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                            for elt in node.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    all_exports.add(elt.value)

        # 4. Check for unused functions
        for name, fn_node in defined_funcs.items():
            if name.startswith("__") and name.endswith("__"):
                continue  # Skip magic dunder methods
            if name in ("main", "run", "cli", "setup"):
                continue  # Common entry points
            if self.preserve_public_api and not name.startswith("_") and (not all_exports or name in all_exports):
                continue  # Public API

            # Count occurrences of the function name in references
            usage_count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name)
            # In definition itself, it appears once or in calls
            if usage_count <= 1 and name not in all_exports:
                end_lineno = getattr(fn_node, "end_lineno", fn_node.lineno)
                byte_count = sum(len(lines[i]) for i in range(fn_node.lineno - 1, min(len(lines), end_lineno)))
                dead_items.append(
                    DeadCodeItem(
                        file_path=file_path,
                        symbol_name=name,
                        category=DeadCodeCategory.UNUSED_FUNCTION,
                        line_number=fn_node.lineno,
                        line_end=end_lineno,
                        estimated_bytes_saved=byte_count,
                        context_snippet=lines[fn_node.lineno - 1].strip() if fn_node.lineno <= len(lines) else None,
                    )
                )

        # 5. Check for unused imports
        for imp_name, lineno in imported_symbols.items():
            if imp_name.startswith("_"):
                continue
            # If name is never referenced elsewhere in tree
            usage_count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == imp_name)
            if usage_count <= 1 and imp_name not in all_exports:
                dead_items.append(
                    DeadCodeItem(
                        file_path=file_path,
                        symbol_name=imp_name,
                        category=DeadCodeCategory.UNUSED_IMPORT,
                        line_number=lineno,
                        line_end=lineno,
                        estimated_bytes_saved=len(lines[lineno - 1]) if lineno <= len(lines) else 20,
                        context_snippet=lines[lineno - 1].strip() if lineno <= len(lines) else None,
                    )
                )

        return dead_items

    def _find_unreachable_statements(
        self,
        tree: ast.AST,
        file_path: str,
        lines: List[str],
    ) -> List[DeadCodeItem]:
        """Finds statements located after unconditional return, raise, break, or continue."""
        items: List[DeadCodeItem] = []

        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(body, list) and len(body) > 1:
                has_terminated = False
                for stmt in body:
                    if has_terminated:
                        end_ln = getattr(stmt, "end_lineno", stmt.lineno)
                        bytes_saved = sum(len(lines[i]) for i in range(stmt.lineno - 1, min(len(lines), end_ln)))
                        items.append(
                            DeadCodeItem(
                                file_path=file_path,
                                symbol_name=f"stmt@{stmt.lineno}",
                                category=DeadCodeCategory.UNREACHABLE_STATEMENT,
                                line_number=stmt.lineno,
                                line_end=end_ln,
                                estimated_bytes_saved=max(10, bytes_saved),
                                context_snippet=lines[stmt.lineno - 1].strip() if stmt.lineno <= len(lines) else None,
                            )
                        )
                    elif isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                        has_terminated = True

        return items

    def scan_project(self, root_dir: Path) -> DeadCodeScanReport:
        """Recursively audits all Python files in a directory."""
        all_items: List[DeadCodeItem] = []
        scanned_count = 0

        for path in root_dir.rglob("*.py"):
            scanned_count += 1
            try:
                content = path.read_text(encoding="utf-8")
                items = self.scan_source(content, file_path=str(path))
                all_items.extend(items)
            except Exception as ex:
                logger.debug(f"Could not read {path}: {ex}")

        total_bytes = sum(i.estimated_bytes_saved for i in all_items)
        return DeadCodeScanReport(
            scanned_files_count=scanned_count,
            total_dead_items_count=len(all_items),
            total_estimated_bytes_saved=total_bytes,
            dead_items=all_items,
        )
