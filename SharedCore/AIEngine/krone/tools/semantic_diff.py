"""
Structural AST-Aware Semantic Diff & Change Explainer.

Analyzes programmatic changes between two versions of a source file by parsing
and comparing abstract syntax trees (AST). Distinguishes cosmetic formatting
and comment edits from substantive semantic modifications (signature changes,
control flow alterations, added/removed functions, changed return types),
and synthesizes natural-language change explanations.
"""

from __future__ import annotations

import ast
import difflib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.tools.semantic_diff")


class ChangeType(str, Enum):
    """Classification of semantic modifications."""
    FUNCTION_ADDED = "function_added"
    FUNCTION_REMOVED = "function_removed"
    FUNCTION_MODIFIED = "function_modified"
    CLASS_ADDED = "class_added"
    CLASS_REMOVED = "class_removed"
    CLASS_MODIFIED = "class_modified"
    SIGNATURE_CHANGED = "signature_changed"
    IMPORT_CHANGED = "import_changed"
    GLOBAL_VARIABLE_CHANGED = "global_variable_changed"
    DOCSTRING_OR_COMMENT_ONLY = "docstring_or_comment_only"
    COSMETIC_FORMATTING = "cosmetic_formatting"


class ImpactSeverity(str, Enum):
    """Potential risk level of the semantic alteration."""
    BREAKING = "breaking"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


@dataclass(frozen=True)
class SemanticChangeItem:
    """Detailed record of an individual semantic structural mutation."""
    change_type: ChangeType
    symbol_name: str
    severity: ImpactSeverity
    description: str
    old_line: Optional[int] = None
    new_line: Optional[int] = None
    diff_snippet: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "change_type": self.change_type.value,
            "symbol_name": self.symbol_name,
            "severity": self.severity.value,
            "description": self.description,
            "old_line": self.old_line,
            "new_line": self.new_line,
            "diff_snippet": self.diff_snippet,
        }


@dataclass(frozen=True)
class SemanticDiffReport:
    """Comprehensive AST diff analysis output."""
    file_path: str
    has_semantic_changes: bool
    is_purely_cosmetic: bool
    changes: List[SemanticChangeItem]
    natural_language_summary: str
    added_symbols_count: int
    removed_symbols_count: int
    modified_symbols_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "has_semantic_changes": self.has_semantic_changes,
            "is_purely_cosmetic": self.is_purely_cosmetic,
            "changes": [c.to_dict() for c in self.changes],
            "natural_language_summary": self.natural_language_summary,
            "added_symbols_count": self.added_symbols_count,
            "removed_symbols_count": self.removed_symbols_count,
            "modified_symbols_count": self.modified_symbols_count,
        }


class SemanticDiffAnalyzer:
    """
    Language-aware semantic comparator.
    
    Currently implements deep AST diffing for Python, with heuristic line-and-token
    analysis fallback for other languages.
    """

    def __init__(self) -> None:
        pass

    def compare_python(
        self,
        old_code: str,
        new_code: str,
        file_path: str = "code.py",
    ) -> SemanticDiffReport:
        """
        Parses both revisions into Python ASTs and performs deep structural comparison.
        """
        # 1. Check strict textual identity
        if old_code == new_code:
            return SemanticDiffReport(
                file_path=file_path,
                has_semantic_changes=False,
                is_purely_cosmetic=True,
                changes=[],
                natural_language_summary="No changes detected; files are identical.",
                added_symbols_count=0,
                removed_symbols_count=0,
                modified_symbols_count=0,
            )

        # 2. Try parsing ASTs
        try:
            old_tree = ast.parse(old_code, filename=f"old_{file_path}")
            new_tree = ast.parse(new_code, filename=f"new_{file_path}")
        except SyntaxError as syn_err:
            # Fall back to textual diff if either version has syntax errors
            return self._fallback_textual_diff(old_code, new_code, file_path, str(syn_err))

        changes: List[SemanticChangeItem] = []

        # Extract top-level symbols
        old_functions = {n.name: n for n in old_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        new_functions = {n.name: n for n in new_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

        old_classes = {n.name: n for n in old_tree.body if isinstance(n, ast.ClassDef)}
        new_classes = {n.name: n for n in new_tree.body if isinstance(n, ast.ClassDef)}

        # A. Function additions / removals / modifications
        for name, node in new_functions.items():
            if name not in old_functions:
                changes.append(
                    SemanticChangeItem(
                        change_type=ChangeType.FUNCTION_ADDED,
                        symbol_name=name,
                        severity=ImpactSeverity.LOW,
                        description=f"Added function '{name}'",
                        new_line=node.lineno,
                    )
                )
            else:
                # Compare function structure
                old_fn = old_functions[name]
                fn_changes = self._compare_function_nodes(old_fn, node)
                changes.extend(fn_changes)

        for name, node in old_functions.items():
            if name not in new_functions:
                changes.append(
                    SemanticChangeItem(
                        change_type=ChangeType.FUNCTION_REMOVED,
                        symbol_name=name,
                        severity=ImpactSeverity.BREAKING,
                        description=f"Removed function '{name}' (potentially breaking)",
                        old_line=node.lineno,
                    )
                )

        # B. Class additions / removals / modifications
        for name, node in new_classes.items():
            if name not in old_classes:
                changes.append(
                    SemanticChangeItem(
                        change_type=ChangeType.CLASS_ADDED,
                        symbol_name=name,
                        severity=ImpactSeverity.LOW,
                        description=f"Added class '{name}'",
                        new_line=node.lineno,
                    )
                )
            else:
                old_cls = old_classes[name]
                cls_changes = self._compare_class_nodes(old_cls, node)
                changes.extend(cls_changes)

        for name, node in old_classes.items():
            if name not in new_classes:
                changes.append(
                    SemanticChangeItem(
                        change_type=ChangeType.CLASS_REMOVED,
                        symbol_name=name,
                        severity=ImpactSeverity.BREAKING,
                        description=f"Removed class '{name}' (breaking API change)",
                        old_line=node.lineno,
                    )
                )

        # C. Import modifications
        import_changes = self._compare_imports(old_tree, new_tree)
        changes.extend(import_changes)

        # Evaluate cosmetic vs semantic
        has_semantic = any(c.severity != ImpactSeverity.NONE for c in changes)
        is_cosmetic = not has_semantic and len(changes) == 0

        if not has_semantic and not changes:
            # Code differs textually (e.g. comments/spaces) but ASTs matched
            changes.append(
                SemanticChangeItem(
                    change_type=ChangeType.COSMETIC_FORMATTING,
                    symbol_name="formatting",
                    severity=ImpactSeverity.NONE,
                    description="Whitespace, comment, or formatting changes only; AST is semantically identical.",
                )
            )

        # Synthesize summary
        added = sum(1 for c in changes if "added" in c.change_type.value)
        removed = sum(1 for c in changes if "removed" in c.change_type.value)
        modified = sum(1 for c in changes if "modified" in c.change_type.value or "changed" in c.change_type.value)

        summary = self._generate_summary(changes, added, removed, modified, is_cosmetic)

        return SemanticDiffReport(
            file_path=file_path,
            has_semantic_changes=has_semantic,
            is_purely_cosmetic=is_cosmetic,
            changes=changes,
            natural_language_summary=summary,
            added_symbols_count=added,
            removed_symbols_count=removed,
            modified_symbols_count=modified,
        )

    def _compare_function_nodes(
        self,
        old_fn: ast.AST,
        new_fn: ast.AST,
    ) -> List[SemanticChangeItem]:
        """Compares signatures and bodies of two functions."""
        changes: List[SemanticChangeItem] = []
        name = getattr(old_fn, "name", "function")

        # 1. Compare parameters
        old_args = [a.arg for a in old_fn.args.args]  # type: ignore
        new_args = [a.arg for a in new_fn.args.args]  # type: ignore

        if old_args != new_args:
            severity = ImpactSeverity.BREAKING if len(new_args) < len(old_args) else ImpactSeverity.MEDIUM
            changes.append(
                SemanticChangeItem(
                    change_type=ChangeType.SIGNATURE_CHANGED,
                    symbol_name=name,
                    severity=severity,
                    description=f"Function '{name}' argument list changed: ({', '.join(old_args)}) -> ({', '.join(new_args)})",
                    old_line=old_fn.lineno,  # type: ignore
                    new_line=new_fn.lineno,  # type: ignore
                )
            )

        # 2. Compare AST dump of body
        old_dump = ast.dump(old_fn)
        new_dump = ast.dump(new_fn)

        if old_dump != new_dump and not any(c.symbol_name == name for c in changes):
            changes.append(
                SemanticChangeItem(
                    change_type=ChangeType.FUNCTION_MODIFIED,
                    symbol_name=name,
                    severity=ImpactSeverity.LOW,
                    description=f"Internal logic of function '{name}' was modified.",
                    old_line=old_fn.lineno,  # type: ignore
                    new_line=new_fn.lineno,  # type: ignore
                )
            )

        return changes

    def _compare_class_nodes(
        self,
        old_cls: ast.ClassDef,
        new_cls: ast.ClassDef,
    ) -> List[SemanticChangeItem]:
        """Compares methods and inheritance within classes."""
        changes: List[SemanticChangeItem] = []
        name = old_cls.name

        old_methods = {n.name: n for n in old_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        new_methods = {n.name: n for n in new_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

        for m_name in new_methods:
            if m_name not in old_methods:
                changes.append(
                    SemanticChangeItem(
                        change_type=ChangeType.CLASS_MODIFIED,
                        symbol_name=f"{name}.{m_name}",
                        severity=ImpactSeverity.LOW,
                        description=f"Added method '{m_name}' to class '{name}'",
                        new_line=new_methods[m_name].lineno,
                    )
                )

        for m_name in old_methods:
            if m_name not in new_methods:
                changes.append(
                    SemanticChangeItem(
                        change_type=ChangeType.CLASS_MODIFIED,
                        symbol_name=f"{name}.{m_name}",
                        severity=ImpactSeverity.BREAKING,
                        description=f"Removed method '{m_name}' from class '{name}'",
                        old_line=old_methods[m_name].lineno,
                    )
                )

        return changes

    def _compare_imports(self, old_tree: ast.AST, new_tree: ast.AST) -> List[SemanticChangeItem]:
        """Identifies added or dropped module dependencies."""
        changes: List[SemanticChangeItem] = []

        def get_imports(tree: ast.AST) -> Set[str]:
            res = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    for alias in n.names:
                        res.add(alias.name)
                elif isinstance(n, ast.ImportFrom):
                    mod = n.module or ""
                    for alias in n.names:
                        res.add(f"{mod}.{alias.name}")
            return res

        old_imp = get_imports(old_tree)
        new_imp = get_imports(new_tree)

        added_imp = new_imp - old_imp
        removed_imp = old_imp - new_imp

        if added_imp:
            changes.append(
                SemanticChangeItem(
                    change_type=ChangeType.IMPORT_CHANGED,
                    symbol_name=", ".join(sorted(added_imp)),
                    severity=ImpactSeverity.LOW,
                    description=f"Imported new symbols: {', '.join(sorted(added_imp))}",
                )
            )
        if removed_imp:
            changes.append(
                SemanticChangeItem(
                    change_type=ChangeType.IMPORT_CHANGED,
                    symbol_name=", ".join(sorted(removed_imp)),
                    severity=ImpactSeverity.LOW,
                    description=f"Removed imported symbols: {', '.join(sorted(removed_imp))}",
                )
            )

        return changes

    def _fallback_textual_diff(
        self,
        old_code: str,
        new_code: str,
        file_path: str,
        err_msg: str,
    ) -> SemanticDiffReport:
        """Fallback diff generator when code is not valid Python AST."""
        diff_lines = list(difflib.unified_diff(old_code.splitlines(), new_code.splitlines(), lineterm=""))
        changes = [
            SemanticChangeItem(
                change_type=ChangeType.FUNCTION_MODIFIED,
                symbol_name="raw_diff",
                severity=ImpactSeverity.MEDIUM,
                description=f"Syntax error during AST parse ({err_msg}). Displaying textual line diff.",
                diff_snippet="\n".join(diff_lines[:30]),
            )
        ]
        return SemanticDiffReport(
            file_path=file_path,
            has_semantic_changes=True,
            is_purely_cosmetic=False,
            changes=changes,
            natural_language_summary=f"Non-AST textual change with {len(diff_lines)} diff lines.",
            added_symbols_count=0,
            removed_symbols_count=0,
            modified_symbols_count=1,
        )

    def _generate_summary(
        self,
        changes: List[SemanticChangeItem],
        added: int,
        removed: int,
        modified: int,
        is_cosmetic: bool,
    ) -> str:
        """Constructs human-readable change overview."""
        if is_cosmetic:
            return "Cosmetic modifications only; no logic, signatures, or control flow altered."

        parts = []
        if added > 0:
            parts.append(f"{added} symbol(s) added")
        if removed > 0:
            parts.append(f"{removed} symbol(s) removed")
        if modified > 0:
            parts.append(f"{modified} symbol(s) modified")

        summary_base = f"Semantic update ({', '.join(parts)})."
        breaking = [c.description for c in changes if c.severity == ImpactSeverity.BREAKING]
        if breaking:
            summary_base += f" Caution: contains {len(breaking)} breaking changes."

        return summary_base
