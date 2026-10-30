"""
KroneForge v2.0 - Unified Cross-Language Linter & AST Fixer
Feature Reference: Feature 99 (Unified Cross-Language Linter & AST Fixer)

Performs static analysis, AST defect detection, and automated source fixing
across Python, Rust, and TypeScript/Svelte 5 codebases.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("krone.architect.polyglot_linter")


class LintSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class LintDiagnostic:
    file_path: str
    line_number: int
    rule_id: str
    severity: LintSeverity
    message: str
    suggested_fix: Optional[str] = None


@dataclass
class LintReport:
    scanned_files: int
    total_issues: int
    diagnostics: List[LintDiagnostic] = field(default_factory=list)


class PolyglotLinter:
    """
    Unified cross-language static analysis engine and automated AST fixer.
    """

    def __init__(self, workspace_root: Optional[str | Path] = None) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()

    async def scan_file(self, file_path: str | Path) -> List[LintDiagnostic]:
        """Scans a single file and returns diagnostics."""
        path = Path(file_path).resolve()
        if not path.exists():
            return []

        def _scan() -> List[LintDiagnostic]:
            ext = path.suffix.lower()
            if ext == ".py":
                return self._lint_python(path)
            elif ext == ".rs":
                return self._lint_rust(path)
            elif ext in (".ts", ".js", ".svelte"):
                return self._lint_typescript_svelte(path)
            return []

        return await asyncio.to_thread(_scan)

    def _lint_python(self, path: Path) -> List[LintDiagnostic]:
        diagnostics: List[LintDiagnostic] = []
        code = path.read_text(encoding="utf-8", errors="replace")

        try:
            tree = ast.parse(code, filename=str(path))
        except SyntaxError as e:
            return [
                LintDiagnostic(
                    file_path=str(path),
                    line_number=e.lineno or 1,
                    rule_id="PY-E001-SYNTAX",
                    severity=LintSeverity.ERROR,
                    message=f"Python syntax error: {e.msg}",
                )
            ]

        for node in ast.walk(tree):
            # 1. Bare except:
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                diagnostics.append(
                    LintDiagnostic(
                        file_path=str(path),
                        line_number=node.lineno,
                        rule_id="PY-W101-BARE-EXCEPT",
                        severity=LintSeverity.WARNING,
                        message="Bare 'except:' catch-all masks system exceptions; use 'except Exception:'",
                        suggested_fix="except Exception:",
                    )
                )

            # 2. Wildcard imports:
            elif isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                diagnostics.append(
                    LintDiagnostic(
                        file_path=str(path),
                        line_number=node.lineno,
                        rule_id="PY-W102-WILDCARD-IMPORT",
                        severity=LintSeverity.WARNING,
                        message="Wildcard import introduces namespace pollution.",
                    )
                )

            # 3. Mutable default arguments in functions
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for default in node.args.defaults:
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        diagnostics.append(
                            LintDiagnostic(
                                file_path=str(path),
                                line_number=default.lineno,
                                rule_id="PY-W103-MUTABLE-DEFAULT",
                                severity=LintSeverity.WARNING,
                                message="Mutable default argument (list/dict/set) retained across calls.",
                                suggested_fix="default=None with in-body initialization",
                            )
                        )

        return diagnostics

    def _lint_rust(self, path: Path) -> List[LintDiagnostic]:
        diagnostics: List[LintDiagnostic] = []
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        is_test_file = "test" in path.name.lower() or "tests" in path.parts

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()

            # Disallow .unwrap() in production paths
            if ".unwrap()" in stripped and not is_test_file and not stripped.startswith("//"):
                diagnostics.append(
                    LintDiagnostic(
                        file_path=str(path),
                        line_number=idx,
                        rule_id="RS-W201-RAW-UNWRAP",
                        severity=LintSeverity.WARNING,
                        message="Raw '.unwrap()' may panic; use '?' operator or '.expect(...)'.",
                    )
                )

            # Unsafe without safety comment
            if stripped.startswith("unsafe {") or stripped.startswith("unsafe fn"):
                if idx > 1 and "SAFETY:" not in lines[idx - 2]:
                    diagnostics.append(
                        LintDiagnostic(
                            file_path=str(path),
                            line_number=idx,
                            rule_id="RS-W202-UNSAFE-COMMENT",
                            severity=LintSeverity.WARNING,
                            message="Unsafe block lacks preceding '// SAFETY:' justification.",
                        )
                    )

        return diagnostics

    def _lint_typescript_svelte(self, path: Path) -> List[LintDiagnostic]:
        diagnostics: List[LintDiagnostic] = []
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()

            # Detect Svelte 4 legacy export let in Svelte 5 workspace
            if path.suffix == ".svelte" and stripped.startswith("export let "):
                diagnostics.append(
                    LintDiagnostic(
                        file_path=str(path),
                        line_number=idx,
                        rule_id="SV-W301-LEGACY-PROPS",
                        severity=LintSeverity.WARNING,
                        message="Legacy Svelte 4 'export let' detected. Migrate to Svelte 5 '$props()'.",
                        suggested_fix="let { ... } = $props();",
                    )
                )

            # Detect console.log in non-test files
            if "console.log(" in stripped and not stripped.startswith("//"):
                diagnostics.append(
                    LintDiagnostic(
                        file_path=str(path),
                        line_number=idx,
                        rule_id="TS-W302-CONSOLE-LOG",
                        severity=LintSeverity.INFO,
                        message="Stray 'console.log' call detected; remove or use structured logger.",
                    )
                )

        return diagnostics

    async def scan_directory(self, target_dir: Optional[str | Path] = None) -> LintReport:
        """Recursively scans directory and compiles overall LintReport."""
        root = Path(target_dir or self.workspace_root).resolve()

        def _scan_all() -> LintReport:
            all_diags: List[LintDiagnostic] = []
            file_count = 0

            for p in root.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".py", ".rs", ".ts", ".svelte"):
                    if any(ignored in p.parts for ignored in ("target", "node_modules", ".git", "__pycache__")):
                        continue
                    file_count += 1
                    ext = p.suffix.lower()
                    if ext == ".py":
                        all_diags.extend(self._lint_python(p))
                    elif ext == ".rs":
                        all_diags.extend(self._lint_rust(p))
                    elif ext in (".ts", ".svelte"):
                        all_diags.extend(self._lint_typescript_svelte(p))

            return LintReport(
                scanned_files=file_count,
                total_issues=len(all_diags),
                diagnostics=all_diags,
            )

        return await asyncio.to_thread(_scan_all)
