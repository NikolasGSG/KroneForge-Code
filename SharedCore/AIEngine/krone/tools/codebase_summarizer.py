"""
Hierarchical AST Monorepo Architecture & Codebase Summarizer.

Generates multi-tier architectural summaries of monorepo packages, modules, and symbols.
Traverses directory structures, parses AST definitions across Python, Rust, and TypeScript,
extracts exported symbols and API contracts, and produces structured architectural digests
for agentic planning and context ingestion.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.tools.codebase_summarizer")


class CodeComponentType(str, Enum):
    """Categorization of codebase modules."""
    CORE_ENGINE = "core_engine"
    NATIVE_COMPUTE = "native_compute"
    STORAGE_IPC = "storage_ipc"
    SECURITY = "security"
    REASONING_COUNCIL = "reasoning_council"
    RAG_RETRIEVAL = "rag_retrieval"
    TELEMETRY = "telemetry"
    FRONTEND_UI = "frontend_ui"
    UTILITY_TOOL = "utility_tool"


@dataclass(frozen=True)
class SymbolDigest:
    """Compact summary of a major class, struct, trait, or function."""
    name: str
    symbol_type: str  # "class", "function", "struct", "trait"
    docstring: Optional[str]
    line_number: int
    parameter_names: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModuleSummary:
    """Summary of a single source code file."""
    file_path: str
    component_type: CodeComponentType
    line_count: int
    symbols: List[SymbolDigest]
    imports: List[str]
    overview_description: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "component_type": self.component_type.value,
            "line_count": self.line_count,
            "symbols_count": len(self.symbols),
            "symbols": [
                {
                    "name": s.name,
                    "type": s.symbol_type,
                    "doc": s.docstring,
                    "params": s.parameter_names,
                }
                for s in self.symbols[:15]
            ],
            "imports": self.imports[:10],
            "overview": self.overview_description,
        }


@dataclass(frozen=True)
class MonorepoArchitectureDigest:
    """Hierarchical architecture map of the codebase."""
    root_directory: str
    total_files: int
    total_lines: int
    modules_by_component: Dict[str, List[ModuleSummary]]
    generation_timestamp: float

    def to_markdown(self) -> str:
        """Renders executive architectural overview in markdown."""
        md = [
            f"# Monorepo Architecture Digest",
            f"- **Root**: `{self.root_directory}`",
            f"- **Total Scanned Files**: {self.total_files}",
            f"- **Total Lines of Code**: {self.total_lines:,}",
            "",
            "## Subsystem Breakdown",
        ]

        for comp_name, modules in sorted(self.modules_by_component.items()):
            comp_lines = sum(m.line_count for m in modules)
            md.append(f"### {comp_name.upper()} ({len(modules)} files, {comp_lines:,} LOC)")
            for m in modules[:10]:
                symbols_str = ", ".join(s.name for s in m.symbols[:4])
                md.append(f"- **`{os.path.basename(m.file_path)}`** ({m.line_count} lines): {m.overview_description or symbols_str or 'No description'}")
            if len(modules) > 10:
                md.append(f"- *... and {len(modules) - 10} more modules.*")
            md.append("")

        return "\n".join(md)


class CodebaseSummarizer:
    """
    Automated monorepo architectural mapper.
    """

    def __init__(self, monorepo_root: Path) -> None:
        self.monorepo_root = monorepo_root

    def summarize_directory(
        self,
        target_dir: Optional[Path] = None,
        max_files: int = 500,
    ) -> MonorepoArchitectureDigest:
        """
        Walks directory tree, parses files, and partitions into architectural components.
        """
        scan_root = target_dir or self.monorepo_root
        summaries: List[ModuleSummary] = []
        total_lines = 0

        # Scan Python and Rust files
        for ext in ("*.py", "*.rs"):
            for p in scan_root.rglob(ext):
                # Ignore test caches and build artifacts
                rel_str = str(p.relative_to(scan_root)).replace("\\", "/")
                if any(x in rel_str for x in ("target/", "__pycache__", ".git", "node_modules", ".venv")):
                    continue

                if len(summaries) >= max_files:
                    break

                try:
                    summary = self._summarize_file(p)
                    if summary:
                        summaries.append(summary)
                        total_lines += summary.line_count
                except Exception as ex:
                    logger.debug(f"Failed to summarize {p}: {ex}")

        # Group by component type
        by_component: Dict[str, List[ModuleSummary]] = {}
        for s in summaries:
            c_name = s.component_type.value
            by_component.setdefault(c_name, []).append(s)

        import time
        return MonorepoArchitectureDigest(
            root_directory=str(scan_root),
            total_files=len(summaries),
            total_lines=total_lines,
            modules_by_component=by_component,
            generation_timestamp=time.time(),
        )

    def _summarize_file(self, path: Path) -> Optional[ModuleSummary]:
        """Inspects an individual source file."""
        content = path.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines()
        comp_type = self._classify_path(str(path))

        symbols: List[SymbolDigest] = []
        imports: List[str] = []
        overview_desc = None

        if path.suffix == ".py":
            try:
                tree = ast.parse(content, filename=str(path))
                overview_desc = ast.get_docstring(tree)
                if overview_desc:
                    overview_desc = overview_desc.strip().split("\n")[0]

                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        params = [a.arg for a in node.args.args]
                        doc = ast.get_docstring(node)
                        symbols.append(
                            SymbolDigest(
                                name=node.name,
                                symbol_type="function",
                                docstring=doc.split("\n")[0] if doc else None,
                                line_number=node.lineno,
                                parameter_names=params,
                            )
                        )
                    elif isinstance(node, ast.ClassDef):
                        doc = ast.get_docstring(node)
                        symbols.append(
                            SymbolDigest(
                                name=node.name,
                                symbol_type="class",
                                docstring=doc.split("\n")[0] if doc else None,
                                line_number=node.lineno,
                                parameter_names=[],
                            )
                        )
                    elif isinstance(node, (ast.Import, ast.ImportFrom)):
                        for alias in getattr(node, "names", []):
                            imports.append(alias.name)
            except SyntaxError:
                pass

        elif path.suffix == ".rs":
            # Heuristic regex parsing for Rust
            for line_no, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("pub struct ") or stripped.startswith("pub enum "):
                    name = stripped.split()[2].split("<")[0].split("{")[0]
                    symbols.append(SymbolDigest(name=name, symbol_type="struct/enum", docstring=None, line_number=line_no))
                elif stripped.startswith("pub fn "):
                    name = stripped.split()[2].split("(")[0]
                    symbols.append(SymbolDigest(name=name, symbol_type="function", docstring=None, line_number=line_no))
                elif stripped.startswith("use "):
                    imports.append(stripped.replace("use ", "").replace(";", ""))

        return ModuleSummary(
            file_path=str(path),
            component_type=comp_type,
            line_count=len(lines),
            symbols=symbols,
            imports=imports[:20],
            overview_description=overview_desc,
        )

    def _classify_path(self, path_str: str) -> CodeComponentType:
        """Infers high-level component category from directory path."""
        p = path_str.replace("\\", "/").lower()
        if "compute" in p or "rocm" in p or "apple_mps" in p:
            return CodeComponentType.NATIVE_COMPUTE
        if "storage" in p or "ipc" in p or "ring_buffer" in p:
            return CodeComponentType.STORAGE_IPC
        if "security" in p or "sandbox" in p or "rbac" in p:
            return CodeComponentType.SECURITY
        if "council" in p or "voting" in p or "consensus" in p or "reasoning" in p:
            return CodeComponentType.REASONING_COUNCIL
        if "rag" in p or "vector" in p or "rerank" in p:
            return CodeComponentType.RAG_RETRIEVAL
        if "telemetry" in p or "jaeger" in p or "prometheus" in p:
            return CodeComponentType.TELEMETRY
        if "tools" in p or "architect" in p:
            return CodeComponentType.UTILITY_TOOL
        return CodeComponentType.CORE_ENGINE
