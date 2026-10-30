"""
Shadow AST Project Indexer and Incremental Change Watcher.
Feature 49: Real-time background indexing engine maintaining an in-memory shadow AST
mirror of active project symbols, imports, and cross-file relationships.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.shadow_graph.indexer")


@dataclass
class IndexedSymbol:
    name: str
    kind: str  # function, class, struct, trait, interface, enum, method
    file_path: str
    line_start: int
    line_end: int
    signature: str = ""
    docstring: str = ""
    content_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PythonSymbolExtractor(ast.NodeVisitor):
    """AST visitor extracting symbols and line coordinates from Python source."""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.symbols: List[IndexedSymbol] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record(node, kind="function")
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record(node, kind="async_function")
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record(node, kind="class")
        self.generic_visit(node)

    def _record(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, kind: str) -> None:
        doc = ast.get_docstring(node) or ""
        sig = ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_names = [a.arg for a in node.args.args if a.arg not in ("self", "cls")]
            sig = f"{node.name}({', '.join(arg_names)})"
        else:
            sig = f"class {node.name}"

        line_end = getattr(node, "end_lineno", node.lineno)
        h = hashlib.sha256(f"{node.name}:{node.lineno}:{line_end}".encode()).hexdigest()[:12]

        self.symbols.append(
            IndexedSymbol(
                name=node.name,
                kind=kind,
                file_path=self.file_path,
                line_start=node.lineno,
                line_end=line_end,
                signature=sig,
                docstring=doc,
                content_hash=h,
            )
        )


class ShadowProjectIndexer:
    """
    Maintains an in-memory shadow AST representation of the entire workspace,
    updating incrementally as files are created, modified, or deleted.
    """

    SUPPORTED_EXTENSIONS = {".py", ".rs", ".ts", ".js", ".svelte", ".toml"}

    def __init__(self, workspace_root: Optional[Path] = None) -> None:
        self.workspace_root = workspace_root
        self._file_hashes: Dict[str, str] = {}
        self._file_symbols: Dict[str, List[IndexedSymbol]] = {}
        self._symbol_index: Dict[str, List[IndexedSymbol]] = {}  # name -> symbols
        self._lock = asyncio.Lock()

    @staticmethod
    def _compute_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()

    def _extract_symbols(self, file_path: str, content: str) -> List[IndexedSymbol]:
        """Extracts symbols from source content based on language type."""
        ext = Path(file_path).suffix.lower()

        if ext == ".py":
            try:
                tree = ast.parse(content)
                extractor = PythonSymbolExtractor(file_path)
                extractor.visit(tree)
                return extractor.symbols
            except SyntaxError:
                return []

        # Lightweight regex/line parser for Rust, TypeScript, Svelte
        symbols: List[IndexedSymbol] = []
        for idx, line in enumerate(content.splitlines()):
            line_no = idx + 1
            trimmed = line.strip()

            if trimmed.startswith("//") or trimmed.startswith("/*") or not trimmed:
                continue

            if ext == ".rs":
                if trimmed.starts_with("fn ") or trimmed.starts_with("pub fn ") or trimmed.starts_with("pub async fn "):
                    parts = trimmed.split()
                    fn_name = "unknown"
                    for i, p in enumerate(parts):
                        if p == "fn" and i + 1 < len(parts):
                            fn_name = parts[i + 1].split('(')[0]
                            break
                    symbols.append(
                        IndexedSymbol(
                            name=fn_name,
                            kind="function",
                            file_path=file_path,
                            line_start=line_no,
                            line_end=line_no,
                            signature=trimmed[:80],
                        )
                    )
                elif trimmed.starts_with("struct ") or trimmed.starts_with("pub struct "):
                    name = trimmed.split()[1].replace('{', '').replace(';', '').strip()
                    symbols.append(
                        IndexedSymbol(
                            name=name,
                            kind="struct",
                            file_path=file_path,
                            line_start=line_no,
                            line_end=line_no,
                        )
                    )
            elif ext in (".ts", ".js"):
                if "function " in trimmed or "export function " in trimmed:
                    parts = trimmed.split("function ")
                    if len(parts) > 1:
                        fn_name = parts[1].split('(')[0].strip()
                        symbols.append(
                            IndexedSymbol(
                                name=fn_name,
                                kind="function",
                                file_path=file_path,
                                line_start=line_no,
                                line_end=line_no,
                                signature=trimmed[:80],
                            )
                        )

        return symbols

    async def process_file_change(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Incrementally re-indexes a single file if its hash has changed."""
        if not file_path.is_file() or file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            return None

        rel_path = str(file_path)

        def _read() -> Tuple[str, str]:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                c = f.read()
            return c, self._compute_hash(c)

        content, current_hash = await asyncio.to_thread(_read)

        async with self._lock:
            old_hash = self._file_hashes.get(rel_path)
            if old_hash == current_hash:
                return None  # Unchanged

            # Remove old symbols from global symbol index
            if rel_path in self._file_symbols:
                for sym in self._file_symbols[rel_path]:
                    if sym.name in self._symbol_index:
                        self._symbol_index[sym.name] = [
                            s for s in self._symbol_index[sym.name] if s.file_path != rel_path
                        ]

            # Parse and index new symbols
            new_symbols = await asyncio.to_thread(self._extract_symbols, rel_path, content)
            self._file_hashes[rel_path] = current_hash
            self._file_symbols[rel_path] = new_symbols

            for sym in new_symbols:
                if sym.name not in self._symbol_index:
                    self._symbol_index[sym.name] = []
                self._symbol_index[sym.name].append(sym)

            logger.debug("Shadow index updated: %s (%d symbols)", rel_path, len(new_symbols))

            return {
                "file_path": rel_path,
                "symbols_count": len(new_symbols),
                "content_hash": current_hash,
            }

    async def remove_file(self, file_path: Path) -> None:
        """Removes a deleted file from the shadow index."""
        rel_path = str(file_path)
        async with self._lock:
            self._file_hashes.pop(rel_path, None)
            old_symbols = self._file_symbols.pop(rel_path, [])
            for sym in old_symbols:
                if sym.name in self._symbol_index:
                    self._symbol_index[sym.name] = [
                        s for s in self._symbol_index[sym.name] if s.file_path != rel_path
                    ]

    async def index_project(
        self,
        root_path: Optional[Path] = None,
        max_files: int = 1500,
    ) -> Dict[str, Any]:
        """Performs a full workspace traversal indexing all valid code files."""
        root = root_path or self.workspace_root
        if not root or not root.exists():
            return {"error": "Invalid workspace root"}

        start_time = time.perf_counter()
        scanned_count = 0
        total_symbols = 0

        # Discover files
        discovered_files: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune vendor, venv, and cache directories
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in (
                "target", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"
            )]
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext in self.SUPPORTED_EXTENSIONS:
                    discovered_files.append(Path(dirpath) / fname)
                    if len(discovered_files) >= max_files:
                        break
            if len(discovered_files) >= max_files:
                break

        for fpath in discovered_files:
            res = await self.process_file_change(fpath)
            if res:
                scanned_count += 1
                total_symbols += res["symbols_count"]

        duration_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "root_path": str(root),
            "files_indexed": scanned_count,
            "total_symbols_indexed": total_symbols,
            "duration_ms": round(duration_ms, 2),
        }

    async def find_symbol(self, name: str) -> List[IndexedSymbol]:
        """Finds all occurrences of a symbol across the project shadow tree."""
        async with self._lock:
            return list(self._symbol_index.get(name, []))

    async def get_file_symbols(self, file_path: str) -> List[IndexedSymbol]:
        """Returns all symbols located within a target file."""
        async with self._lock:
            return list(self._file_symbols.get(file_path, []))
