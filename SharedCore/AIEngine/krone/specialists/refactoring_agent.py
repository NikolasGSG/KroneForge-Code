"""
KroneForge v2.0 - Autonomous Large-Scale Monorepo Refactoring Specialist
Feature Reference: Feature 89 (Autonomous Large-Scale Monorepo Refactoring Specialist)

Coordinates cross-language symbol renaming, import path modernization,
atomic multi-file syntax transformations, and transactional rollbacks.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.specialists.refactoring_agent")


class TransformType(str, Enum):
    RENAME_SYMBOL = "rename_symbol"
    REWRITE_IMPORT = "rewrite_import"
    REPLACE_REGEX = "replace_regex"
    REMOVE_UNUSED_IMPORTS = "remove_unused_imports"


@dataclass
class FileTransform:
    file_path: str
    transform_type: TransformType
    target_pattern: str
    replacement_str: str


@dataclass
class RefactorTransactionReport:
    transaction_id: str
    status: str  # "COMMITTED", "ROLLED_BACK", "DRY_RUN_SUCCESS"
    files_modified: List[str]
    errors: List[str] = field(default_factory=list)
    duration_ms: float = 0.0


class MonorepoRefactoringSpecialist:
    """
    Autonomous refactoring specialist executing atomic code transformations
    with automated AST syntax verification and rollback safeguards.
    """

    def __init__(self, workspace_root: Optional[str | Path] = None) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        self._lock = asyncio.Lock()

    async def execute_refactor_transaction(
        self,
        transforms: List[FileTransform],
        dry_run: bool = False,
    ) -> RefactorTransactionReport:
        """Executes a batch of file transformations atomically with verification."""
        tx_id = f"refactor_tx_{uuid.uuid4().hex[:8]}"
        start_time = time.time()

        def _run_transaction() -> RefactorTransactionReport:
            backups: Dict[Path, str] = {}
            modified_paths: List[str] = []
            errors: List[str] = []

            # 1. Pre-flight: Backup original file contents
            for t in transforms:
                path = Path(t.file_path).resolve()
                if not path.exists():
                    errors.append(f"Target file does not exist: {path}")
                    continue
                if path not in backups:
                    backups[path] = path.read_text(encoding="utf-8", errors="replace")

            if errors:
                return RefactorTransactionReport(
                    transaction_id=tx_id,
                    status="ROLLED_BACK",
                    files_modified=[],
                    errors=errors,
                    duration_ms=(time.time() - start_time) * 1000.0,
                )

            # 2. Apply transformations in-memory
            staged_contents: Dict[Path, str] = {p: content for p, content in backups.items()}

            for t in transforms:
                path = Path(t.file_path).resolve()
                current = staged_contents[path]

                if t.transform_type == TransformType.RENAME_SYMBOL:
                    # Match exact identifier boundaries
                    pattern = rf"\b{re.escape(t.target_pattern)}\b"
                    staged_contents[path] = re.sub(pattern, t.replacement_str, current)
                elif t.transform_type == TransformType.REWRITE_IMPORT:
                    staged_contents[path] = current.replace(t.target_pattern, t.replacement_str)
                elif t.transform_type == TransformType.REPLACE_REGEX:
                    staged_contents[path] = re.sub(t.target_pattern, t.replacement_str, current)
                elif t.transform_type == TransformType.REMOVE_UNUSED_IMPORTS:
                    staged_contents[path] = self._clean_python_imports(current)

            # 3. Post-transformation syntax validation
            for path, new_code in staged_contents.items():
                if path.suffix == ".py":
                    try:
                        ast.parse(new_code, filename=str(path))
                    except SyntaxError as e:
                        errors.append(f"Syntax error in {path.name} after transform: {e}")

            if errors:
                logger.error("Transaction %s failed verification; aborting without disk changes.", tx_id)
                return RefactorTransactionReport(
                    transaction_id=tx_id,
                    status="ROLLED_BACK",
                    files_modified=[],
                    errors=errors,
                    duration_ms=(time.time() - start_time) * 1000.0,
                )

            if dry_run:
                return RefactorTransactionReport(
                    transaction_id=tx_id,
                    status="DRY_RUN_SUCCESS",
                    files_modified=[str(p) for p in staged_contents.keys()],
                    errors=[],
                    duration_ms=(time.time() - start_time) * 1000.0,
                )

            # 4. Commit to disk
            try:
                for path, new_code in staged_contents.items():
                    path.write_text(new_code, encoding="utf-8")
                    modified_paths.append(str(path))
            except Exception as e:
                # Rollback on disk write failure
                for p, orig_code in backups.items():
                    p.write_text(orig_code, encoding="utf-8")
                return RefactorTransactionReport(
                    transaction_id=tx_id,
                    status="ROLLED_BACK",
                    files_modified=[],
                    errors=[f"Disk write error: {e}"],
                    duration_ms=(time.time() - start_time) * 1000.0,
                )

            return RefactorTransactionReport(
                transaction_id=tx_id,
                status="COMMITTED",
                files_modified=modified_paths,
                errors=[],
                duration_ms=(time.time() - start_time) * 1000.0,
            )

        async with self._lock:
            return await asyncio.to_thread(_run_transaction)

    @staticmethod
    def _clean_python_imports(source: str) -> str:
        """Removes blatantly duplicate import lines from Python file."""
        lines = source.splitlines()
        seen_imports = set()
        cleaned = []
        for line in lines:
            stripped = line.strip()
            if (stripped.startswith("import ") or stripped.startswith("from ")) and "import" in stripped:
                if stripped in seen_imports:
                    continue
                seen_imports.add(stripped)
            cleaned.append(line)
        return "\n".join(cleaned)
