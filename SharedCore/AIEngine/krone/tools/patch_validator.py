"""
KroneForge v2.0 - Unified Diff Syntax Patch Validator & Dry-Run Verifier
Feature Reference: Feature 124 (Unified Diff Syntax Patch Validator & Dry-Run Verifier)

Parses unified diff hunks, validates context line integrity, applies patches
in virtual memory buffers, and tests AST parseability before touching disk files.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("krone.tools.patch_validator")


@dataclass
class DiffHunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: List[str]


@dataclass
class FilePatch:
    source_file: str
    target_file: str
    hunks: List[DiffHunk] = field(default_factory=list)


@dataclass
class PatchValidationResult:
    is_valid: bool
    target_file: str
    errors: List[str] = field(default_factory=list)
    patched_content: Optional[str] = None


class PatchValidator:
    """
    Validates agent-synthesized unified diffs and dry-runs patch applications
    in memory with AST syntax verification.
    """

    def __init__(self) -> None:
        pass

    def parse_unified_diff(self, diff_text: str) -> List[FilePatch]:
        """Parses unified diff text into structured FilePatch and DiffHunk instances."""
        patches: List[FilePatch] = []
        current_patch: Optional[FilePatch] = None
        current_hunk: Optional[DiffHunk] = None

        hunk_header_re = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")

        for line in diff_text.splitlines():
            if line.startswith("--- "):
                src_path = line[4:].strip().lstrip("a/").lstrip("b/")
                current_patch = FilePatch(source_file=src_path, target_file=src_path)
                patches.append(current_patch)
                current_hunk = None
                continue

            if line.startswith("+++ ") and current_patch:
                target_path = line[4:].strip().lstrip("a/").lstrip("b/")
                current_patch.target_file = target_path
                continue

            hunk_match = hunk_header_re.match(line)
            if hunk_match and current_patch:
                old_start = int(hunk_match.group(1))
                old_len = int(hunk_match.group(2)) if hunk_match.group(2) else 1
                new_start = int(hunk_match.group(3))
                new_len = int(hunk_match.group(4)) if hunk_match.group(4) else 1

                current_hunk = DiffHunk(
                    old_start=old_start,
                    old_len=old_len,
                    new_start=new_start,
                    new_len=new_len,
                    lines=[],
                )
                current_patch.hunks.append(current_hunk)
                continue

            if current_hunk:
                if line.startswith(("+", "-", " ", "\\")):
                    current_hunk.lines.append(line)

        return patches

    async def validate_and_apply_in_memory(
        self,
        patch: FilePatch,
        original_content: str,
    ) -> PatchValidationResult:
        """Applies diff hunks in memory and verifies the resulting AST."""
        def _apply_sync() -> PatchValidationResult:
            errors: List[str] = []
            orig_lines = original_content.splitlines()
            result_lines: List[str] = []
            orig_cursor = 0

            for h_idx, hunk in enumerate(patch.hunks, start=1):
                # Target start line 1-indexed -> 0-indexed
                target_idx = hunk.old_start - 1

                # Copy untouched lines before this hunk
                while orig_cursor < target_idx and orig_cursor < len(orig_lines):
                    result_lines.append(orig_lines[orig_cursor])
                    orig_cursor += 1

                # Process hunk lines
                for l in hunk.lines:
                    prefix = l[0] if l else " "
                    content = l[1:] if len(l) > 1 else ""

                    if prefix == " ":
                        # Context line must match
                        if orig_cursor < len(orig_lines) and orig_lines[orig_cursor] != content:
                            errors.append(
                                f"Hunk {h_idx}: Context mismatch at line {orig_cursor + 1}. "
                                f"Expected '{content}', got '{orig_lines[orig_cursor]}'"
                            )
                        result_lines.append(content)
                        orig_cursor += 1
                    elif prefix == "-":
                        # Deleted line must match original
                        if orig_cursor < len(orig_lines) and orig_lines[orig_cursor] != content:
                            errors.append(
                                f"Hunk {h_idx}: Delete mismatch at line {orig_cursor + 1}. "
                                f"Expected '{content}', got '{orig_lines[orig_cursor]}'"
                            )
                        orig_cursor += 1
                    elif prefix == "+":
                        # Added line
                        result_lines.append(content)

            # Copy remaining trailing lines
            while orig_cursor < len(orig_lines):
                result_lines.append(orig_lines[orig_cursor])
                orig_cursor += 1

            if errors:
                return PatchValidationResult(
                    is_valid=False,
                    target_file=patch.target_file,
                    errors=errors,
                    patched_content=None,
                )

            patched_text = "\n".join(result_lines)
            if original_content.endswith("\n") and not patched_text.endswith("\n"):
                patched_text += "\n"

            # Post-patch AST validation for Python files
            if patch.target_file.endswith(".py"):
                try:
                    ast.parse(patched_text, filename=patch.target_file)
                except SyntaxError as e:
                    errors.append(f"Patched Python code contains syntax error at line {e.lineno}: {e.msg}")
                    return PatchValidationResult(
                        is_valid=False,
                        target_file=patch.target_file,
                        errors=errors,
                        patched_content=None,
                    )

            return PatchValidationResult(
                is_valid=True,
                target_file=patch.target_file,
                errors=[],
                patched_content=patched_text,
            )

        return await asyncio.to_thread(_apply_sync)
