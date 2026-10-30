"""
Git Orchestrator & Conflict Resolution Engine for KroneForge.
Executes non-blocking Git operations with path confinement, conflict marker detection,
and timeout-guarded asynchronous subprocess execution.
"""

import asyncio
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from config import settings

logger = logging.getLogger("GitOrchestrator")

CONFLICT_MARKER_REGEX = re.compile(r"^(<{7}|={7}|>{7})(?:\s+.*)?$", re.MULTILINE)
SUBPROCESS_TIMEOUT_SEC = 15.0


class GitOrchestrator:
    """
    Manages workspace version control operations and merge conflict staging.
    Enforces strict path confinement and argument sanitization against shell/CLI exploits.
    """

    def __init__(self, workspace_root: Optional[str] = None):
        self.workspace_root = Path(workspace_root or settings.WORKSPACE_ROOT).resolve()

    def _validate_safe_path(self, file_path: str) -> Path:
        """Ensures the target file path resides safely within the configured workspace root."""
        clean = (file_path or "").strip()
        if not clean or clean.startswith("-"):
            raise ValueError(f"Invalid git path or argument injection attempt: {file_path!r}")

        target = (self.workspace_root / clean).resolve()
        try:
            target.relative_to(self.workspace_root)
        except ValueError:
            raise PermissionError(f"Path traversal detected: {file_path} escapes workspace {self.workspace_root}")

        return target

    async def _run_git(self, args: List[str]) -> Tuple[int, str, str]:
        """Executes a git command asynchronously with timeout protection."""
        process = await asyncio.create_subprocess_exec(
            "git",
            *args,
            cwd=str(self.workspace_root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=SUBPROCESS_TIMEOUT_SEC)
            return (
                process.returncode or 0,
                stdout.decode("utf-8", errors="replace"),
                stderr.decode("utf-8", errors="replace"),
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise TimeoutError(f"Git command 'git {' '.join(args)}' timed out after {SUBPROCESS_TIMEOUT_SEC}s")

    async def stage_resolved_file(self, file_path: str) -> bool:
        """
        Validates that all Git conflict markers have been eliminated,
        then stages the resolved file using 'git add'.
        """
        try:
            full_path = self._validate_safe_path(file_path)
        except Exception as e:
            logger.error("Path validation failed for %s: %s", file_path, e)
            return False

        if not full_path.is_file():
            logger.warning("Target file does not exist for git staging: %s", full_path)
            return False

        try:
            content = await asyncio.to_thread(full_path.read_text, encoding="utf-8", errors="replace")
            if CONFLICT_MARKER_REGEX.search(content):
                logger.error("Unresolved merge conflict markers detected in %s. Aborting stage.", file_path)
                return False

            rel_path = str(full_path.relative_to(self.workspace_root)).replace("\\", "/")
            code, stdout, stderr = await self._run_git(["add", "--", rel_path])

            if code == 0:
                logger.info("Successfully staged resolved file: %s", rel_path)
                return True
            else:
                logger.error("Failed to stage %s (code %d): %s", rel_path, code, stderr)
                return False
        except Exception as e:
            logger.error("Git execution failure while staging %s: %s", file_path, e, exc_info=True)
            return False

    async def get_status(self) -> Dict[str, Any]:
        """Returns parsed porcelain status of the repository."""
        try:
            code, stdout, stderr = await self._run_git(["status", "--porcelain"])
            if code != 0:
                return {"success": False, "error": stderr, "staged": [], "modified": [], "untracked": []}

            staged, modified, untracked = [], [], []
            for line in stdout.splitlines():
                if len(line) < 3:
                    continue
                index_status = line[0]
                worktree_status = line[1]
                path = line[3:].strip()
                if index_status in ("M", "A", "D", "R"):
                    staged.append(path)
                if worktree_status in ("M", "D"):
                    modified.append(path)
                if index_status == "?" and worktree_status == "?":
                    untracked.append(path)

            return {
                "success": True,
                "staged": staged,
                "modified": modified,
                "untracked": untracked,
            }
        except Exception as e:
            logger.error("Failed to retrieve git status: %s", e)
            return {"success": False, "error": str(e), "staged": [], "modified": [], "untracked": []}

    async def get_diff(self, file_path: Optional[str] = None) -> str:
        """Retrieves unified diff for a file or the entire repository."""
        try:
            args = ["diff"]
            if file_path:
                safe_path = self._validate_safe_path(file_path)
                rel_path = str(safe_path.relative_to(self.workspace_root)).replace("\\", "/")
                args.extend(["--", rel_path])
            code, stdout, stderr = await self._run_git(args)
            return stdout if code == 0 else f"Error: {stderr}"
        except Exception as e:
            logger.error("Failed to get git diff: %s", e)
            return f"Error getting diff: {e}"

    async def commit(self, message: str) -> bool:
        """Commits currently staged changes with the provided message."""
        clean_msg = (message or "").strip()
        if not clean_msg:
            logger.warning("Attempted to commit with empty message")
            return False
        try:
            code, stdout, stderr = await self._run_git(["commit", "-m", clean_msg])
            if code == 0:
                logger.info("Git commit successful: %s", clean_msg[:60])
                return True
            logger.error("Git commit failed (code %d): %s", code, stderr)
            return False
        except Exception as e:
            logger.error("Git commit failure: %s", e)
            return False

    async def get_current_branch(self) -> str:
        """Returns the name of the current active Git branch."""
        try:
            code, stdout, stderr = await self._run_git(["rev-parse", "--abbrev-ref", "HEAD"])
            return stdout.strip() if code == 0 else "unknown"
        except Exception as e:
            logger.warning("Failed to get current branch: %s", e)
            return "unknown"


git_orchestrator = GitOrchestrator()
