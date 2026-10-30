"""
KroneForge v2.0 - Isolated Ephemeral Git Worktree Manager for Speculative Refactoring
Feature Reference: Feature 94 (Isolated Ephemeral Git Worktree Manager for Speculative Refactoring)

Spawns isolated Git worktree workspaces for multi-agent speculative code changes,
automated test builds, and safe rollbacks without disturbing the user's main branch.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("krone.tools.git_worktree")


class GitWorktreeError(Exception):
    """Raised when git worktree operations fail."""
    pass


@dataclass
class WorktreeSession:
    worktree_id: str
    worktree_path: Path
    branch_name: str
    base_commit: str
    created_at: float = field(default_factory=time.time)


class GitWorktreeManager:
    """
    Manages disposable, isolated Git worktrees for safe speculative editing,
    branch debate sandboxes, and dry-run compilation.
    """

    def __init__(
        self,
        repo_root: Optional[str | Path] = None,
        worktree_base_dir: Optional[str | Path] = None,
    ) -> None:
        self.repo_root = Path(repo_root or Path.cwd()).resolve()
        self.worktree_base_dir = Path(
            worktree_base_dir or self.repo_root / ".kroneforge" / "worktrees"
        ).resolve()
        self._active_sessions: Dict[str, WorktreeSession] = {}
        self._lock = asyncio.Lock()

    def _run_git_cmd(self, args: List[str], cwd: Optional[Path] = None) -> str:
        target_cwd = cwd or self.repo_root
        res = subprocess.run(
            ["git", *args],
            cwd=str(target_cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0:
            raise GitWorktreeError(f"Git command failed: {' '.join(args)}\nError: {res.stderr.strip()}")
        return res.stdout.strip()

    async def create_worktree(
        self,
        branch_name: Optional[str] = None,
    ) -> WorktreeSession:
        """Creates an isolated git worktree in a dedicated temporary directory."""
        async with self._lock:
            await asyncio.to_thread(self.worktree_base_dir.mkdir, parents=True, exist_ok=True)

            wt_id = f"wt_{uuid.uuid4().hex[:8]}"
            wt_path = self.worktree_base_dir / wt_id
            b_name = branch_name or f"speculative-{wt_id}"

            def _create() -> WorktreeSession:
                current_head = self._run_git_cmd(["rev-parse", "HEAD"])
                # git worktree add -b <branch> <path> HEAD
                self._run_git_cmd(["worktree", "add", "-b", b_name, str(wt_path), "HEAD"])
                return WorktreeSession(
                    worktree_id=wt_id,
                    worktree_path=wt_path,
                    branch_name=b_name,
                    base_commit=current_head,
                )

            session = await asyncio.to_thread(_create)
            self._active_sessions[wt_id] = session
            logger.info("Created isolated worktree '%s' at %s (branch: %s)", wt_id, wt_path, b_name)
            return session

    async def get_worktree_diff(self, worktree_id: str) -> str:
        """Returns unified diff of all uncommitted and committed changes in the worktree."""
        async with self._lock:
            session = self._active_sessions.get(worktree_id)
            if not session:
                raise GitWorktreeError(f"Worktree session '{worktree_id}' not found.")

        def _diff() -> str:
            # Diff against base commit
            return self._run_git_cmd(["diff", session.base_commit], cwd=session.worktree_path)

        return await asyncio.to_thread(_diff)

    async def commit_changes(self, worktree_id: str, message: str) -> str:
        """Stages and commits changes within the worktree."""
        async with self._lock:
            session = self._active_sessions.get(worktree_id)
            if not session:
                raise GitWorktreeError(f"Worktree session '{worktree_id}' not found.")

        def _commit() -> str:
            self._run_git_cmd(["add", "-A"], cwd=session.worktree_path)
            self._run_git_cmd(["commit", "-m", message], cwd=session.worktree_path)
            return self._run_git_cmd(["rev-parse", "HEAD"], cwd=session.worktree_path)

        commit_hash = await asyncio.to_thread(_commit)
        logger.info("Committed changes in worktree '%s': %s", worktree_id, commit_hash[:8])
        return commit_hash

    async def prune_worktree(self, worktree_id: str, delete_branch: bool = True) -> None:
        """Removes the worktree directory, prunes git references, and optionally deletes branch."""
        async with self._lock:
            session = self._active_sessions.pop(worktree_id, None)
            if not session:
                return

        def _prune() -> None:
            try:
                self._run_git_cmd(["worktree", "remove", "--force", str(session.worktree_path)])
            except Exception as e:
                logger.warning("Worktree remove returned error: %s; forcing directory deletion", e)
                if session.worktree_path.exists():
                    shutil.rmtree(session.worktree_path, ignore_errors=True)
                self._run_git_cmd(["worktree", "prune"])

            if delete_branch:
                try:
                    self._run_git_cmd(["branch", "-D", session.branch_name])
                except Exception:
                    pass

        await asyncio.to_thread(_prune)
        logger.info("Pruned worktree '%s'", worktree_id)

    async def prune_all(self) -> None:
        """Cleans up all active worktrees managed by this instance."""
        ids = list(self._active_sessions.keys())
        for wid in ids:
            await self.prune_worktree(wid)
