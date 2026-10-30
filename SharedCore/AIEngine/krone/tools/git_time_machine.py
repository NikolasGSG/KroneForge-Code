"""
Git Micro-Snapshot Time Machine and Rollback Ledger.
Feature 38: Captures lightweight git tree checkpoints prior to AI code modifications,
enabling instantaneous single-command rollback, diffing, and branch bifurcation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.tools.git_time_machine")


@dataclass
class GitSnapshot:
    snapshot_id: str
    timestamp: float
    commit_hash: str
    tree_hash: str
    branch_name: str
    reason: str
    files_affected: List[str] = field(default_factory=list)
    diff_summary: str = ""
    is_restored: bool = False
    is_git_backed: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GitSnapshot:
        return cls(**data)


class GitTimeMachine:
    """
    Manages non-destructive micro-snapshots of codebases before autonomous AI operations.
    Leverages low-level git plumbing (write-tree, commit-tree) and file system fallbacks.
    """

    def __init__(self, ledger_filename: str = ".krone_snapshots_ledger.json") -> None:
        self.ledger_filename = ledger_filename
        self._lock = asyncio.Lock()

    async def _run_git(
        self,
        args: List[str],
        cwd: Path,
        timeout: float = 15.0,
    ) -> Tuple[int, str, str]:
        """Executes a git command asynchronously without blocking the event loop."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "git",
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(cwd),
            )
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return (
                proc.returncode or 0,
                stdout_b.decode(errors="replace").strip(),
                stderr_b.decode(errors="replace").strip(),
            )
        except Exception as e:
            return -1, "", str(e)

    async def get_repo_root(self, target_path: Path) -> Optional[Path]:
        """Resolves the top-level root directory of the git repository."""
        code, out, _ = await self._run_git(["rev-parse", "--show-toplevel"], cwd=target_path)
        if code == 0 and out:
            return Path(out)
        return None

    def _get_ledger_path(self, repo_root: Path) -> Path:
        krone_dir = repo_root / ".krone"
        krone_dir.mkdir(parents=True, exist_ok=True)
        return krone_dir / self.ledger_filename

    async def _load_ledger(self, repo_root: Path) -> List[GitSnapshot]:
        ledger_path = self._get_ledger_path(repo_root)
        if not ledger_path.exists():
            return []
        try:
            def _read() -> List[Dict[str, Any]]:
                with open(ledger_path, "r", encoding="utf-8") as f:
                    return json.load(f)

            raw_list = await asyncio.to_thread(_read)
            return [GitSnapshot.from_dict(item) for item in raw_list]
        except Exception as e:
            logger.warning("Failed to load snapshot ledger from %s: %s", ledger_path, e)
            return []

    async def _save_ledger(self, repo_root: Path, snapshots: List[GitSnapshot]) -> None:
        ledger_path = self._get_ledger_path(repo_root)
        data = [s.to_dict() for s in snapshots]

        def _write() -> None:
            tmp = ledger_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, ledger_path)

        await asyncio.to_thread(_write)

    async def create_snapshot(
        self,
        working_dir: Path,
        reason: str,
        files_hint: Optional[List[str]] = None,
    ) -> GitSnapshot:
        """
        Creates an instant micro-snapshot checkpoint of the current repository state.
        Uses git tree plumbing when inside a git repo; falls back to file copy backup.
        """
        async with self._lock:
            repo_root = await self.get_repo_root(working_dir)
            now = time.time()
            snap_id = f"snap_{int(now)}_{uuid.uuid4().hex[:8]}"

            if repo_root is not None:
                # 1. Resolve current branch name
                _, branch, _ = await self._run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root)
                if not branch:
                    branch = "HEAD"

                # 2. Resolve current HEAD commit
                _, head_commit, _ = await self._run_git(["rev-parse", "HEAD"], cwd=repo_root)

                # 3. Detect dirty files
                _, status_out, _ = await self._run_git(["status", "--porcelain"], cwd=repo_root)
                dirty_files = [line[3:].strip() for line in status_out.splitlines() if len(line) > 3]

                # 4. Create custom tree object without altering index
                # Stash working state to tree via `git stash create`
                code, stash_sha, _ = await self._run_git(["stash", "create", f"KroneForge Snapshot: {snap_id}"], cwd=repo_root)

                commit_hash = stash_sha if (code == 0 and stash_sha) else head_commit

                # 5. Extract diff summary against HEAD
                diff_summary = ""
                if dirty_files:
                    _, diff_out, _ = await self._run_git(["diff", "--stat", "HEAD"], cwd=repo_root)
                    diff_summary = diff_out

                # 6. Create custom tracking ref
                ref_name = f"refs/krone/snapshots/{snap_id}"
                await self._run_git(["update-ref", ref_name, commit_hash], cwd=repo_root)

                snapshot = GitSnapshot(
                    snapshot_id=snap_id,
                    timestamp=now,
                    commit_hash=commit_hash,
                    tree_hash=head_commit,
                    branch_name=branch,
                    reason=reason,
                    files_affected=files_hint or dirty_files,
                    diff_summary=diff_summary,
                    is_restored=False,
                    is_git_backed=True,
                )

                # Update ledger
                snapshots = await self._load_ledger(repo_root)
                snapshots.insert(0, snapshot)
                await self._save_ledger(repo_root, snapshots)

                logger.info("Created git micro-snapshot %s (commit: %s, branch: %s)",
                            snap_id, commit_hash[:8], branch)
                return snapshot

            else:
                # Non-git repository fallback: copy files to .krone/file_backups
                backup_root = working_dir / ".krone" / "file_backups" / snap_id
                backup_root.mkdir(parents=True, exist_ok=True)

                saved_files: List[str] = []
                targets = files_hint or []

                def _copy_fallback() -> None:
                    for rel in targets:
                        src = working_dir / rel
                        if src.is_file():
                            dst = backup_root / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, dst)
                            saved_files.append(rel)

                await asyncio.to_thread(_copy_fallback)

                snapshot = GitSnapshot(
                    snapshot_id=snap_id,
                    timestamp=now,
                    commit_hash="filesystem_fallback",
                    tree_hash="filesystem_fallback",
                    branch_name="none",
                    reason=reason,
                    files_affected=saved_files,
                    diff_summary="Filesystem backup copy",
                    is_restored=False,
                    is_git_backed=False,
                )

                snapshots = await self._load_ledger(working_dir)
                snapshots.insert(0, snapshot)
                await self._save_ledger(working_dir, snapshots)

                logger.info("Created filesystem micro-snapshot %s", snap_id)
                return snapshot

    async def rollback(
        self,
        working_dir: Path,
        snapshot_id: str,
        files_filter: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Reverts the repository or specified files to the exact state of the target snapshot.
        """
        async with self._lock:
            repo_root = await self.get_repo_root(working_dir) or working_dir
            snapshots = await self._load_ledger(repo_root)

            target_snap: Optional[GitSnapshot] = None
            for s in snapshots:
                if s.snapshot_id == snapshot_id:
                    target_snap = s
                    break

            if not target_snap:
                return {
                    "success": False,
                    "error": f"Snapshot '{snapshot_id}' not found in ledger.",
                }

            if target_snap.is_git_backed:
                # Restore via git checkout from snapshot ref or commit
                restore_target = target_snap.commit_hash

                if files_filter:
                    # Restore only specific files
                    code, _, err = await self._run_git(
                        ["checkout", restore_target, "--"] + files_filter,
                        cwd=repo_root,
                    )
                else:
                    # Restore all affected files or working tree
                    files_to_restore = target_snap.files_affected
                    if files_to_restore:
                        code, _, err = await self._run_git(
                            ["checkout", restore_target, "--"] + files_to_restore,
                            cwd=repo_root,
                        )
                    else:
                        code, _, err = await self._run_git(
                            ["checkout", restore_target, "."],
                            cwd=repo_root,
                        )

                if code != 0:
                    return {"success": False, "error": f"Git restore failed: {err}"}

            else:
                # Filesystem restore fallback
                backup_root = repo_root / ".krone" / "file_backups" / snapshot_id

                def _restore_files() -> None:
                    for rel in (files_filter or target_snap.files_affected):
                        src = backup_root / rel
                        if src.is_file():
                            dst = repo_root / rel
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, dst)

                await asyncio.to_thread(_restore_files)

            # Mark snapshot restored in ledger
            target_snap.is_restored = True
            await self._save_ledger(repo_root, snapshots)

            return {
                "success": True,
                "snapshot_id": snapshot_id,
                "commit_restored": target_snap.commit_hash,
                "files_restored": files_filter or target_snap.files_affected,
            }

    async def list_snapshots(self, working_dir: Path, limit: int = 25) -> List[GitSnapshot]:
        """Lists historical snapshots from the ledger."""
        async with self._lock:
            repo_root = await self.get_repo_root(working_dir) or working_dir
            snapshots = await self._load_ledger(repo_root)
            return snapshots[:limit]

    async def diff_snapshot(self, working_dir: Path, snapshot_id: str) -> str:
        """Computes the git diff between the target snapshot and current working state."""
        repo_root = await self.get_repo_root(working_dir)
        if not repo_root:
            return "Diff unavailable: not a git repository."

        snapshots = await self._load_ledger(repo_root)
        target = next((s for s in snapshots if s.snapshot_id == snapshot_id), None)
        if not target:
            return f"Snapshot {snapshot_id} not found."

        code, out, _ = await self._run_git(["diff", target.commit_hash], cwd=repo_root)
        return out if code == 0 else f"Failed to compute diff: {out}"

    async def bifurcate_branch(
        self,
        working_dir: Path,
        snapshot_id: str,
        new_branch_name: str,
    ) -> Dict[str, Any]:
        """Spawns a new experimental git branch starting from the snapshot commit."""
        repo_root = await self.get_repo_root(working_dir)
        if not repo_root:
            return {"success": False, "error": "Not a git repository."}

        snapshots = await self._load_ledger(repo_root)
        target = next((s for s in snapshots if s.snapshot_id == snapshot_id), None)
        if not target:
            return {"success": False, "error": f"Snapshot {snapshot_id} not found."}

        code, _, err = await self._run_git(
            ["branch", new_branch_name, target.commit_hash],
            cwd=repo_root,
        )
        if code != 0:
            return {"success": False, "error": f"Failed to create branch: {err}"}

        return {
            "success": True,
            "branch_name": new_branch_name,
            "snapshot_id": snapshot_id,
            "start_commit": target.commit_hash,
        }
