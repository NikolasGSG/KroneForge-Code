import os
import subprocess
import logging
from datetime import datetime

class WorkspaceSnapshot:
    def __init__(self, workspace_path: str):
        self.workspace_path = workspace_path
        self.repo_initialized = os.path.exists(os.path.join(workspace_path, ".git"))
        
    def _run_git(self, *args):
        try:
            return subprocess.run(["git"] + list(args), cwd=self.workspace_path, capture_output=True, text=True, timeout=10)
        except Exception:
            return None

    def create_snapshot(self) -> str:
        if not self.repo_initialized:
            self._run_git("init")
            self.repo_initialized = True
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        branch_name = f"krone_snapshot_{timestamp}"
        
        self._run_git("add", ".")
        self._run_git("commit", "-m", f"Auto-snapshot before AI execution: {timestamp}")
        self._run_git("branch", branch_name)
        
        logging.info(f"Workspace state preserved. Time-travel snapshot created: {branch_name}")
        return branch_name

    def rollback_to(self, branch_name: str):
        logging.warning(f"Reverting workspace to snapshot: {branch_name}")
        self._run_git("reset", "--hard")
        self._run_git("checkout", branch_name)
