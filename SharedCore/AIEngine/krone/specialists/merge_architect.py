import os
import logging
from krone.ide.git_orchestrator import GitOrchestrator

logger = logging.getLogger("MergeArchitect")

class MergeArchitect:
    def __init__(self, git_orchestrator: GitOrchestrator):
        self.git = git_orchestrator

    async def resolve_conflicts(self, file_path: str, resolution_content: str) -> bool:
        try:
            full_path = os.path.join(self.git.workspace_root, file_path)
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(resolution_content)
                
            staged = await self.git.stage_resolved_file(file_path)
            if staged:
                logger.info(f"Merge Architect successfully reconciled and staged {file_path}")
            return staged
        except Exception as e:
            logger.error(f"Merge architecture failure: {e}")
            return False
