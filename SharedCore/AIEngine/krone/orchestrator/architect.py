import os
import re
import asyncio
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from config import settings

logger = logging.getLogger("ProjectArchitect")

class ProjectArchitect:
    """
    Autonomous Project Architect.
    Orchestrates the project lifecycle, scaffolds directory trees, initializes
    ShadowGraph roots, and synthesizes architectural blueprints off the asyncio event loop.
    """
    def __init__(self):
        self.workspace_root = Path(settings.WORKSPACE_ROOT)

    async def scaffold_project(self, project_name: str, description: str, vertical: Optional[str] = None) -> Dict[str, Any]:
        """Scaffolds workspace directories, drafts initial documentation, and runs council deliberation."""
        vertical = vertical or settings.DEFAULT_VERTICAL

        # 1. Sanitize and validate inputs
        if not project_name or not re.match(r'^[a-zA-Z0-9_\-\.]+$', project_name):
            logger.error(f"Project scaffolding rejected: invalid project name '{project_name}'")
            return {"status": "error", "message": "Invalid project name. Only alphanumeric, hyphens, and underscores allowed."}

        # Confine path within workspace
        project_path = (self.workspace_root / vertical / project_name).resolve()
        if not str(project_path).startswith(str(self.workspace_root.resolve())):
            return {"status": "error", "message": "Path traversal detected: project path escapes workspace root."}

        def _sync_scaffold_and_draft():
            # Create standard folder structure
            folders = ["src", "tests", "docs", ".shadowgraph"]
            for f in folders:
                (project_path / f).mkdir(parents=True, exist_ok=True)

            # Draft initial README
            readme_path = project_path / "README.md"
            readme_path.write_text(
                f"# {project_name}\n\nAuto-scaffolded by KroneForge Architect for the {vertical} vertical.\n\n{description}\n",
                encoding="utf-8"
            )

            # Blueprint synthesis via LLM
            from krone.models.local_llm import LocalSwarmLLM
            llm = LocalSwarmLLM.get_instance()
            prompt = (
                f"You are the KroneForge Architect. Scaffold the core logic for a {vertical} project named '{project_name}'.\n"
                f"Description: {description}\n"
                "Provide a summary of the 5 core modules you recommend implementing."
            )
            draft = llm.chat_completion([{"role": "user", "content": prompt}], temperature=0.5)

            # Save blueprint draft
            draft_path = project_path / "docs" / "architecture_draft.md"
            draft_path.write_text(draft, encoding="utf-8")

            # Execute deliberation council resolution if available
            council_result = "Council resolution bypassed in standard scaffolding."
            try:
                from krone.orchestrator.council import DeliberationCouncil
                council = DeliberationCouncil(max_rounds=2)
                execution_prompt = (
                    f"Implement the foundational entry points for the project '{project_name}'.\n"
                    f"Blueprint:\n{draft}\n"
                )
                if hasattr(council, "resolve_task"):
                    council_result = council.resolve_task(execution_prompt)
            except Exception as e:
                logger.debug(f"Council deliberation non-critical note: {e}")

            return {
                "status": "success",
                "path": str(project_path),
                "modules_drafted": 5,
                "council_execution": council_result
            }

        try:
            logger.info(f"[Architect] Scaffolding new project '{project_name}' under vertical '{vertical}'...")
            result = await asyncio.to_thread(_sync_scaffold_and_draft)
            logger.info(f"[Architect] Successfully scaffolded project '{project_name}' at {result['path']}")
            return result
        except Exception as e:
            logger.error(f"[Architect] Project scaffolding failure for '{project_name}': {e}", exc_info=True)
            return {"status": "error", "message": f"Scaffolding failed: {str(e)}"}

# Global singleton instance
architect_instance = ProjectArchitect()
