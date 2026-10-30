import os
import time
import logging
import asyncio
import subprocess
from pathlib import Path
from typing import Dict, Any

from config import settings

logger = logging.getLogger("CICDPipelineHealer")

class CICDPipelineHealer:
    """
    Background worker that intercepts failing CI pipelines and generates
    autonomous unified diff patches, storing them in neutral workspace storage
    and applying them safely with Git subprocess isolation.
    """
    
    async def intercept_and_heal(self, pipeline_run_id: str, error_log: str) -> Dict[str, Any]:
        """
        Analyzes CI error logs, generates a unified diff patch off the main event loop,
        and saves it in the neutral .krone/patches directory.
        """
        logger.info(f"Intercepting failed pipeline run '{pipeline_run_id}'. Initiating Self-Heal protocol.")

        def _synthesize_patch() -> str:
            from krone.models.local_llm import LocalSwarmLLM
            llm = LocalSwarmLLM.get_instance()
            prompt = (
                "You are the KroneForge CI Self-Healing Engine. Analyze this pipeline error log and provide a unified diff (.patch) "
                "that fixes the underlying compiler error or test failure.\n"
                "Output ONLY the raw patch content without markdown formatting.\n\n"
                f"Error Log:\n{error_log[:16000]}"
            )
            raw = llm.chat_completion([{"role": "user", "content": prompt}], temperature=0.1)
            
            # Clean markdown codeblocks
            if raw.startswith("```diff"):
                raw = raw[7:-3]
            elif raw.startswith("```"):
                raw = raw[3:-3]
            return raw.strip()

        try:
            patch_content = await asyncio.to_thread(_synthesize_patch)
            
            # Decoupled neutral patch directory
            patch_dir = Path(settings.WORKSPACE_ROOT) / ".krone" / "patches"
            patch_dir.mkdir(parents=True, exist_ok=True)
            
            patch_file = patch_dir / f"heal_{pipeline_run_id}_{int(time.time())}.patch"
            patch_file.write_text(patch_content, encoding="utf-8")
            
            logger.info(f"Self-heal patch generated and saved at: {patch_file}")
            return {
                "pipeline_id": pipeline_run_id,
                "status": "patch_generated",
                "patch_file": str(patch_file),
                "summary": "Generated and staged unified diff patch based on error log analysis."
            }
        except Exception as e:
            logger.error(f"Failed to generate self-healing patch for pipeline '{pipeline_run_id}': {e}", exc_info=True)
            return {
                "pipeline_id": pipeline_run_id,
                "status": "error",
                "message": f"Self-healing analysis failed: {str(e)}"
            }

    async def apply_patch(self, patch_file_path: str) -> Dict[str, Any]:
        """
        Applies the generated patch using git apply with path confinement checks
        and correct subprocess module resolution.
        """
        logger.info(f"Applying patch from {patch_file_path}...")
        
        try:
            target_patch = Path(patch_file_path).resolve()
            workspace = Path(settings.WORKSPACE_ROOT).resolve()

            # Path confinement check to prevent arbitrary file patching
            if not target_patch.is_file():
                return {"status": "error", "message": f"Patch file '{patch_file_path}' does not exist."}

            if not str(target_patch).startswith(str(workspace)):
                return {"status": "error", "message": "Security error: Patch file escapes workspace boundary."}

            # Subprocess execution with explicit asyncio.subprocess
            process = await asyncio.create_subprocess_exec(
                "git", "apply", str(target_patch),
                cwd=str(workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            
            if process.returncode == 0:
                logger.info(f"Patch '{target_patch.name}' applied successfully.")
                return {"status": "success", "message": "Patch applied cleanly to repository."}
            else:
                err_msg = stderr.decode('utf-8', errors='replace')
                logger.warning(f"Git apply reported errors: {err_msg}")
                return {"status": "error", "message": f"Git apply failed: {err_msg}"}
                
        except Exception as e:
            logger.error(f"Failed to apply patch '{patch_file_path}': {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

# Global singleton instance
ci_cd_instance = CICDPipelineHealer()
