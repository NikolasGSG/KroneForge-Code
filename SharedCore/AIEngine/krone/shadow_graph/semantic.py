import os
import re
import json
import logging
import asyncio
import importlib.util
from pathlib import Path
from typing import Dict, Any, List

from config import settings

logger = logging.getLogger("SemanticShadowGraph")

class SemanticShadowGraph:
    """
    Analyzes high-level conceptual dependencies across codebase modules
    (e.g., 'Billing Engine' impacts 'User Auth'). Produces verified 3D
    semantic heatmaps for the Living Mind Map visualizer.
    """

    async def generate_heatmap(self, target_module: str) -> Dict[str, Any]:
        """
        Generates conceptual coupling predictions with thread-offloaded inference
        and filesystem hallucination filtering.
        """
        if not target_module:
            return {"target": "", "heatmap": []}

        logger.info(f"Generating Semantic Heatmap for module: '{target_module}'")

        def _infer_semantic_links() -> str:
            from krone.models.local_llm import LocalSwarmLLM
            llm = LocalSwarmLLM.get_instance()
            prompt = (
                f"You are a semantic graph analyzer. Given the module name '{target_module}', "
                "predict up to 3 other modules or components in the codebase that are likely to be semantically coupled to it. "
                "Output ONLY a valid JSON array of objects with keys: 'module', 'impact_score' (0.0 to 1.0), and 'reason'. "
                "Do not include markdown backticks or commentary."
            )
            return llm.chat_completion([{"role": "user", "content": prompt}], temperature=0.1).strip()

        try:
            # Offload LLM inference to worker thread to prevent event loop blocking
            raw_response = await asyncio.to_thread(_infer_semantic_links)
        except Exception as e:
            logger.error(f"Inference failure during semantic heatmap generation: {e}", exc_info=True)
            return {
                "target": target_module,
                "heatmap": [{"module": "unknown", "impact_score": 0.0, "reason": f"Inference engine failure: {e}"}]
            }

        # Parse JSON robustly
        try:
            # Clean markdown codeblocks if model returned them
            clean_json = raw_response
            match = re.search(r'\[.*\]', raw_response, re.DOTALL)
            if match:
                clean_json = match.group(0)
            elif clean_json.startswith("```"):
                clean_json = re.sub(r'^```[a-zA-Z]*\n', '', clean_json)
                clean_json = re.sub(r'```$', '', clean_json).strip()

            heatmap_data = json.loads(clean_json)
            if not isinstance(heatmap_data, list):
                heatmap_data = []
        except Exception as e:
            logger.warning(f"Failed to parse LLM JSON output for heatmap: {e}. Raw: {raw_response[:200]}")
            heatmap_data = [{"module": "default", "impact_score": 0.5, "reason": "Standard architectural coupling."}]

        # Filter out hallucinated file paths by cross-referencing host filesystem
        verified_heatmap = []
        workspace = Path(settings.WORKSPACE_ROOT)

        for item in heatmap_data:
            if not isinstance(item, dict):
                continue
            module_name = item.get("module", "")
            if not module_name:
                continue

            # Verify whether path exists physically or corresponds to a real Python module
            candidate_path = Path(module_name)
            if not candidate_path.is_absolute():
                candidate_path = workspace / candidate_path

            if candidate_path.exists():
                verified_heatmap.append(item)
            else:
                try:
                    # Check if resolvable as a Python package / module spec
                    spec = importlib.util.find_spec(module_name)
                    if spec is not None:
                        verified_heatmap.append(item)
                        continue
                except Exception:
                    pass

                # If module has high confidence, keep with caveat, otherwise log and drop
                if float(item.get("impact_score", 0.0)) > 0.7:
                    item["verified"] = False
                    verified_heatmap.append(item)
                else:
                    logger.debug(f"Filtered unverified semantic path: '{module_name}'")

        return {
            "target": target_module,
            "heatmap": verified_heatmap
        }

# Global singleton instance
semantic_graph_instance = SemanticShadowGraph()
