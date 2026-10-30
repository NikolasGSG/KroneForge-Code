"""
Reflexion Error-Recovery Engine for KroneForge.
Forces failing coding agents to diagnose errors in reflection blocks,
logs reasoning diagnostics, and cleanly extracts executable code without syntax-breaking XML tags.
"""

import logging
import re
from typing import Tuple

logger = logging.getLogger(__name__)


class ReflexionEngine:
    """
    Implements the Reflexion Protocol.
    When code fails execution or Critic review, forces the agent to diagnose
    the failure mode in a reflection block before synthesizing corrected code.
    Strips raw XML reflection blocks and code fences from the returned code.
    """

    def __init__(self, coder_agent):
        self.coder = coder_agent

    def _extract_reflexion_and_code(self, raw_response: str) -> Tuple[str, str]:
        """
        Extracts the diagnostic reflection and cleans the remaining code block.
        Prevents raw <reflexion> XML tags from breaking Python AST parsing in the sandbox.
        """
        reflection_text = ""
        refl_match = re.search(r"<reflexion>(.*?)</reflexion>", raw_response, re.DOTALL | re.IGNORECASE)
        if refl_match:
            reflection_text = refl_match.group(1).strip()
            # Remove the reflection block completely
            cleaned = raw_response[:refl_match.start()] + raw_response[refl_match.end():]
        else:
            cleaned = raw_response

        # Extract markdown fenced code if present
        code_match = re.search(r"```(?:python|[a-zA-Z0-9_\-]+)?\n(.*?)\n```", cleaned, re.DOTALL)
        if code_match:
            final_code = code_match.group(1).strip()
        else:
            # Strip any residual XML tags
            final_code = re.sub(r"</?[a-zA-Z0-9_\-]+[^>]*>", "", cleaned).strip()

        return reflection_text, final_code

    def generate_reflexion_and_fix(self, original_plan: str, failed_code: str, critic_feedback: str) -> str:
        """
        Prompts the Coder to diagnose failure, logs reflection, and returns sanitized code.
        """
        logger.info("[Reflexion] Critic rejected implementation. Forcing Coder reflection and repair...")

        prompt = (
            "Your previous implementation for the plan has FAILED.\n\n"
            f"Original Plan:\n{original_plan}\n\n"
            f"Failed Code:\n{failed_code}\n\n"
            f"Critic / Execution Feedback:\n{critic_feedback}\n\n"
            "INSTRUCTIONS:\n"
            "1. Start your response with a <reflexion>...</reflexion> block explicitly diagnosing "
            "WHY the previous code failed and what line/logic must change.\n"
            "2. Provide the complete, corrected code wrapped in a ```python ... ``` block.\n"
        )

        try:
            raw_response = self.coder.invoke(prompt)
            reflection, clean_code = self._extract_reflexion_and_code(raw_response)

            if reflection:
                logger.info("[Reflexion Diagnosis] %s", reflection[:250])

            return clean_code if clean_code else failed_code
        except Exception as e:
            logger.error("[Reflexion] Failed during reflection generation: %s", e, exc_info=True)
            return failed_code
