"""
Voice Intent Translation Engine for KroneForge IDE.
Translates spoken developer requests into structured code editing actions
with unified diff generation, action schemas, and thread-offloaded inference.
"""

import asyncio
import difflib
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MAX_TRANSCRIPT_CHARS = 4096
MAX_CONTEXT_CODE_CHARS = 32768


class VoiceIntentTranslator:
    """
    Bridges voice and natural language commands to IDE diff-engine logic.
    Turns spoken requests into targeted code actions (modify_block, create_file, delete_function).
    """

    def _compute_diff(self, original: str, modified: str, file_name: str = "snippet.py") -> str:
        """Computes a standard unified diff string between original and modified code."""
        orig_lines = original.splitlines(keepends=True)
        mod_lines = modified.splitlines(keepends=True)
        diff = difflib.unified_diff(
            orig_lines,
            mod_lines,
            fromfile=f"a/{file_name}",
            tofile=f"b/{file_name}",
            lineterm="",
        )
        return "".join(diff)

    async def translate_intent(
        self,
        transcribed_text: str,
        context_code: str,
        file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Interprets spoken developer intent and maps it to specific code manipulations.
        """
        clean_text = (transcribed_text or "").strip()[:MAX_TRANSCRIPT_CHARS]
        clean_code = (context_code or "")[:MAX_CONTEXT_CODE_CHARS]
        target_file = file_path or "active_file"

        logger.info("Translating Voice Intent: '%s' (target: %s)", clean_text[:60], target_file)

        if not clean_text:
            return {
                "intent_summary": "Empty spoken input",
                "action": "noop",
                "target_path": None,
                "target_symbol": None,
                "diff_payload": {
                    "original_code": clean_code,
                    "modified_code": clean_code,
                    "unified_diff": "",
                    "confidence": 0.0,
                },
            }

        from krone.models.local_llm import LocalSwarmLLM
        llm = LocalSwarmLLM.get_instance()

        prompt = (
            "You are an AI assistant bridging voice input to code modifications. "
            "Analyze the following transcribed text and context code. Provide an intent summary, "
            "the action type, any target file path or function symbol name, and the modified code.\n\n"
            f"Voice Input: {clean_text}\n\n"
            f"File Context ({target_file}):\n{clean_code}"
        )

        schema = {
            "type": "object",
            "properties": {
                "intent_summary": {"type": "string"},
                "action": {
                    "type": "string",
                    "enum": ["modify_block", "create_file", "delete_function", "explain_code"],
                },
                "target_path": {"type": "string"},
                "target_symbol": {"type": "string"},
                "modified_code": {"type": "string"},
            },
            "required": ["intent_summary", "action", "modified_code"],
        }

        try:
            # Offload LLM completion to worker thread
            data = await asyncio.to_thread(
                llm.structured_completion,
                [{"role": "user", "content": prompt}],
                schema,
            )
        except Exception as e:
            logger.error("Structured completion failed for voice intent: %s", e, exc_info=True)
            data = {
                "intent_summary": "Voice Intent Inference Fallback",
                "action": "modify_block",
                "target_path": target_file,
                "target_symbol": None,
                "modified_code": clean_code,
            }

        modified_code = data.get("modified_code", clean_code)
        unified_diff_str = self._compute_diff(clean_code, modified_code, target_file)
        confidence = 0.90 if data.get("intent_summary") != "Voice Intent Inference Fallback" else 0.25

        return {
            "intent_summary": data.get("intent_summary", "General Modification"),
            "action": data.get("action", "modify_block"),
            "target_path": data.get("target_path"),
            "target_symbol": data.get("target_symbol"),
            "diff_payload": {
                "original_code": clean_code,
                "modified_code": modified_code,
                "unified_diff": unified_diff_str,
                "confidence": confidence,
            },
        }


voice_intent_instance = VoiceIntentTranslator()
