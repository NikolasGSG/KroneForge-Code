import logging
import asyncio
import difflib
import sys
import os
from typing import Dict, Any

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from config import settings

logger = logging.getLogger(__name__)

class InlineEditEngine:
    """
    Handles the 'Cmd+K' diff-generation view.
    Takes a code block and a natural language instruction, and returns a diff.
    """
    def __init__(self):
        from krone.models.local_llm import LocalSwarmLLM
        self.llm = LocalSwarmLLM.get_instance()
        
    async def generate_diff(self, original_code: str, instruction: str) -> Dict[str, Any]:
        """
        Uses LocalSwarmLLM to rewrite the block and diff it against the original.
        """
        logger.info(f"Generating inline edit diff for instruction: {instruction}")
        
        prompt = (
            f"You are an expert coder. Modify the following code based exactly on this instruction: '{instruction}'.\n"
            f"Output ONLY the raw modified code without markdown formatting or explanation.\n\n"
            f"Original Code:\n{original_code}"
        )
        messages = [{"role": "user", "content": prompt}]
        modified_code = self.llm.chat_completion(messages, temperature=0.1).strip()
        
        if modified_code.startswith("```python"):
            modified_code = modified_code.replace("```python\n", "").replace("\n```", "")
        elif modified_code.startswith("```"):
            modified_code = modified_code.replace("```\n", "").replace("\n```", "")
        
        original_lines = original_code.splitlines(keepends=True)
        modified_lines = modified_code.splitlines(keepends=True)
        
        diff = list(difflib.ndiff(original_lines, modified_lines))
        unified_diff_gen = difflib.unified_diff(
            original_lines, modified_lines, 
            fromfile='original', tofile='modified', 
            n=3
        )
        unified_diff_str = "".join(unified_diff_gen)
        
        additions = sum(1 for line in diff if line.startswith('+ '))
        deletions = sum(1 for line in diff if line.startswith('- '))
        
        diff_payload = {
            "original_code": original_code,
            "modified_code": modified_code,
            "additions": additions,
            "deletions": deletions,
            "unified_diff": unified_diff_str
        }
        
        return diff_payload

inline_edit_instance = InlineEditEngine()
