import logging
import asyncio
import sys
import os
from typing import Dict, Any

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from config import settings

logger = logging.getLogger(__name__)

class AutocompleteEngine:
    """
    Handles low-latency predictive 'Ghost Text' autocomplete.
    Designed to query smaller, faster local models.
    """
    def __init__(self):
        from krone.models.local_llm import LocalSwarmLLM
        self.llm = LocalSwarmLLM.get_instance()

    async def predict_next(self, document_content: str, cursor_position: int, context_files: list) -> Dict[str, Any]:
        """
        Takes the current text and cursor position and returns a suggested completion block.
        """
        logger.info("Generating predictive ghost text...")
        
        prefix = document_content[:cursor_position]
        suffix = document_content[cursor_position:]
        
        prompt = f"<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>"
        
        raw_llm = self.llm.llm
        if not raw_llm:
            raise RuntimeError("LLM is not loaded. Cannot execute autocomplete.")
            
        response = await asyncio.to_thread(
            raw_llm.create_completion,
            prompt=prompt,
            max_tokens=128,
            temperature=0.0,
            stop=["<|file_separator|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]
        )
        
        prediction = response["choices"][0]["text"].strip()
        
        return {
            "prediction": prediction,
            "confidence": settings.AUTOCOMPLETE_CONFIDENCE,
            "tokens_generated": len(prediction.split())
        }

autocomplete_instance = AutocompleteEngine()
