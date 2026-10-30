import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class SynergyEngine:
    """
    Cross-Vertical Reasoning (The Synergy Engine).
    Allows the AI to reason across different vertical silos by fetching context 
    from multiple domains simultaneously before synthesizing a response.
    """
    def __init__(self):
        # We could inject dependencies here if needed
        pass

    async def synthesize(self, query: str, context_sources: Dict[str, str]) -> str:
        """
        Takes a query and a dictionary of context from different verticals
        (e.g., {"Legal": "Tax laws...", "Code": "tax_module.py contents"}).
        Synthesizes a cross-domain reasoning output.
        """
        if not query or not context_sources:
            logger.warning("Synergy Engine called with empty query or context.")
            return "Error: Missing query or context sources."

        try:
            from krone.models.local_llm import LocalSwarmLLM
            llm = LocalSwarmLLM.get_instance()
            
            prompt = "System: You are the Synergy Engine. Analyze the following cross-domain context and answer the user's query.\n\nContext:\n"
            for domain, content in context_sources.items():
                prompt += f"--- {domain} ---\n{content}\n\n"
                
            prompt += f"User Query: {query}\nAI Synergy Output:"
            
            logger.info(f"Synthesizing cross-vertical reasoning across {len(context_sources)} domains.")
            
            messages = [{"role": "user", "content": prompt}]
            response = llm.chat_completion(messages, temperature=0.3)
            return response
            
        except Exception as e:
            logger.error(f"Error during synergy synthesis: {e}")
            return f"Error occurred during cross-vertical reasoning: {str(e)}"

synergy_instance = SynergyEngine()
