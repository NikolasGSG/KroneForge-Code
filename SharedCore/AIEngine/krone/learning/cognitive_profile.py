import os
import json
import asyncio
import logging
from typing import Optional, Literal
from pydantic import BaseModel, Field
from krone.models.local_llm import LocalSwarmLLM

logger = logging.getLogger("CognitiveProfile")

class FrictionEvaluation(BaseModel):
    detected_friction: bool
    concept: Optional[str] = None
    severity: float = Field(ge=0.0, le=1.0)
    action: Literal["add", "reinforce", "resolve", "ignore"]

class CognitiveProfileManager:
    """
    Automates the KroneForge learning loop by persisting struggling concepts.
    Architectural Note: Employs asyncio.Lock() to prevent file corruption 
    on high-concurrency event loops (common during simultaneous stream handling).
    """
    def __init__(self, profile_path: str = "cognitive_profile.json"):
        self.profile_path = profile_path
        self._async_lock = asyncio.Lock()
        
    async def _read_profile(self) -> dict:
        if not os.path.exists(self.profile_path):
            return {"struggles_with": []}
        try:
            # Using asyncio.to_thread for cross-platform non-blocking I/O 
            # since aiofiles is an external dependency
            with open(self.profile_path, 'r', encoding='utf-8') as f:
                content = await asyncio.to_thread(f.read)
                return json.loads(content) if content else {"struggles_with": []}
        except Exception as e:
            logger.error(f"Failed to read profile: {e}")
            return {"struggles_with": []}

    async def _write_profile(self, data: dict):
        try:
            temp_path = f"{self.profile_path}.tmp"
            with open(temp_path, 'w', encoding='utf-8') as f:
                await asyncio.to_thread(f.write, json.dumps(data, indent=2))
            os.replace(temp_path, self.profile_path) # Atomic POSIX/Windows write
        except Exception as e:
            logger.error(f"Failed to write profile: {e}")

    async def analyze_interaction_and_update(self, user_prompt: str, assistant_response: str, user_feedback_delta: Optional[str] = None):
        prompt = f"Analyze interaction for technical friction:\nUser: {user_prompt}\nAssistant: {assistant_response}\nFeedback: {user_feedback_delta}"
        llm = LocalSwarmLLM.get_instance()
        
        try:
            # Evaluated securely in a thread pool to avoid blocking ASGI workers
            eval_data = await asyncio.to_thread(
                llm.structured_completion, 
                [{"role": "user", "content": prompt}], 
                FrictionEvaluation
            )
            
            if eval_data.detected_friction and eval_data.concept:
                async with self._async_lock:
                    profile = await self._read_profile()
                    struggles = profile.get("struggles_with", [])
                    
                    if eval_data.action in ["add", "reinforce"] and eval_data.concept not in struggles:
                        struggles.append(eval_data.concept)
                    elif eval_data.action == "resolve" and eval_data.concept in struggles:
                        struggles.remove(eval_data.concept)
                        
                    profile["struggles_with"] = struggles
                    await self._write_profile(profile)
        except Exception as e:
            # Silently fail cognitive updates to prevent blocking core UX execution path
            logger.debug(f"Cognitive update ignored: {e}")
