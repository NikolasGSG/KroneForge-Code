import json
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

@dataclass
class PersonaProfile:
    name: str
    temperature: float
    top_p: float
    system_prompt_override: str
    logic_mode: str # 'rigorous', 'creative', 'balanced'

class SohAegisPersonaManager:
    """
    Manages AI 'Twinning' and Persona synchronization across the suite.
    Allows the user to toggle between different cognitive profiles.
    """
    def __init__(self, config_path: str = "core/ai-engine/persona_configs.json"):
        self.logger = logging.getLogger("PersonaManager")
        self.config_path = config_path
        self.active_persona = "balanced"
        self.profiles: Dict[str, PersonaProfile] = self._load_profiles()

    def _load_profiles(self) -> Dict[str, PersonaProfile]:
        default_profiles = {
            "balanced": PersonaProfile("Soh-Aegis Balanced", 0.7, 0.9, "You are a balanced AI assistant.", "balanced"),
            "architect": PersonaProfile("Soh-Aegis Architect", 0.2, 0.8, "You are a rigorous software architect. Focus on scalability, patterns, and structural integrity. Be critical and precise.", "rigorous"),
            "creative": PersonaProfile("Soh-Aegis Creative", 0.9, 0.95, "You are a creative visionary. Explore non-obvious solutions and propose innovative patterns.", "creative"),
            "auditor": PersonaProfile("Soh-Aegis Auditor", 0.1, 0.7, "You are a ruthless security and compliance auditor. Find every flaw. Do not be lenient.", "rigorous")
        }

        try:
            with open(self.config_path, 'r') as f:
                data = json.load(f)
                # Convert dicts back to PersonaProfile objects
                return {k: PersonaProfile(**v) for k, v in data.items()}
        except (FileNotFoundError, json.JSONDecodeError):
            # Save defaults if file doesn't exist
            self._save_profiles(default_profiles)
            return default_profiles

    def _save_profiles(self, profiles: Dict[str, PersonaProfile]):
        with open(self.config_path, 'w') as f:
            json.dump({k: asdict(v) for k, v in profiles.items()}, f, indent=4)

    def set_persona(self, persona_id: str):
        if persona_id in self.profiles:
            self.active_persona = persona_id
            self.logger.info(f"Persona switched to: {persona_id}")
        else:
            self.logger.error(f"Persona {persona_id} not found.")

    def get_active_config(self) -> PersonaProfile:
        return self.profiles[self.active_persona]

    def sync_preference(self, persona_id: str, params: Dict[str, Any]):
        """
        Updates the parameters for a specific persona.
        """
        if persona_id in self.profiles:
            profile = self.profiles[persona_id]
            if "temperature" in params: profile.temperature = params["temperature"]
            if "top_p" in params: profile.top_p = params["top_p"]
            if "system_prompt" in params: profile.system_prompt_override = params["system_prompt"]
            self._save_profiles(self.profiles)
            self.logger.info(f"Synced preferences for {persona_id}")
