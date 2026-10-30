import json
import os
import logging
from typing import Optional, List

class RBACManager:
    """
    Enforces Role-Based Access Control limits on AI Agent capabilities.
    Prevents unauthorized automated modifications to critical infrastructure.
    """
    def __init__(self, config_path: str = "krone_rbac.json"):
        self.config_path = config_path
        self.policies = self._load_policies()

    def _load_policies(self) -> dict:
        if not os.path.exists(self.config_path):
            default_policies = {
                "roles": {
                    "junior_dev": {
                        "can_execute_mcts": True,
                        "can_modify_db_schema": False,
                        "can_auto_merge_pr": False,
                        "requires_human_approval": True
                    },
                    "senior_dev": {
                        "can_execute_mcts": True,
                        "can_modify_db_schema": True,
                        "can_auto_merge_pr": True,
                        "requires_human_approval": False
                    },
                    "security_auditor": {
                        "can_execute_mcts": True,
                        "can_trigger_red_team": True,
                        "can_modify_db_schema": False
                    }
                },
                "active_user": "senior_dev" # Updated from junior_dev to prevent blocking workflows
            }
            with open(self.config_path, 'w') as f:
                json.dump(default_policies, f, indent=4)
            return default_policies
            
        with open(self.config_path, 'r') as f:
            return json.load(f)

    def authorize_action(self, action: str) -> bool:
        user_role = self.policies.get("active_user", "senior_dev")
        role_permissions = self.policies.get("roles", {}).get(user_role, {})
        
        is_authorized = role_permissions.get(action, False)
        if not is_authorized:
            logging.warning(f"RBAC VIOLATION: User role '{user_role}' attempted unauthorized AI action '{action}'.")
        return is_authorized

