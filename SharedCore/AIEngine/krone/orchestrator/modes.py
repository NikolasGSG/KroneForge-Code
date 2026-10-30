"""
Utility 3: Four-Mode Workflow System (Ask, Manual, Agent, Custom Mode Studio).
Provides strict isolation of tool capabilities, permission boundaries,
and model behavior across developer workflows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import logging
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("krone.orchestrator.modes")


class WorkflowModeType(str, Enum):
    ASK = "ask"
    MANUAL = "manual"
    AGENT = "agent"
    CUSTOM = "custom"


class ToolPermission(str, Enum):
    ALLOWED = "allowed"
    REQUIRES_APPROVAL = "requires_approval"
    BLOCKED = "blocked"


@dataclass
class CustomModeConfig:
    mode_id: str
    name: str
    description: str
    system_prompt: str
    model_slot: str = "slot2_driver"
    allowed_tools: List[str] = field(default_factory=list)
    requires_approval_tools: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModeState:
    current_mode: WorkflowModeType
    is_read_only: bool
    requires_approval_for_writes: bool
    autonomous_tool_execution: bool
    active_slot: str
    custom_mode_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "current_mode": self.current_mode.value,
            "is_read_only": self.is_read_only,
            "requires_approval_for_writes": self.requires_approval_for_writes,
            "autonomous_tool_execution": self.autonomous_tool_execution,
            "active_slot": self.active_slot,
            "custom_mode_id": self.custom_mode_id,
        }


class ModeManager:
    """
    Manages active workflow mode, tool whitelist/blacklist permissions,
    and prompt specialization across the workspace.
    """

    READ_ONLY_TOOLS = {
        "read_file", "list_dir", "search_files", "grep_search",
        "ast_chunk_file", "call_graph_query", "merkle_get_diff",
        "fetch_marketplace", "scan_hardware", "git_status", "git_diff"
    }

    MUTATING_TOOLS = {
        "write_file", "edit_file", "delete_file", "run_terminal_command",
        "virtual_apply_to_disk", "virtual_stage_file_edit", "git_commit",
        "rollback_file"
    }

    DEFAULT_PROMPTS = {
        WorkflowModeType.ASK: (
            "You are in ASK MODE. You are a senior technical advisor and code analyst. "
            "Your workspace is STRICTLY READ-ONLY. You may inspect the codebase, answer architecture "
            "questions, and explain concepts. You MUST NOT propose direct file modifications or write operations."
        ),
        WorkflowModeType.MANUAL: (
            "You are in MANUAL MODE. You act as an interactive developer co-pilot. "
            "When proposing edits, provide surgical diff hunks. Every modification must be "
            "explicitly reviewed and confirmed by the developer before being applied."
        ),
        WorkflowModeType.AGENT: (
            "You are in AGENT MODE. You are an autonomous software engineering agent. "
            "You are authorized to execute tools, run sandboxed compilers (cargo check, tsc, pyright), "
            "stage edits in the Virtual Staging Branch, run self-healing loops on compiler failures, "
            "and present verified solutions to the developer."
        ),
    }

    def __init__(self, initial_mode: WorkflowModeType = WorkflowModeType.AGENT) -> None:
        self.current_mode = initial_mode
        self.custom_modes: Dict[str, CustomModeConfig] = {}
        self.active_custom_id: Optional[str] = None

    def get_state(self) -> ModeState:
        if self.current_mode == WorkflowModeType.ASK:
            return ModeState(
                current_mode=WorkflowModeType.ASK,
                is_read_only=True,
                requires_approval_for_writes=True,
                autonomous_tool_execution=False,
                active_slot="slot2_driver",
            )
        elif self.current_mode == WorkflowModeType.MANUAL:
            return ModeState(
                current_mode=WorkflowModeType.MANUAL,
                is_read_only=False,
                requires_approval_for_writes=True,
                autonomous_tool_execution=False,
                active_slot="slot1_edge",
            )
        elif self.current_mode == WorkflowModeType.AGENT:
            return ModeState(
                current_mode=WorkflowModeType.AGENT,
                is_read_only=False,
                requires_approval_for_writes=False,
                autonomous_tool_execution=True,
                active_slot="slot3_heavy",
            )
        else:
            # CUSTOM
            cfg = self.custom_modes.get(self.active_custom_id or "")
            slot = cfg.model_slot if cfg else "slot2_driver"
            return ModeState(
                current_mode=WorkflowModeType.CUSTOM,
                is_read_only=False,
                requires_approval_for_writes=bool(cfg and cfg.requires_approval_tools),
                autonomous_tool_execution=True,
                active_slot=slot,
                custom_mode_id=self.active_custom_id,
            )

    def switch_mode(
        self,
        mode: WorkflowModeType,
        custom_id: Optional[str] = None,
    ) -> ModeState:
        if mode == WorkflowModeType.CUSTOM:
            if not custom_id or custom_id not in self.custom_modes:
                raise ValueError(f"Custom mode '{custom_id}' not found in registry.")
            self.active_custom_id = custom_id

        self.current_mode = mode
        logger.info(f"Switched workflow mode to: {mode.value} (custom_id={custom_id})")
        return self.get_state()

    def register_custom_mode(self, config: CustomModeConfig) -> None:
        self.custom_modes[config.mode_id] = config
        logger.info(f"Registered custom mode: {config.mode_id} ({config.name})")

    def check_tool_permission(self, tool_name: str) -> ToolPermission:
        """
        Determines whether a tool is allowed, requires approval, or blocked
        based on active workflow constraints.
        """
        if self.current_mode == WorkflowModeType.ASK:
            # All mutating tools are strictly blocked in ASK mode
            if tool_name in self.MUTATING_TOOLS:
                return ToolPermission.BLOCKED
            return ToolPermission.ALLOWED

        elif self.current_mode == WorkflowModeType.MANUAL:
            # Mutating tools require explicit approval in MANUAL mode
            if tool_name in self.MUTATING_TOOLS:
                return ToolPermission.REQUIRES_APPROVAL
            return ToolPermission.ALLOWED

        elif self.current_mode == WorkflowModeType.AGENT:
            # Autonomous execution
            return ToolPermission.ALLOWED

        elif self.current_mode == WorkflowModeType.CUSTOM:
            cfg = self.custom_modes.get(self.active_custom_id or "")
            if not cfg:
                return ToolPermission.ALLOWED

            if tool_name in cfg.requires_approval_tools:
                return ToolPermission.REQUIRES_APPROVAL
            if cfg.allowed_tools and tool_name not in cfg.allowed_tools:
                return ToolPermission.BLOCKED
            return ToolPermission.ALLOWED

        return ToolPermission.ALLOWED

    def get_system_prompt(self) -> str:
        """Returns the specialized system prompt for the active mode."""
        if self.current_mode == WorkflowModeType.CUSTOM and self.active_custom_id:
            cfg = self.custom_modes.get(self.active_custom_id)
            if cfg:
                return cfg.system_prompt
        return self.DEFAULT_PROMPTS.get(self.current_mode, self.DEFAULT_PROMPTS[WorkflowModeType.AGENT])

    def list_available_modes(self) -> List[Dict[str, Any]]:
        base_modes = [
            {
                "id": m.value,
                "name": m.value.capitalize(),
                "description": self.DEFAULT_PROMPTS[m][:100] + "...",
                "is_custom": False,
            }
            for m in [WorkflowModeType.ASK, WorkflowModeType.MANUAL, WorkflowModeType.AGENT]
        ]
        for cfg in self.custom_modes.values():
            base_modes.append({
                "id": cfg.mode_id,
                "name": cfg.name,
                "description": cfg.description,
                "is_custom": True,
                "model_slot": cfg.model_slot,
            })
        return base_modes
