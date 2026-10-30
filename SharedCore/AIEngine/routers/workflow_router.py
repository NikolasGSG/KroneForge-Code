"""
FastAPI Router for Workflow Modes, Swarm Dispatcher, and Session RL.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from krone.memory.session_rl import FeedbackEventType, SessionRLTracker
from krone.orchestrator.modes import CustomModeConfig, ModeManager, WorkflowModeType
from krone.orchestrator.swarm_dispatcher import SwarmDispatcher

logger = logging.getLogger("krone.routers.workflow_router")

router = APIRouter(tags=["Workflow & Swarm"])

_mode_manager: Optional[ModeManager] = None
_swarm_dispatcher: Optional[SwarmDispatcher] = None
_session_rl_tracker: Optional[SessionRLTracker] = None


def get_mode_manager() -> ModeManager:
    global _mode_manager
    if _mode_manager is None:
        _mode_manager = ModeManager()
    return _mode_manager


def get_swarm_dispatcher() -> SwarmDispatcher:
    global _swarm_dispatcher
    if _swarm_dispatcher is None:
        _swarm_dispatcher = SwarmDispatcher()
    return _swarm_dispatcher


def get_session_rl() -> SessionRLTracker:
    global _session_rl_tracker
    if _session_rl_tracker is None:
        _session_rl_tracker = SessionRLTracker()
    return _session_rl_tracker


# --- Pydantic Models ---


class SwitchModeRequest(BaseModel):
    mode: str = "agent"  # ask, manual, agent, custom
    custom_id: Optional[str] = None


class RegisterCustomModeRequest(BaseModel):
    mode_id: str
    name: str
    description: str
    system_prompt: str
    model_slot: str = "slot2_driver"
    allowed_tools: List[str] = Field(default_factory=list)
    requires_approval_tools: List[str] = Field(default_factory=list)


class DecomposeTaskRequest(BaseModel):
    task_description: str
    symbols: List[Dict[str, Any]]


class RecordFeedbackRequest(BaseModel):
    event_type: str = "SUGGESTION_ACCEPTED"
    kept_rate: float = 1.0
    file_path: str = ""
    model_used: str = ""
    latency_ms: float = 0.0


# --- Endpoints ---


@router.get("/api/modes/current")
def get_current_mode():
    mgr = get_mode_manager()
    return {
        "state": mgr.get_state().to_dict(),
        "system_prompt": mgr.get_system_prompt(),
    }


@router.post("/api/modes/switch")
def switch_mode(req: SwitchModeRequest):
    mgr = get_mode_manager()
    try:
        mode_enum = WorkflowModeType(req.mode.lower())
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid mode '{req.mode}'. Valid: {[m.value for m in WorkflowModeType]}",
        )

    try:
        new_state = mgr.switch_mode(mode_enum, custom_id=req.custom_id)
        return {
            "status": "success",
            "state": new_state.to_dict(),
            "system_prompt": mgr.get_system_prompt(),
        }
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.get("/api/modes/list")
def list_modes():
    mgr = get_mode_manager()
    return {"modes": mgr.list_available_modes()}


@router.post("/api/modes/custom")
def register_custom_mode(req: RegisterCustomModeRequest):
    mgr = get_mode_manager()
    cfg = CustomModeConfig(
        mode_id=req.mode_id,
        name=req.name,
        description=req.description,
        system_prompt=req.system_prompt,
        model_slot=req.model_slot,
        allowed_tools=req.allowed_tools,
        requires_approval_tools=req.requires_approval_tools,
    )
    mgr.register_custom_mode(cfg)
    return {"status": "registered", "mode": cfg.to_dict()}


@router.post("/api/swarm/decompose")
def decompose_swarm_task(req: DecomposeTaskRequest):
    dag = SwarmDispatcher.decompose_from_lsp_graph(
        task_description=req.task_description,
        symbol_dependencies=req.symbols,
    )
    return dag.to_dict()


@router.post("/api/session_rl/feedback")
def record_session_feedback(req: RecordFeedbackRequest):
    tracker = get_session_rl()
    try:
        ev_type = FeedbackEventType(req.event_type)
    except ValueError:
        ev_type = FeedbackEventType.SUGGESTION_ACCEPTED

    params = tracker.record_feedback(
        event_type=ev_type,
        kept_rate=req.kept_rate,
        file_path=req.file_path,
        model_used=req.model_used,
        latency_ms=req.latency_ms,
    )
    return params.to_dict()


@router.get("/api/session_rl/parameters")
def get_session_rl_parameters():
    tracker = get_session_rl()
    return tracker.get_adapted_parameters().to_dict()
