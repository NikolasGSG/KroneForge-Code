"""
FastAPI Router for Tri-Model Routing, Hardware Profiling, License Guard, and Off-Peak Arbitrage.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from llm.tri_model_router import GenerationRequest, ModelSlot, TriModelRouter
from llm.license_guard import MODEL_LICENSE_CATALOG, LicenseComplianceGuard
from krone.orchestrator.offpeak_scheduler import OffPeakScheduler

logger = logging.getLogger("krone.routers.llm_router")

router = APIRouter(prefix="/api/llm", tags=["LLM & Tri-Model Slots"])

# Global singleton router and scheduler
_tri_router: Optional[TriModelRouter] = None
_offpeak_scheduler: Optional[OffPeakScheduler] = None


def get_router() -> TriModelRouter:
    global _tri_router
    if _tri_router is None:
        _tri_router = TriModelRouter()
    return _tri_router


def get_scheduler() -> OffPeakScheduler:
    global _offpeak_scheduler
    if _offpeak_scheduler is None:
        _offpeak_scheduler = OffPeakScheduler()
    return _offpeak_scheduler


class GenerateApiRequest(BaseModel):
    prompt: str
    slot: str = "slot_2_driver"
    model_override: Optional[str] = None
    max_tokens: int = 1024
    temperature: float = 0.2
    stop_sequences: List[str] = Field(default_factory=list)
    json_schema: Optional[Dict[str, Any]] = None
    workspace_profile: str = "commercial"


class GenerateApiResponse(BaseModel):
    text: str
    slot_used: str
    model_id: str
    runtime_type: str
    tokens_generated: int
    loop_detected: bool
    fallback_triggered: bool
    json_payload: Optional[Dict[str, Any]] = None


class ScheduleOffPeakRequest(BaseModel):
    task_type: str
    payload: Dict[str, Any]
    priority: int = 5
    estimated_tokens: int = 10000


@router.get("/hardware")
async def get_hardware_status():
    r = get_router()
    return r.get_slot_status()


@router.post("/generate", response_model=GenerateApiResponse)
async def generate(req: GenerateApiRequest):
    try:
        r = get_router()
        slot_enum = ModelSlot(req.slot)
        gen_req = GenerationRequest(
            prompt=req.prompt,
            slot=slot_enum,
            model_override=req.model_override,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            stop_sequences=req.stop_sequences,
            json_schema=req.json_schema,
            workspace_profile=req.workspace_profile,
        )
        resp = await r.generate(gen_req)
        return GenerateApiResponse(
            text=resp.text,
            slot_used=resp.slot_used,
            model_id=resp.model_id,
            runtime_type=resp.runtime_type,
            tokens_generated=resp.tokens_generated,
            loop_detected=resp.loop_detected,
            fallback_triggered=resp.fallback_triggered,
            json_payload=resp.json_payload,
        )
    except PermissionError as pe:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(pe),
        )
    except Exception as e:
        logger.error(f"Generation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference generation error: {str(e)}",
        )


@router.get("/licenses")
async def get_model_licenses(workspace_profile: str = "commercial"):
    catalog = []
    for model_id, info in MODEL_LICENSE_CATALOG.items():
        comp = LicenseComplianceGuard.evaluate(model_id, workspace_profile)
        catalog.append({
            "model_id": model_id,
            "license": info.license_type.value,
            "commercial_allowed": info.commercial_use_allowed,
            "status": comp.status,
            "compliance_message": comp.message,
            "description": info.description,
        })
    return {"workspace_profile": workspace_profile, "models": catalog}


@router.post("/offpeak/schedule")
async def schedule_offpeak_task(req: ScheduleOffPeakRequest):
    s = get_scheduler()
    job = s.schedule_job(
        task_type=req.task_type,
        payload=req.payload,
        priority=req.priority,
        estimated_tokens=req.estimated_tokens,
    )
    return job.to_dict()


@router.get("/offpeak/jobs")
async def list_offpeak_jobs(status_filter: Optional[str] = None):
    s = get_scheduler()
    jobs = s.list_jobs(status_filter=status_filter)
    return [j.to_dict() for j in jobs]


@router.get("/offpeak/stats")
async def get_offpeak_stats():
    s = get_scheduler()
    return s.get_arbitrage_stats()
