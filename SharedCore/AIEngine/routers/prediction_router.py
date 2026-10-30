"""
FastAPI Router for Next-Edit Prediction, FIM, and Tab-to-Jump Navigation.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from krone.ide.edit_prediction import (
    NextEditPredictionEngine,
    PredictionFormat,
    PredictionLocation,
    TabToJumpIndicator,
)
from krone.ide.edit_prediction_cli import compute_kept_rate, KeptRateMetrics

logger = logging.getLogger("krone.routers.prediction_router")

router = APIRouter(prefix="/api/ide", tags=["Next-Edit Prediction"])

_prediction_engine: Optional[NextEditPredictionEngine] = None


def get_prediction_engine() -> NextEditPredictionEngine:
    global _prediction_engine
    if _prediction_engine is None:
        _prediction_engine = NextEditPredictionEngine()
    return _prediction_engine


class RecordEditRequest(BaseModel):
    file_path: str
    line_number: int
    before_text: str
    after_text: str


class PredictNextEditRequest(BaseModel):
    file_path: str
    prefix_code: str
    suffix_code: str
    cursor_line: int
    cursor_col: int
    format: str = "sweep"  # sweep, zeta2, codestral, qwen, glm
    showing_completions: bool = False
    in_leading_whitespace: bool = False
    target_jump_file: Optional[str] = None
    target_jump_line: Optional[int] = None


class PredictNextEditResponse(BaseModel):
    suggested_text: str
    format_used: str
    location: str
    rewrite_start_line: int
    rewrite_end_line: int
    should_jump: bool
    jump_label: str
    jump_target_file: str
    jump_target_line: int
    confidence: float
    latency_ms: float
    suppressed: bool


class EvaluateKeptRateRequest(BaseModel):
    suggested_text: str
    accepted_text: str


@router.post("/record_edit_event")
def record_edit(req: RecordEditRequest):
    engine = get_prediction_engine()
    engine.record_edit(
        file_path=req.file_path,
        line_number=req.line_number,
        before=req.before_text,
        after=req.after_text,
    )
    return {"status": "recorded", "buffer_size": len(engine.ring_buffer.buffer)}


@router.post("/predict_next_edit", response_model=PredictNextEditResponse)
def predict_next_edit(req: PredictNextEditRequest):
    start_t = time.perf_counter()
    engine = get_prediction_engine()

    # 1. LSP Conflict Guard
    if engine.should_suppress_prediction(req.showing_completions, req.in_leading_whitespace):
        return PredictNextEditResponse(
            suggested_text="",
            format_used=req.format,
            location="suppressed",
            rewrite_start_line=req.cursor_line,
            rewrite_end_line=req.cursor_line,
            should_jump=False,
            jump_label="",
            jump_target_file=req.file_path,
            jump_target_line=req.cursor_line,
            confidence=0.0,
            latency_ms=0.0,
            suppressed=True,
        )

    # 2. Format requested prompt
    fmt = PredictionFormat(req.format) if req.format in PredictionFormat._value2member_map_ else PredictionFormat.SWEEP
    prompt = engine.build_prompt(
        format_type=fmt,
        file_path=req.file_path,
        prefix=req.prefix_code,
        suffix=req.suffix_code,
        cursor_line=req.cursor_line,
    )

    # 3. Tab to Jump determination
    target_file = req.target_jump_file or req.file_path
    target_line = req.target_jump_line if req.target_jump_line is not None else req.cursor_line

    jump_indicator = engine.evaluate_tab_to_jump(
        current_file=req.file_path,
        current_line=req.cursor_line,
        predicted_target_file=target_file,
        predicted_target_line=target_line,
    )

    # Default predictive completion heuristics based on syntax context
    last_line = req.prefix_code.splitlines()[-1] if req.prefix_code.splitlines() else ""
    suggested = ""
    if last_line.strip().endswith("{") or last_line.strip().endswith(":"):
        suggested = "\n    "
    elif "fn " in last_line and "(" in last_line and not last_line.strip().endswith(")"):
        suggested = ") -> Result<(), KroneError> {"

    latency = (time.perf_counter() - start_t) * 1000.0

    return PredictNextEditResponse(
        suggested_text=suggested,
        format_used=fmt.value,
        location=PredictionLocation.TAB_TO_JUMP.value if jump_indicator.should_jump else PredictionLocation.AT_CURSOR.value,
        rewrite_start_line=req.cursor_line,
        rewrite_end_line=req.cursor_line,
        should_jump=jump_indicator.should_jump,
        jump_label=jump_indicator.indicator_label,
        jump_target_file=jump_indicator.target_file,
        jump_target_line=jump_indicator.target_line,
        confidence=0.88,
        latency_ms=round(latency, 2),
        suppressed=False,
    )


@router.post("/evaluate_kept_rate")
def evaluate_kept_rate_endpoint(req: EvaluateKeptRateRequest):
    metrics: KeptRateMetrics = compute_kept_rate(req.suggested_text, req.accepted_text)
    return metrics.to_dict()
