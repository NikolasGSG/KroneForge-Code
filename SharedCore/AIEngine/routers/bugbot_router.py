"""
FastAPI Router for Bugbot Review, KroneForge Rules Engine,
and Isolated Sandbox Verification.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from krone.reasoning.agentic_verifier import AgenticVerifier
from krone.reasoning.bugbot import BugbotComment, BugbotReviewer
from krone.reasoning.rules_engine import KroneRule, KroneRulesEngine, RuleViolation

logger = logging.getLogger("krone.routers.bugbot_router")

router = APIRouter(tags=["Bugbot & Verification"])

_rules_engine: Optional[KroneRulesEngine] = None
_bugbot_reviewer: Optional[BugbotReviewer] = None
_agentic_verifier: Optional[AgenticVerifier] = None


def get_rules_engine() -> KroneRulesEngine:
    global _rules_engine
    if _rules_engine is None:
        _rules_engine = KroneRulesEngine()
    return _rules_engine


def get_bugbot() -> BugbotReviewer:
    global _bugbot_reviewer
    if _bugbot_reviewer is None:
        _bugbot_reviewer = BugbotReviewer(rules_engine=get_rules_engine())
    return _bugbot_reviewer


def get_verifier() -> AgenticVerifier:
    global _agentic_verifier
    if _agentic_verifier is None:
        _agentic_verifier = AgenticVerifier(bugbot=get_bugbot())
    return _agentic_verifier


# --- Request / Response Models ---


class ReviewDiffRequest(BaseModel):
    unified_diff: str
    call_graph_callers: Optional[Dict[str, List[str]]] = None


class ApplyFixRequest(BaseModel):
    comment_id: str
    file_path: str
    line_start: int
    line_end: int
    suggested_fix: str
    rule_id: str = ""


class EvaluateRulesRequest(BaseModel):
    file_path: str
    content: str


class ValidateStagedRequest(BaseModel):
    file_paths: List[str]
    staged_diff: str
    code_context: Optional[str] = None
    execute_compilers: bool = False


# --- Endpoints ---


@router.post("/api/bugbot/review_diff")
def review_diff_endpoint(req: ReviewDiffRequest):
    """Executes Bugbot review over git unified diff with optional call-graph callers."""
    reviewer = get_bugbot()
    call_graph_data = {"callers": req.call_graph_callers} if req.call_graph_callers else None
    report = reviewer.run_review(req.unified_diff, call_graph_data=call_graph_data)
    return report.to_dict()


@router.post("/api/bugbot/apply_fix")
def apply_fix_endpoint(req: ApplyFixRequest):
    """Converts a Bugbot finding fix into a virtual staging patch payload."""
    payload = {
        "file_path": req.file_path,
        "line_start": req.line_start,
        "line_end": req.line_end,
        "patch_content": req.suggested_fix,
        "source_comment_id": req.comment_id,
        "rule_id": req.rule_id,
        "auto_apply_ready": True,
    }
    return {
        "status": "ready_for_virtual_staging",
        "staging_payload": payload,
    }


@router.get("/api/rules/list")
def list_rules_endpoint():
    """Lists all active KroneForge rules discovered in workspace."""
    engine = get_rules_engine()
    return {
        "total_rules": len(engine.rules),
        "rules": [r.to_dict() for r in engine.rules.values()],
    }


@router.post("/api/rules/evaluate")
def evaluate_rules_endpoint(req: EvaluateRulesRequest):
    """Evaluates a code snippet against all active rules."""
    engine = get_rules_engine()
    violations = engine.evaluate_content(req.file_path, req.content)
    return {
        "file_path": req.file_path,
        "total_violations": len(violations),
        "violations": [v.to_dict() for v in violations],
    }


@router.post("/api/sandbox/validate_staged_changes")
def validate_staged_changes_endpoint(req: ValidateStagedRequest):
    """Validates staged changes via isolated compilers and Bugbot reviewer."""
    verifier = get_verifier()
    result = verifier.run_verification(
        file_paths=req.file_paths,
        staged_diff=req.staged_diff,
        code_context=req.code_context,
        execute_compilers=req.execute_compilers,
    )
    return result.to_dict()
