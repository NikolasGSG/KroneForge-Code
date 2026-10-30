"""Autonomous GUI Operator Specialist for KroneForge v3.0.

Autonomous desktop agent driving interactive software tools and OS interfaces.
Combines OmniParser v2 vision, Florence-2 icon reasoning, OCR semantic clustering,
action grounding, and perceptual screen delta tracking to complete multi-step goals.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from krone.vision.florence2_icon_captioner import Florence2IconCaptioner, IconCaptionRecord
from krone.vision.grounding_action_engine import ActionDirective, ActionType, GroundingActionEngine
from krone.vision.ocr_semantic_merger import MergedSemanticBlock, OcrSemanticMerger, OcrTextChunk
from krone.vision.omniparser_v2_detector import DetectionResult, OmniParserV2Detector, UiBoundingBox
from krone.vision.screen_delta_tracker import FrameDeltaRecord, ScreenDeltaTracker

logger = logging.getLogger(__name__)


@dataclass
class GuiTaskPlan:
    """Multi-step UI operation task plan."""

    task_id: str
    goal_description: str
    steps: List[str]
    max_retries_per_step: int = 3


@dataclass
class StepExecutionResult:
    """Outcome of an individual autonomous GUI navigation step."""

    step_index: int
    instruction: str
    action_directive: Optional[ActionDirective]
    delta_observed: bool
    success: bool
    message: str


@dataclass
class GuiOperationReport:
    """Comprehensive execution report of an autonomous GUI mission."""

    task_id: str
    goal: str
    completed_steps: List[StepExecutionResult]
    overall_success: bool
    total_actions: int
    execution_time_sec: float


class AutonomousGuiOperator:
    """Autonomous agent driving desktop and web applications via vision grounding."""

    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
    ) -> None:
        self.screen_width = screen_width
        self.screen_height = screen_height

        self.detector = OmniParserV2Detector()
        self.captioner = Florence2IconCaptioner()
        self.ocr_merger = OcrSemanticMerger()
        self.grounding_engine = GroundingActionEngine(screen_width, screen_height)
        self.delta_tracker = ScreenDeltaTracker()

    async def parse_screen_async(
        self,
        frame_bytes: bytes,
        raw_ocr_chunks: Optional[Sequence[OcrTextChunk]] = None,
    ) -> Tuple[DetectionResult, List[MergedSemanticBlock], List[IconCaptionRecord]]:
        """Executes full vision parsing pipeline across a captured screenshot."""
        # 1. Detect UI bounding boxes
        detection = await self.detector.detect_elements_async(
            frame_bytes, self.screen_width, self.screen_height
        )

        # 2. Cluster OCR text chunks
        chunks = raw_ocr_chunks if raw_ocr_chunks is not None else []
        text_blocks = await self.ocr_merger.merge_chunks_async(chunks)

        # 3. Caption graphical icons
        patch_bytes = [b""] * len(detection.boxes)
        captions = await self.captioner.caption_icons_batch_async(
            detection.boxes, patch_bytes
        )

        return detection, text_blocks, captions

    async def step_navigate_async(
        self,
        instruction: str,
        frame_bytes: bytes,
        raw_ocr_chunks: Optional[Sequence[OcrTextChunk]] = None,
        desired_action: ActionType = ActionType.CLICK,
        text_payload: Optional[str] = None,
    ) -> StepExecutionResult:
        """Parses the current screen and resolves/executes a single navigation step."""
        detection, text_blocks, captions = await self.parse_screen_async(
            frame_bytes, raw_ocr_chunks
        )

        # Ground instruction to exact pixel target
        directive = await self.grounding_engine.ground_action_async(
            instruction=instruction,
            text_blocks=text_blocks,
            icon_captions=captions,
            all_boxes=detection.boxes,
            desired_action=desired_action,
            text_payload=text_payload,
        )

        if directive is None:
            return StepExecutionResult(
                step_index=0,
                instruction=instruction,
                action_directive=None,
                delta_observed=False,
                success=False,
                message=f"Failed to ground instruction '{instruction}' on current screen",
            )

        # Check delta relative to previous frame
        delta = await self.delta_tracker.compute_delta_async(
            frame_bytes, self.screen_width, self.screen_height
        )

        logger.info(
            "Executed action: %s at (%d, %d)",
            directive.action_type.value,
            directive.target.pixel_x,
            directive.target.pixel_y,
        )

        return StepExecutionResult(
            step_index=0,
            instruction=instruction,
            action_directive=directive,
            delta_observed=delta.has_changed,
            success=True,
            message=directive.reasoning,
        )

    async def execute_goal_async(
        self,
        plan: GuiTaskPlan,
        frame_supplier: Callable[[], bytes],
        ocr_supplier: Optional[Callable[[], Sequence[OcrTextChunk]]] = None,
    ) -> GuiOperationReport:
        """Executes a multi-step GUI automation plan sequentially."""
        start_time = time.perf_counter()
        results: List[StepExecutionResult] = []
        overall_success = True

        for step_idx, step_instruction in enumerate(plan.steps):
            frame = frame_supplier()
            ocr_chunks = ocr_supplier() if ocr_supplier is not None else None

            # Determine action intent
            desired_action = ActionType.CLICK
            payload: Optional[str] = None

            if "type" in step_instruction.lower() or "input" in step_instruction.lower():
                desired_action = ActionType.TYPE_TEXT
                # Extract text inside quotes if present
                if '"' in step_instruction:
                    parts = step_instruction.split('"')
                    if len(parts) >= 2:
                        payload = parts[1]

            step_res = await self.step_navigate_async(
                instruction=step_instruction,
                frame_bytes=frame,
                raw_ocr_chunks=ocr_chunks,
                desired_action=desired_action,
                text_payload=payload,
            )
            step_res.step_index = step_idx
            results.append(step_res)

            if not step_res.success:
                overall_success = False
                break

            # Brief pause between physical UI actions
            await asyncio.sleep(0.05)

        elapsed = time.perf_counter() - start_time
        return GuiOperationReport(
            task_id=plan.task_id,
            goal=plan.goal_description,
            completed_steps=results,
            overall_success=overall_success,
            total_actions=len(results),
            execution_time_sec=elapsed,
        )
