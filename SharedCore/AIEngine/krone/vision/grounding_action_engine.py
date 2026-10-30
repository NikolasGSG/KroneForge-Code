"""Semantic UI Action Grounding Engine for KroneForge v3.0.

Resolves natural language operator instructions into exact pixel coordinates
by cross-referencing OCR semantic text, icon functional captions, and spatial anchors.
Emits executable action directives for the desktop OS driver and GPUI simulator.
"""

from __future__ import annotations

import asyncio
import enum
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from krone.vision.florence2_icon_captioner import IconCaptionRecord
from krone.vision.ocr_semantic_merger import MergedSemanticBlock
from krone.vision.omniparser_v2_detector import UiBoundingBox


class ActionType(str, enum.Enum):
    """Primitive OS input actions emitted by the grounding engine."""

    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    RIGHT_CLICK = "right_click"
    TYPE_TEXT = "type_text"
    SCROLL_UP = "scroll_up"
    SCROLL_DOWN = "scroll_down"
    HOVER = "hover"
    DRAG_AND_DROP = "drag_and_drop"


@dataclass(frozen=True)
class GroundingTarget:
    """Resolved interactable UI target."""

    target_id: int
    matched_text: str
    confidence: float
    pixel_x: int
    pixel_y: int
    bounding_box: UiBoundingBox


@dataclass(frozen=True)
class ActionDirective:
    """Executable action payload targeted at specific screen coordinates."""

    action_type: ActionType
    target: GroundingTarget
    payload_text: Optional[str] = None
    reasoning: str = ""


class GroundingActionEngine:
    """Natural Language to UI coordinate grounding resolver."""

    def __init__(self, default_screen_width: int = 1920, default_screen_height: int = 1080) -> None:
        self.screen_width = default_screen_width
        self.screen_height = default_screen_height

    def resolve_target_sync(
        self,
        instruction: str,
        text_blocks: Sequence[MergedSemanticBlock],
        icon_captions: Sequence[IconCaptionRecord],
        all_boxes: Sequence[UiBoundingBox],
    ) -> Optional[GroundingTarget]:
        """Resolves target coordinate matching the natural language instruction."""
        instr_lower = instruction.lower()

        # 1. Match against OCR text blocks (exact or substring match)
        best_target: Optional[GroundingTarget] = None
        highest_score = 0.0

        box_lookup = {b.box_id: b for b in all_boxes}

        for block in text_blocks:
            block_text = block.unified_text.lower()
            score = 0.0

            if block_text in instr_lower:
                score = 0.95
            elif any(word in instr_lower for word in block_text.split() if len(word) > 2):
                score = 0.70

            # Spatial anchor heuristics
            if "top" in instr_lower and block.bounding_box.center_y < 0.3:
                score += 0.1
            if "bottom" in instr_lower and block.bounding_box.center_y > 0.7:
                score += 0.1
            if "left" in instr_lower and block.bounding_box.center_x < 0.3:
                score += 0.1
            if "right" in instr_lower and block.bounding_box.center_x > 0.7:
                score += 0.1

            if score > highest_score and score >= 0.6:
                highest_score = score
                px = int(round(block.bounding_box.center_x * self.screen_width))
                py = int(round(block.bounding_box.center_y * self.screen_height))
                best_target = GroundingTarget(
                    target_id=block.block_id,
                    matched_text=block.unified_text,
                    confidence=min(1.0, score),
                    pixel_x=px,
                    pixel_y=py,
                    bounding_box=block.bounding_box,
                )

        # 2. Match against icon captions if no strong text match was found
        if best_target is None or highest_score < 0.8:
            for icon in icon_captions:
                caption_lower = icon.caption.lower()
                icon_type_lower = icon.functional_type.value.lower()
                score = 0.0

                if caption_lower in instr_lower or icon_type_lower in instr_lower:
                    score = 0.85
                elif any(w in instr_lower for w in caption_lower.split() if len(w) > 3):
                    score = 0.65

                if score > highest_score and score >= 0.6:
                    box = box_lookup.get(icon.box_id)
                    if box is not None:
                        highest_score = score
                        px = int(round(box.center_x * self.screen_width))
                        py = int(round(box.center_y * self.screen_height))
                        best_target = GroundingTarget(
                            target_id=icon.box_id,
                            matched_text=icon.caption,
                            confidence=min(1.0, score),
                            pixel_x=px,
                            pixel_y=py,
                            bounding_box=box,
                        )

        return best_target

    async def ground_action_async(
        self,
        instruction: str,
        text_blocks: Sequence[MergedSemanticBlock],
        icon_captions: Sequence[IconCaptionRecord],
        all_boxes: Sequence[UiBoundingBox],
        desired_action: ActionType = ActionType.CLICK,
        text_payload: Optional[str] = None,
    ) -> Optional[ActionDirective]:
        """Asynchronously grounds a natural language command into an executable action directive."""
        target = await asyncio.to_thread(
            self.resolve_target_sync,
            instruction,
            text_blocks,
            icon_captions,
            all_boxes,
        )

        if target is None:
            return None

        reasoning = f"Grounded '{instruction}' to {target.matched_text} at ({target.pixel_x}, {target.pixel_y})"
        return ActionDirective(
            action_type=desired_action,
            target=target,
            payload_text=text_payload,
            reasoning=reasoning,
        )
