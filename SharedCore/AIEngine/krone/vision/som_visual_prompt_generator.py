"""Set-of-Mark (SoM) Visual Prompt Generator for Multimodal Models.

Draws numbered tags and alphanumeric visual anchors over detected GUI elements,
enabling zero-shot reasoning for multimodal Vision-Language Models (Gemini, Claude, GPT).
Translates graphical coordinates into unambiguous textual prompt indices.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from krone.vision.florence2_icon_captioner import IconCaptionRecord
from krone.vision.ocr_semantic_merger import MergedSemanticBlock
from krone.vision.omniparser_v2_detector import UiBoundingBox


@dataclass(frozen=True)
class MarkedVisualElement:
    """An interactable element bound to an unambiguous alphanumeric mark ID."""

    mark_id: int
    element_type: str
    semantic_label: str
    pixel_center: Tuple[int, int]
    normalized_box: UiBoundingBox


@dataclass(frozen=True)
class VisualPromptResult:
    """Consolidated visual prompt containing marked elements and LLM reference string."""

    marked_elements: List[MarkedVisualElement]
    structured_prompt_text: str
    total_marks: int


class SomVisualPromptGenerator:
    """Generates Set-of-Mark prompt representations."""

    def __init__(self, screen_width: int = 1920, screen_height: int = 1080) -> None:
        self.screen_width = screen_width
        self.screen_height = screen_height

    def generate_som_sync(
        self,
        boxes: Sequence[UiBoundingBox],
        text_blocks: Sequence[MergedSemanticBlock],
        icon_captions: Sequence[IconCaptionRecord],
    ) -> VisualPromptResult:
        """Assigns sequential mark indices and formats structured text dictionary."""
        text_lookup = {b.bounding_box.box_id: b.unified_text for b in text_blocks}
        caption_lookup = {c.box_id: c.caption for c in icon_captions}

        marked: List[MarkedVisualElement] = []
        prompt_lines: List[str] = [
            "### INTERACTABLE SCREEN ELEMENTS (Set-of-Mark Index):",
            "Refer to the numbered tags below to execute actions on the UI:",
        ]

        # Sort boxes in top-to-bottom reading order
        sorted_boxes = sorted(boxes, key=lambda b: (round(b.y_min, 2), b.x_min))

        for mark_id, box in enumerate(sorted_boxes, start=1):
            label = text_lookup.get(box.box_id) or caption_lookup.get(box.box_id) or box.element_type.value
            px = int(round(box.center_x * self.screen_width))
            py = int(round(box.center_y * self.screen_height))

            element = MarkedVisualElement(
                mark_id=mark_id,
                element_type=box.element_type.value,
                semantic_label=label,
                pixel_center=(px, py),
                normalized_box=box,
            )
            marked.append(element)

            prompt_lines.append(
                f"- [{mark_id}] {box.element_type.value}: \"{label}\" at ({px}, {py})"
            )

        full_prompt = "\n".join(prompt_lines)
        return VisualPromptResult(
            marked_elements=marked,
            structured_prompt_text=full_prompt,
            total_marks=len(marked),
        )

    async def generate_som_async(
        self,
        boxes: Sequence[UiBoundingBox],
        text_blocks: Sequence[MergedSemanticBlock],
        icon_captions: Sequence[IconCaptionRecord],
    ) -> VisualPromptResult:
        """Asynchronously generates visual prompt representation on background thread."""
        return await asyncio.to_thread(
            self.generate_som_sync, boxes, text_blocks, icon_captions
        )
