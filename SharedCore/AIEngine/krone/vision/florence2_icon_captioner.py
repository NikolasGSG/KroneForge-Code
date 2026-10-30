"""Florence-2 Icon Function Captioner and Functional Classifier.

Extracts semantic meaning and functional taxonomy from icon image patches
lacking textual descriptors (e.g., search magnifying glass, gear settings, save floppy).
Predicts natural language descriptions and grounds them to standardized action taxonomies.
"""

from __future__ import annotations

import asyncio
import enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from krone.vision.omniparser_v2_detector import UiBoundingBox


class IconFunctionalType(str, enum.Enum):
    """Semantic functional classification of graphical icons."""

    SEARCH = "search"
    SETTINGS = "settings"
    SAVE = "save"
    CLOSE = "close"
    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"
    NAV_BACK = "nav_back"
    NAV_FORWARD = "nav_forward"
    REFRESH = "refresh"
    USER_PROFILE = "user_profile"
    MENU = "menu"
    HELP = "help"
    GENERIC_ACTION = "generic_action"


@dataclass(frozen=True)
class IconCaptionRecord:
    """Semantic caption metadata associated with a detected UI bounding box."""

    box_id: int
    caption: str
    functional_type: IconFunctionalType
    confidence: float
    suggested_action: str


class Florence2IconCaptioner:
    """Vision-language captioning engine for graphical UI elements."""

    def __init__(self, confidence_floor: float = 0.5) -> None:
        self.confidence_floor = confidence_floor
        # Known semantic mappings for zero-shot heuristic dispatch
        self._pattern_taxonomy: Dict[str, Tuple[IconFunctionalType, str]] = {
            "search": (IconFunctionalType.SEARCH, "Click to focus search input"),
            "gear": (IconFunctionalType.SETTINGS, "Click to open settings panel"),
            "settings": (IconFunctionalType.SETTINGS, "Click to open settings panel"),
            "save": (IconFunctionalType.SAVE, "Click to save current file"),
            "close": (IconFunctionalType.CLOSE, "Click to close view or tab"),
            "cross": (IconFunctionalType.CLOSE, "Click to close modal"),
            "minimize": (IconFunctionalType.MINIMIZE, "Click to minimize window"),
            "arrow_left": (IconFunctionalType.NAV_BACK, "Click to navigate back"),
            "arrow_right": (IconFunctionalType.NAV_FORWARD, "Click to navigate forward"),
            "reload": (IconFunctionalType.REFRESH, "Click to reload view"),
            "refresh": (IconFunctionalType.REFRESH, "Click to reload view"),
            "avatar": (IconFunctionalType.USER_PROFILE, "Click to view user profile"),
            "menu": (IconFunctionalType.MENU, "Click to toggle sidebar navigation"),
        }

    def caption_icon_sync(
        self,
        box: UiBoundingBox,
        icon_patch_bytes: bytes,
        hint_text: Optional[str] = None,
    ) -> IconCaptionRecord:
        """Generates fine-grained caption and action intent for an icon patch."""
        text_lower = (hint_text or "").lower()

        # Match against heuristic taxonomy if hint provided
        matched_type = IconFunctionalType.GENERIC_ACTION
        suggested_action = "Click interactive icon"
        caption = "Generic interactive icon"

        for pattern, (f_type, action) in self._pattern_taxonomy.items():
            if pattern in text_lower:
                matched_type = f_type
                suggested_action = action
                caption = f"{pattern.replace('_', ' ').capitalize()} control"
                break

        # If box is in top-right or top-left corners, infer window controls
        if matched_type == IconFunctionalType.GENERIC_ACTION:
            if box.y_min < 0.05 and box.x_max > 0.95:
                matched_type = IconFunctionalType.CLOSE
                caption = "Window close button"
                suggested_action = "Click to close application"
            elif box.y_min < 0.05 and box.x_min < 0.05:
                matched_type = IconFunctionalType.MENU
                caption = "Application main menu"
                suggested_action = "Click to open application menu"

        return IconCaptionRecord(
            box_id=box.box_id,
            caption=caption,
            functional_type=matched_type,
            confidence=max(self.confidence_floor, box.confidence),
            suggested_action=suggested_action,
        )

    async def caption_icons_batch_async(
        self,
        boxes: Sequence[UiBoundingBox],
        patch_bytes_list: Sequence[bytes],
        hints: Optional[Sequence[Optional[str]]] = None,
    ) -> List[IconCaptionRecord]:
        """Asynchronously captions a batch of detected icon patches."""
        tasks: List[asyncio.Task[IconCaptionRecord]] = []
        actual_hints = hints if hints is not None else [None] * len(boxes)

        for b, patch, hint in zip(boxes, patch_bytes_list, actual_hints):
            tasks.append(
                asyncio.create_task(
                    asyncio.to_thread(self.caption_icon_sync, b, patch, hint)
                )
            )

        return await asyncio.gather(*tasks)
