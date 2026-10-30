"""Multimodal Deictic Intent Grounder.

Fuses spoken conversational transcripts, Florence-2 icon captions, Set-of-Mark tags,
and eCPG AST symbols to resolve ambiguous deictic references ("refactor this function to match that cell").
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Final, Sequence

from krone.vision.florence2_icon_captioner import IconCaptionRecord
from krone.vision.som_visual_prompt_generator import MarkedVisualElement


class ReferentDomain(str, Enum):
    """Domain taxonomy for cross-suite multimodal referents."""

    CODE_SYMBOL = "code_symbol"
    SHEET_CELL = "sheet_cell"
    SLIDE_ELEMENT = "slide_element"
    UI_BUTTON = "ui_button"
    DOCUMENT_SECTION = "document_section"


@dataclass(frozen=True)
class GroundedReferent:
    """Resolved entity bound to a deictic pronoun reference."""

    pronoun: str
    domain: ReferentDomain
    canonical_id: str
    label: str
    confidence: float
    source_modality: str
    bounding_box: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class GroundedIntentResult:
    """Fully grounded user intent with canonical entities resolved."""

    original_command: str
    grounded_command: str
    referents: list[GroundedReferent]
    overall_confidence: float
    is_fully_resolved: bool


@dataclass
class MultimodalContextSnapshot:
    """Consolidated workspace context across code, sheets, slides, and UI."""

    active_symbols: list[dict[str, Any]] = field(default_factory=list)  # e.g., [{"name": "calc_tax", "kind": "function"}]
    active_cells: list[dict[str, Any]] = field(default_factory=list)    # e.g., [{"address": "B4", "sheet": "Pricing", "value": "150.0"}]
    marked_elements: list[MarkedVisualElement] = field(default_factory=list)
    icon_captions: list[IconCaptionRecord] = field(default_factory=list)
    cursor_hover_target: str | None = None


class MultimodalIntentGrounder:
    """Autonomous resolver translating spoken deictic references into unambiguous symbols."""

    DEICTIC_PATTERN: Final[re.Pattern[str]] = re.compile(
        r'\b(?P<pronoun>this|that|here|these|those)\s+(?P<noun>function|method|class|struct|cell|column|row|table|button|icon|slide|paragraph)?\b',
        re.IGNORECASE,
    )

    async def ground_spoken_intent(
        self,
        command: str,
        context: MultimodalContextSnapshot,
    ) -> GroundedIntentResult:
        """Asynchronously resolves all deictic references within a spoken command."""
        return await asyncio.to_thread(self._ground_sync, command, context)

    def _ground_sync(
        self,
        command: str,
        ctx: MultimodalContextSnapshot,
    ) -> GroundedIntentResult:
        referents: list[GroundedReferent] = []
        grounded_text = command

        # Find all occurrences of deictic references in command
        matches = list(self.DEICTIC_PATTERN.finditer(command))
        if not matches:
            return GroundedIntentResult(
                original_command=command,
                grounded_command=command,
                referents=[],
                overall_confidence=1.0,
                is_fully_resolved=True,
            )

        for match in matches:
            full_match = match.group(0)
            pronoun = match.group("pronoun").lower()
            noun = (match.group("noun") or "").lower()

            ref = self._resolve_single_reference(pronoun, noun, ctx)
            if ref:
                referents.append(ref)
                # Substitute in grounded command with canonical label
                grounded_text = grounded_text.replace(full_match, f"`{ref.canonical_id}`", 1)

        total_confidence = 1.0
        if referents:
            total_confidence = sum(r.confidence for r in referents) / len(referents)

        is_complete = len(referents) == len(matches)

        return GroundedIntentResult(
            original_command=command,
            grounded_command=grounded_text,
            referents=referents,
            overall_confidence=round(total_confidence, 2),
            is_fully_resolved=is_complete,
        )

    def _resolve_single_reference(
        self,
        pronoun: str,
        noun: str,
        ctx: MultimodalContextSnapshot,
    ) -> GroundedReferent | None:
        # Case A: Code symbols ("this function", "this method", "that class")
        if noun in ("function", "method", "class", "struct") or (not noun and ctx.cursor_hover_target and "symbol:" in ctx.cursor_hover_target):
            if ctx.active_symbols:
                target_sym = ctx.active_symbols[0]
                name = target_sym.get("name", "active_symbol")
                kind = target_sym.get("kind", "symbol")
                return GroundedReferent(
                    pronoun=pronoun,
                    domain=ReferentDomain.CODE_SYMBOL,
                    canonical_id=f"symbol:{name}",
                    label=f"{kind} {name}",
                    confidence=0.95,
                    source_modality="ecpg_ast",
                )

        # Case B: Spreadsheet cells ("that cell", "this column", "this row")
        if noun in ("cell", "column", "row", "table") or (not noun and ctx.cursor_hover_target and "cell:" in ctx.cursor_hover_target):
            if ctx.active_cells:
                target_cell = ctx.active_cells[0]
                addr = target_cell.get("address", "A1")
                sheet = target_cell.get("sheet", "Sheet1")
                return GroundedReferent(
                    pronoun=pronoun,
                    domain=ReferentDomain.SHEET_CELL,
                    canonical_id=f"cell:{sheet}!{addr}",
                    label=f"cell {sheet}!{addr}",
                    confidence=0.96,
                    source_modality="ironcalc_grid",
                )

        # Case C: UI Buttons / Florence-2 Icons ("that button", "this icon")
        if noun in ("button", "icon") or (not noun and ctx.marked_elements):
            if ctx.marked_elements:
                elem = ctx.marked_elements[0]
                bbox = (
                    elem.normalized_box.x_min,
                    elem.normalized_box.y_min,
                    elem.normalized_box.x_max,
                    elem.normalized_box.y_max,
                )
                return GroundedReferent(
                    pronoun=pronoun,
                    domain=ReferentDomain.UI_BUTTON,
                    canonical_id=f"som_mark:{elem.mark_id}:{elem.semantic_label}",
                    label=elem.semantic_label,
                    confidence=0.91,
                    source_modality="som_mark",
                    bounding_box=bbox,
                )
            if ctx.icon_captions:
                icon = ctx.icon_captions[0]
                return GroundedReferent(
                    pronoun=pronoun,
                    domain=ReferentDomain.UI_BUTTON,
                    canonical_id=f"florence2_icon:{icon.box_id}:{icon.functional_type.value}",
                    label=icon.caption,
                    confidence=icon.confidence,
                    source_modality="florence2_caption",
                )

        # Fallback to cursor hover target if available
        if ctx.cursor_hover_target:
            return GroundedReferent(
                pronoun=pronoun,
                domain=ReferentDomain.CODE_SYMBOL,
                canonical_id=ctx.cursor_hover_target,
                label=ctx.cursor_hover_target,
                confidence=0.80,
                source_modality="gaze_cursor_hover",
            )

        return None
