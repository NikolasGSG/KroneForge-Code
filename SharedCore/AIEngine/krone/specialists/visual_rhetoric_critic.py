"""Multimodal Vision Critic for KroneSlides Visual Rhetoric.

Audits rendered Vello slide frames and OmniParser bounding boxes for WCAG 2.1
contrast ratio compliance, typography scale hierarchy, and spatial balance.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import math
from typing import Final, Sequence


@dataclass(frozen=True)
class ContrastEvaluation:
    """WCAG 2.1 contrast ratio audit between foreground and background colors."""

    element_id: str
    foreground_rgb: tuple[int, int, int]
    background_rgb: tuple[int, int, int]
    contrast_ratio: float
    wcag_aa_passed: bool
    wcag_aaa_passed: bool


@dataclass(frozen=True)
class TypographyFinding:
    """Evaluation of element font size, hierarchy, and text clipping."""

    element_id: str
    font_size_pt: float
    hierarchy_tier: str  # "title", "subtitle", "body", "footnote"
    is_clipped: bool
    recommendation: str | None


@dataclass(frozen=True)
class SlideCriticReport:
    """Comprehensive visual rhetoric audit report for a slide canvas."""

    slide_id: str
    contrast_evaluations: list[ContrastEvaluation]
    typography_findings: list[TypographyFinding]
    layout_balance_score: float
    visual_rhetoric_score: float
    critical_issues: list[str]
    suggestions: list[str]


@dataclass(frozen=True)
class SlideVisualElement:
    """Visual slide element descriptor extracted from scene graph or OmniParser."""

    element_id: str
    text_content: str
    font_size_pt: float
    fg_rgb: tuple[int, int, int]
    bg_rgb: tuple[int, int, int]
    bbox_xywh: tuple[float, float, float, float]
    measured_text_width: float


class VisualRhetoricCritic:
    """Autonomous vision critic evaluating slide design aesthetics and accessibility."""

    def __init__(self, min_contrast_aa: float = 4.5, min_contrast_large: float = 3.0) -> None:
        self.min_contrast_aa: Final[float] = min_contrast_aa
        self.min_contrast_large: Final[float] = min_contrast_large

    async def critique_slide(
        self,
        slide_id: str,
        elements: Sequence[SlideVisualElement],
        canvas_width: float = 1920.0,
        canvas_height: float = 1080.0,
    ) -> SlideCriticReport:
        """Asynchronously executes full visual rhetoric critique over slide elements."""
        return await asyncio.to_thread(
            self._critique_sync,
            slide_id,
            elements,
            canvas_width,
            canvas_height,
        )

    def _critique_sync(
        self,
        slide_id: str,
        elements: Sequence[SlideVisualElement],
        canvas_w: float,
        canvas_h: float,
    ) -> SlideCriticReport:
        contrast_evals: list[ContrastEvaluation] = []
        typo_findings: list[TypographyFinding] = []
        critical_issues: list[str] = []
        suggestions: list[str] = []

        total_elements = len(elements)
        if total_elements == 0:
            return SlideCriticReport(
                slide_id=slide_id,
                contrast_evaluations=[],
                typography_findings=[],
                layout_balance_score=1.0,
                visual_rhetoric_score=1.0,
                critical_issues=["Slide contains no visual elements."],
                suggestions=["Add structured titles, charts, or bulleted claims."],
            )

        # 1. Evaluate contrast ratios
        passed_aa_count = 0
        for elem in elements:
            ratio = self._calculate_contrast_ratio(elem.fg_rgb, elem.bg_rgb)
            is_large_text = elem.font_size_pt >= 18.0
            threshold_aa = self.min_contrast_large if is_large_text else self.min_contrast_aa
            threshold_aaa = 4.5 if is_large_text else 7.0

            aa_ok = ratio >= threshold_aa
            aaa_ok = ratio >= threshold_aaa

            if aa_ok:
                passed_aa_count += 1
            else:
                critical_issues.append(
                    f"Low contrast ({ratio:.2f}:1 < {threshold_aa}:1) on '{elem.element_id}'"
                )

            contrast_evals.append(
                ContrastEvaluation(
                    element_id=elem.element_id,
                    foreground_rgb=elem.fg_rgb,
                    background_rgb=elem.bg_rgb,
                    contrast_ratio=round(ratio, 2),
                    wcag_aa_passed=aa_ok,
                    wcag_aaa_passed=aaa_ok,
                )
            )

        # 2. Evaluate typography and clipping
        for elem in elements:
            # Determine hierarchy
            if elem.font_size_pt >= 36.0:
                tier = "title"
            elif elem.font_size_pt >= 24.0:
                tier = "subtitle"
            elif elem.font_size_pt >= 14.0:
                tier = "body"
            else:
                tier = "footnote"

            # Check clipping: measured width exceeds bounding box width
            bbox_w = elem.bbox_xywh[2]
            is_clipped = elem.measured_text_width > (bbox_w + 2.0)
            rec = None

            if is_clipped:
                rec = f"Increase bounding box width by {elem.measured_text_width - bbox_w:.1f}px to avoid text clipping."
                critical_issues.append(f"Text clipped in '{elem.element_id}'")
            elif elem.font_size_pt < 12.0:
                rec = "Font size below 12pt may be illegible from conference room distances."
                suggestions.append(rec)

            typo_findings.append(
                TypographyFinding(
                    element_id=elem.element_id,
                    font_size_pt=elem.font_size_pt,
                    hierarchy_tier=tier,
                    is_clipped=is_clipped,
                    recommendation=rec,
                )
            )

        # 3. Spatial layout balance (centroid distance from center)
        mid_x = canvas_w / 2.0
        mid_y = canvas_h / 2.0
        center_dev_sum = 0.0

        for elem in elements:
            cx = elem.bbox_xywh[0] + (elem.bbox_xywh[2] / 2.0)
            cy = elem.bbox_xywh[1] + (elem.bbox_xywh[3] / 2.0)
            dev = math.sqrt((cx - mid_x) ** 2 + (cy - mid_y) ** 2)
            center_dev_sum += dev

        avg_dev = center_dev_sum / total_elements
        max_possible_dev = math.sqrt(mid_x**2 + mid_y**2)
        layout_balance = max(0.0, 1.0 - (avg_dev / max_possible_dev))

        contrast_score = passed_aa_count / max(1, total_elements)
        visual_rhetoric_score = round((contrast_score * 0.6) + (layout_balance * 0.4), 2)

        if not critical_issues and visual_rhetoric_score >= 0.8:
            suggestions.append("Visual composition meets executive presentation standards.")

        return SlideCriticReport(
            slide_id=slide_id,
            contrast_evaluations=contrast_evals,
            typography_findings=typo_findings,
            layout_balance_score=round(layout_balance, 2),
            visual_rhetoric_score=visual_rhetoric_score,
            critical_issues=critical_issues,
            suggestions=suggestions,
        )

    def _calculate_contrast_ratio(
        self,
        rgb1: tuple[int, int, int],
        rgb2: tuple[int, int, int],
    ) -> float:
        l1 = self._relative_luminance(rgb1)
        l2 = self._relative_luminance(rgb2)
        lighter = max(l1, l2)
        darker = min(l1, l2)
        return (lighter + 0.05) / (darker + 0.05)

    def _relative_luminance(self, rgb: tuple[int, int, int]) -> float:
        def channel_lum(val: int) -> float:
            c = val / 255.0
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        r = channel_lum(rgb[0])
        g = channel_lum(rgb[1])
        b = channel_lum(rgb[2])
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
