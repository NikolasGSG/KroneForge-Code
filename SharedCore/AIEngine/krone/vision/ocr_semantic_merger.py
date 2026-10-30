"""Spatial OCR Bounding Box Merger for OmniParser v2.

Clusters fragmented single-word OCR detections into cohesive multi-word semantic units
using horizontal gap thresholds and vertical line overlap criteria.
Prevents fractured click targets (e.g., merging 'Submit' + 'Query' into a unified button).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from krone.vision.omniparser_v2_detector import ElementType, UiBoundingBox


@dataclass(frozen=True)
class OcrTextChunk:
    """Individual word fragment extracted by raw OCR."""

    text: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    confidence: float

    @property
    def height(self) -> float:
        return max(0.001, self.y_max - self.y_min)

    @property
    def width(self) -> float:
        return max(0.001, self.x_max - self.x_min)


@dataclass(frozen=True)
class MergedSemanticBlock:
    """Consolidated multi-word text block with unified bounding box."""

    block_id: int
    unified_text: str
    bounding_box: UiBoundingBox
    child_chunks: List[OcrTextChunk]


class OcrSemanticMerger:
    """Spatial clustering engine for OCR word segments."""

    def __init__(
        self,
        max_horizontal_gap_ratio: float = 1.6,
        vertical_overlap_min_ratio: float = 0.5,
    ) -> None:
        self.max_gap_ratio = max_horizontal_gap_ratio
        self.min_overlap_ratio = vertical_overlap_min_ratio

    def can_merge(self, chunk_left: OcrTextChunk, chunk_right: OcrTextChunk) -> bool:
        """Determines if two text chunks reside on the same line and are adjacent."""
        # 1. Vertical alignment check: calculate vertical overlap
        y_top = max(chunk_left.y_min, chunk_right.y_min)
        y_bottom = min(chunk_left.y_max, chunk_right.y_max)
        overlap_h = max(0.0, y_bottom - y_top)
        min_h = min(chunk_left.height, chunk_right.height)

        if overlap_h / min_h < self.min_overlap_ratio:
            return False

        # 2. Horizontal proximity check: right chunk must follow left chunk within gap threshold
        gap = chunk_right.x_min - chunk_left.x_max
        # Allow slight negative gap (overlapping OCR boxes) or gap up to max_gap_ratio * height
        max_allowed_gap = min_h * self.max_gap_ratio
        return -0.01 <= gap <= max_allowed_gap

    def merge_chunks_sync(
        self,
        raw_chunks: Sequence[OcrTextChunk],
        start_box_id: int = 1000,
    ) -> List[MergedSemanticBlock]:
        """Clusters sorted OCR chunks into cohesive multi-word text blocks."""
        if not raw_chunks:
            return []

        # Sort chunks primarily by y_min (reading order) then x_min
        sorted_chunks = sorted(raw_chunks, key=lambda c: (round(c.y_min, 2), c.x_min))

        clusters: List[List[OcrTextChunk]] = []

        for chunk in sorted_chunks:
            placed = False
            for cluster in clusters:
                last_chunk = cluster[-1]
                if self.can_merge(last_chunk, chunk):
                    cluster.append(chunk)
                    placed = True
                    break
            if not placed:
                clusters.append([chunk])

        # Convert clusters to unified semantic blocks
        merged_blocks: List[MergedSemanticBlock] = []

        for idx, cluster in enumerate(clusters):
            unified_text = " ".join(c.text for c in cluster)
            x_min = min(c.x_min for c in cluster)
            y_min = min(c.y_min for c in cluster)
            x_max = max(c.x_max for c in cluster)
            y_max = max(c.y_max for c in cluster)
            avg_conf = sum(c.confidence for c in cluster) / len(cluster)

            bbox = UiBoundingBox(
                box_id=start_box_id + idx,
                element_type=ElementType.TEXT_BLOCK,
                confidence=avg_conf,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
            )

            merged_blocks.append(
                MergedSemanticBlock(
                    block_id=start_box_id + idx,
                    unified_text=unified_text,
                    bounding_box=bbox,
                    child_chunks=cluster,
                )
            )

        return merged_blocks

    async def merge_chunks_async(
        self,
        raw_chunks: Sequence[OcrTextChunk],
        start_box_id: int = 1000,
    ) -> List[MergedSemanticBlock]:
        """Asynchronously performs OCR clustering on background thread."""
        return await asyncio.to_thread(self.merge_chunks_sync, raw_chunks, start_box_id)
