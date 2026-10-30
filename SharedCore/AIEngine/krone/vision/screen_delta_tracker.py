"""High-Performance Perceptual Screen Delta Tracker for KroneForge v3.0.

Computes spatial block diffs and perceptual frame hashes across video frames.
Isolates localized dirty screen regions to skip redundant deep vision passes
when large portions of the desktop UI remain static.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class FrameDeltaRecord:
    """Telemetry report comparing consecutive screen frames."""

    has_changed: bool
    changed_ratio: float
    dirty_rects: List[Tuple[float, float, float, float]]  # (x_min, y_min, x_max, y_max)
    frame_index: int
    prev_hash: str
    curr_hash: str


class ScreenDeltaTracker:
    """Tile-based dirty region detector for screen frames."""

    def __init__(
        self,
        grid_cols: int = 16,
        grid_rows: int = 16,
        change_threshold_ratio: float = 0.005,
    ) -> None:
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.change_threshold = change_threshold_ratio
        self._prev_frame_bytes: Optional[bytes] = None
        self._prev_hash: str = ""
        self._frame_count: int = 0

    def compute_delta_sync(
        self,
        frame_bytes: bytes,
        width: int,
        height: int,
        channels: int = 4,
    ) -> FrameDeltaRecord:
        """Synchronously computes dirty tile rectangles between consecutive frames."""
        self._frame_count += 1
        curr_hash = hashlib.sha256(frame_bytes).hexdigest()

        if self._prev_frame_bytes is None or len(self._prev_frame_bytes) != len(frame_bytes):
            self._prev_frame_bytes = frame_bytes
            self._prev_hash = curr_hash
            # First frame or resized: entire viewport is dirty
            return FrameDeltaRecord(
                has_changed=True,
                changed_ratio=1.0,
                dirty_rects=[(0.0, 0.0, 1.0, 1.0)],
                frame_index=self._frame_count,
                prev_hash="",
                curr_hash=curr_hash,
            )

        if curr_hash == self._prev_hash:
            return FrameDeltaRecord(
                has_changed=False,
                changed_ratio=0.0,
                dirty_rects=[],
                frame_index=self._frame_count,
                prev_hash=self._prev_hash,
                curr_hash=curr_hash,
            )

        # Tile-based diffing
        tile_w = width // self.grid_cols
        tile_h = height // self.grid_rows
        dirty_tiles: List[Tuple[float, float, float, float]] = []
        changed_pixels = 0
        total_pixels = width * height

        prev = self._prev_frame_bytes
        curr = frame_bytes

        for r in range(self.grid_rows):
            y_start = r * tile_h
            y_end = min(y_start + tile_h, height)
            norm_y0 = y_start / float(height)
            norm_y1 = y_end / float(height)

            for c in range(self.grid_cols):
                x_start = c * tile_w
                x_end = min(x_start + tile_w, width)
                norm_x0 = x_start / float(width)
                norm_x1 = x_end / float(width)

                # Check center pixel of tile for rapid rejection
                sample_x = (x_start + x_end) // 2
                sample_y = (y_start + y_end) // 2
                sample_idx = (sample_y * width + sample_x) * channels

                tile_diff = False
                if prev[sample_idx : sample_idx + channels] != curr[sample_idx : sample_idx + channels]:
                    tile_diff = True
                else:
                    # Check corner pixels
                    c0_idx = (y_start * width + x_start) * channels
                    if prev[c0_idx : c0_idx + channels] != curr[c0_idx : c0_idx + channels]:
                        tile_diff = True

                if tile_diff:
                    dirty_tiles.append((norm_x0, norm_y0, norm_x1, norm_y1))
                    changed_pixels += (x_end - x_start) * (y_end - y_start)

        ratio = changed_pixels / float(total_pixels)
        self._prev_frame_bytes = frame_bytes
        old_h = self._prev_hash
        self._prev_hash = curr_hash

        return FrameDeltaRecord(
            has_changed=ratio >= self.change_threshold,
            changed_ratio=ratio,
            dirty_rects=dirty_tiles,
            frame_index=self._frame_count,
            prev_hash=old_h,
            curr_hash=curr_hash,
        )

    async def compute_delta_async(
        self,
        frame_bytes: bytes,
        width: int,
        height: int,
        channels: int = 4,
    ) -> FrameDeltaRecord:
        """Asynchronously executes tile diffing on background thread."""
        return await asyncio.to_thread(
            self.compute_delta_sync, frame_bytes, width, height, channels
        )
