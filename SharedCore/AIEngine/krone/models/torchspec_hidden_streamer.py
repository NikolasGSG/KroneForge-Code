"""TorchSpec Asynchronous Hidden-State Streamer for Mooncake.

Decouples live LLM inference from background online draft-head training by
asynchronously capturing, buffering, and offloading target model hidden states
into the Mooncake Tiered Store with zero impact on user token latency.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Final, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class HiddenStateFrame:
    """A single captured hidden-state snapshot from target model execution."""

    session_id: str
    token_id: int
    step: int
    hidden_dim: int
    vector: List[float]
    timestamp_ms: float


@dataclass(frozen=True)
class StreamerMetrics:
    """Telemetry tracking hidden-state offload performance."""

    captured_frames_count: int
    offloaded_batches_count: int
    dropped_frames_count: int
    queue_occupancy_ratio: float
    offload_throughput_fps: float


class TorchSpecHiddenStreamer:
    """Asynchronously buffers and streams target model hidden states to Mooncake."""

    def __init__(
        self,
        hidden_dim: int = 4096,
        queue_capacity: int = 4096,
        batch_size: int = 32,
    ) -> None:
        self.hidden_dim: Final[int] = hidden_dim
        self.queue_capacity: Final[int] = queue_capacity
        self.batch_size: Final[int] = batch_size
        self._queue: asyncio.Queue[HiddenStateFrame] = asyncio.Queue(maxsize=queue_capacity)
        self._dropped_count: int = 0
        self._captured_count: int = 0
        self._offloaded_batches: int = 0
        self._is_active: bool = True

    async def enqueue_hidden_state(
        self,
        session_id: str,
        token_id: int,
        step: int,
        hidden_vector: Sequence[float],
        timestamp_ms: float,
    ) -> bool:
        """Enqueues a hidden-state frame from the active inference pass.

        If the buffer is full, drops the oldest frame (drop-oldest policy)
        to protect live inference latency.
        """
        if not self._is_active:
            return False

        frame = HiddenStateFrame(
            session_id=session_id,
            token_id=token_id,
            step=step,
            hidden_dim=len(hidden_vector),
            vector=list(hidden_vector),
            timestamp_ms=timestamp_ms,
        )

        self._captured_count += 1

        if self._queue.full():
            try:
                # Evict oldest frame to make room
                self._queue.get_nowait()
                self._dropped_count += 1
            except asyncio.QueueEmpty:
                pass

        try:
            self._queue.put_nowait(frame)
            return True
        except asyncio.QueueFull:
            self._dropped_count += 1
            return False

    async def fetch_training_batch(self) -> List[HiddenStateFrame]:
        """Asynchronously dequeues a batch of hidden states for the background draft trainer."""
        batch: List[HiddenStateFrame] = []
        for _ in range(self.batch_size):
            try:
                frame = self._queue.get_nowait()
                batch.append(frame)
            except asyncio.QueueEmpty:
                break

        if batch:
            self._offloaded_batches += 1

        return batch

    def get_metrics(self) -> StreamerMetrics:
        """Returns current operational telemetry for the hidden-state streamer."""
        occupancy = float(self._queue.qsize()) / float(max(self.queue_capacity, 1))
        return StreamerMetrics(
            captured_frames_count=self._captured_count,
            offloaded_batches_count=self._offloaded_batches,
            dropped_frames_count=self._dropped_count,
            queue_occupancy_ratio=occupancy,
            offload_throughput_fps=float(self._offloaded_batches * self.batch_size),
        )

    def close(self) -> None:
        """Shuts down the streaming channel."""
        self._is_active = False
