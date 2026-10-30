"""
KroneForge v2.0 - Chunked Context Prefill & Generation Interleaving Scheduler
Feature Reference: Feature 116 (Chunked Context Prefill & Generation Interleaving Scheduler)

Prevents prefill starvation bubbles by slicing massive prompt contexts into
bounded chunks (e.g. 512 tokens) and interleaving prefill slices with active token decode steps.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.models.chunked_prefill")


class TaskKind(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass
class ScheduledSlice:
    task_id: str
    kind: TaskKind
    token_slice: List[int]
    is_terminal_slice: bool


@dataclass
class BatchStepSchedule:
    step_id: int
    scheduled_slices: List[ScheduledSlice]
    total_tokens_in_step: int
    prefill_token_count: int
    decode_token_count: int


@dataclass
class ManagedInferenceTask:
    task_id: str
    kind: TaskKind
    full_prompt_tokens: List[int]
    processed_count: int = 0
    priority: int = 50
    created_at: float = field(default_factory=time.time)

    @property
    def remaining_tokens(self) -> List[int]:
        return self.full_prompt_tokens[self.processed_count:]

    @property
    def is_finished(self) -> bool:
        return self.processed_count >= len(self.full_prompt_tokens)


class ChunkedPrefillScheduler:
    """
    Interleaves context prefill chunks with token generation steps,
    maintaining tight P99 Inter-Token Latencies (ITL) under heavy prompt loads.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        max_batch_token_budget: int = 2048,
    ) -> None:
        self.chunk_size = chunk_size
        self.max_batch_token_budget = max_batch_token_budget

        self._prefill_queue: List[ManagedInferenceTask] = []
        self._decode_queue: List[ManagedInferenceTask] = []
        self._step_counter = 0
        self._lock = asyncio.Lock()

    async def submit_prefill(self, task_id: str, tokens: List[int], priority: int = 50) -> None:
        """Enqueues a new long prompt for chunked prefilling."""
        async with self._lock:
            task = ManagedInferenceTask(
                task_id=task_id,
                kind=TaskKind.PREFILL,
                full_prompt_tokens=list(tokens),
                priority=priority,
            )
            self._prefill_queue.append(task)
            self._prefill_queue.sort(key=lambda t: t.priority, reverse=True)
            logger.debug("Enqueued prefill task '%s' (%d tokens)", task_id, len(tokens))

    async def submit_decode(self, task_id: str, current_token: int, priority: int = 100) -> None:
        """Enqueues an active generation session for a single decode token step."""
        async with self._lock:
            task = ManagedInferenceTask(
                task_id=task_id,
                kind=TaskKind.DECODE,
                full_prompt_tokens=[current_token],
                priority=priority,
            )
            self._decode_queue.append(task)
            logger.debug("Enqueued decode step for task '%s'", task_id)

    async def schedule_next_iteration(self) -> BatchStepSchedule:
        """
        Synthesizes the optimal execution batch for the next engine iteration,
        guaranteeing high decode priority and packing remaining capacity with prefill chunks.
        """
        async with self._lock:
            self._step_counter += 1
            scheduled: List[ScheduledSlice] = []
            tokens_budget_remaining = self.max_batch_token_budget

            # 1. Prioritize all pending decode tasks (1 token each)
            decode_count = 0
            while self._decode_queue and tokens_budget_remaining > 0:
                dec_task = self._decode_queue.pop(0)
                scheduled.append(
                    ScheduledSlice(
                        task_id=dec_task.task_id,
                        kind=TaskKind.DECODE,
                        token_slice=dec_task.full_prompt_tokens,
                        is_terminal_slice=True,
                    )
                )
                tokens_budget_remaining -= 1
                decode_count += 1

            # 2. Allocate remaining token budget to chunked prefill slices
            prefill_count = 0
            for pref_task in list(self._prefill_queue):
                if tokens_budget_remaining <= 0:
                    break

                available_in_task = len(pref_task.remaining_tokens)
                slice_len = min(self.chunk_size, available_in_task, tokens_budget_remaining)
                slice_tokens = pref_task.full_prompt_tokens[
                    pref_task.processed_count : pref_task.processed_count + slice_len
                ]

                pref_task.processed_count += slice_len
                tokens_budget_remaining -= slice_len
                prefill_count += slice_len

                is_terminal = pref_task.is_finished
                if is_terminal:
                    self._prefill_queue.remove(pref_task)

                scheduled.append(
                    ScheduledSlice(
                        task_id=pref_task.task_id,
                        kind=TaskKind.PREFILL,
                        token_slice=slice_tokens,
                        is_terminal_slice=is_terminal,
                    )
                )

            total_tokens = sum(len(s.token_slice) for s in scheduled)
            return BatchStepSchedule(
                step_id=self._step_counter,
                scheduled_slices=scheduled,
                total_tokens_in_step=total_tokens,
                prefill_token_count=prefill_count,
                decode_token_count=decode_count,
            )

    async def get_queue_depth(self) -> Tuple[int, int]:
        """Returns (pending_prefill_tasks, pending_decode_tasks)."""
        async with self._lock:
            return len(self._prefill_queue), len(self._decode_queue)
