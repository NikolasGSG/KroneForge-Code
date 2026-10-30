import asyncio
import time
import uuid
import logging
from enum import IntEnum
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, AsyncGenerator, Callable

logger = logging.getLogger("ContinuousScheduler")

class PriorityTier(IntEnum):
    INTERACTIVE = 1     # User UI Chat / Code Autocomplete
    HIGH_PRIORITY = 2   # Autonomous Multi-Agent Tool Calls
    NORMAL = 3          # Standard Background Generation
    BATCH_SWARM = 4     # Distributed Swarm Tasks / Mass Indexing

@dataclass(order=True)
class QueuedItem:
    priority: int
    arrival_time: float
    request_id: str = field(compare=False)

@dataclass
class InferenceRequest:
    request_id: str
    prompt_tokens: List[int]
    max_tokens: int
    priority: PriorityTier
    temperature: float
    arrival_time: float
    generated_tokens: List[int] = field(default_factory=list)
    is_prefill_done: bool = False
    is_completed: bool = False
    output_queue: asyncio.Queue = field(default_factory=asyncio.Queue)

class ContinuousBatchScheduler:
    """
    KroneForge v2.0 Continuous Batching Dynamic Scheduler (Feature 6).
    Performs iteration-level scheduling across multi-agent swarms by dynamically
    interleaving prompt evaluation (prefill) and token generation (decode)
    steps with priority-weighted queuing.
    """

    def __init__(
        self,
        step_forward_fn: Optional[Callable[[List[InferenceRequest]], List[Optional[int]]]] = None,
        max_batch_size: int = 16,
        max_tokens_per_step: int = 2048
    ):
        """
        :param step_forward_fn: Synchronous model forward step receiving active requests
                                and returning the next token for each request (or None for EOS).
        :param max_batch_size: Maximum concurrent sequences evaluated per iteration.
        :param max_tokens_per_step: Global token ceiling to prevent VRAM saturation.
        """
        self.step_forward_fn = step_forward_fn or self._default_mock_forward
        self.max_batch_size = max_batch_size
        self.max_tokens_per_step = max_tokens_per_step

        self._queue: asyncio.PriorityQueue[QueuedItem] = asyncio.PriorityQueue()
        self._requests: Dict[str, InferenceRequest] = {}
        self._active_batch: Dict[str, InferenceRequest] = {}
        self._running = False
        self._scheduler_task: Optional[asyncio.Task] = None
        self._stats = {
            "total_requests": 0,
            "completed_requests": 0,
            "total_tokens_generated": 0,
            "start_time": time.time()
        }

    async def start(self):
        """Starts the background continuous batching loop."""
        if not self._running:
            self._running = True
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())
            logger.info("Continuous Batching Scheduler initialized.")

    async def stop(self):
        """Stops the scheduler and cancels in-flight batches."""
        self._running = False
        if self._scheduler_task:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass
        logger.info("Continuous Batching Scheduler halted.")

    async def submit(
        self,
        prompt_tokens: List[int],
        max_tokens: int = 256,
        priority: PriorityTier = PriorityTier.NORMAL,
        temperature: float = 0.7
    ) -> AsyncGenerator[int, None]:
        """
        Submits an inference request and returns an async generator yielding generated tokens.
        """
        if not self._running:
            await self.start()

        req_id = str(uuid.uuid4())
        now = time.time()
        req = InferenceRequest(
            request_id=req_id,
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            priority=priority,
            temperature=temperature,
            arrival_time=now
        )

        self._requests[req_id] = req
        self._stats["total_requests"] += 1
        await self._queue.put(QueuedItem(priority.value, now, req_id))

        try:
            while True:
                token = await req.output_queue.get()
                if token is None:
                    break
                yield token
        finally:
            self.cancel(req_id)

    def cancel(self, request_id: str):
        """Cancels an existing request and cleans up tracking references."""
        if request_id in self._requests:
            req = self._requests.pop(request_id)
            req.is_completed = True
        self._active_batch.pop(request_id, None)

    async def _scheduler_loop(self):
        """Main iteration-level execution loop."""
        while self._running:
            try:
                # 1. Admit new requests into the active batch up to capacity
                while len(self._active_batch) < self.max_batch_size and not self._queue.empty():
                    item = await self._queue.get()
                    req = self._requests.get(item.request_id)
                    if req and not req.is_completed:
                        self._active_batch[req.request_id] = req

                if not self._active_batch:
                    await asyncio.sleep(0.005)
                    continue

                active_list = list(self._active_batch.values())

                # 2. Execute parallel single-step model evaluation via thread executor
                loop = asyncio.get_running_loop()
                next_tokens = await loop.run_in_executor(
                    None,
                    self.step_forward_fn,
                    active_list
                )

                # 3. Distribute generated tokens and handle completion/eviction
                to_remove = []
                for req, token in zip(active_list, next_tokens):
                    if token is None or len(req.generated_tokens) >= req.max_tokens:
                        req.is_completed = True
                        await req.output_queue.put(None)
                        to_remove.append(req.request_id)
                        self._stats["completed_requests"] += 1
                    else:
                        req.generated_tokens.append(token)
                        self._stats["total_tokens_generated"] += 1
                        await req.output_queue.put(token)

                for req_id in to_remove:
                    self._active_batch.pop(req_id, None)
                    self._requests.pop(req_id, None)

                # Brief yield to allow event loop to deliver tokens to waiting consumers
                await asyncio.sleep(0.001)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in continuous batch scheduler step: {e}", exc_info=True)
                await asyncio.sleep(0.05)

    def _default_mock_forward(self, requests: List[InferenceRequest]) -> List[Optional[int]]:
        """Fallback mock generator for unit tests and local simulations."""
        import random
        results = []
        for req in requests:
            req.is_prefill_done = True
            # Simulate EOS with 5% chance after 20 tokens
            if len(req.generated_tokens) > 20 and random.random() < 0.05:
                results.append(None)
            else:
                last_tok = req.generated_tokens[-1] if req.generated_tokens else req.prompt_tokens[-1] if req.prompt_tokens else 50
                results.append(last_tok + 1)
        return results

    def get_telemetry(self) -> Dict[str, Any]:
        """Returns scheduler performance metrics."""
        elapsed = max(1.0, time.time() - self._stats["start_time"])
        return {
            "active_batch_size": len(self._active_batch),
            "queue_depth": self._queue.qsize(),
            "total_requests": self._stats["total_requests"],
            "completed_requests": self._stats["completed_requests"],
            "total_tokens_generated": self._stats["total_tokens_generated"],
            "throughput_tokens_per_sec": round(self._stats["total_tokens_generated"] / elapsed, 2)
        }
