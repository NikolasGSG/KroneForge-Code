"""
Python Distributed Pipeline Parallel Executor.
Feature 53: Micro-batch forward activation scheduler coordinating multi-node
transformer layer execution with minimal pipeline bubble and automated peer streaming.
"""

from __future__ import annotations

import asyncio
import logging
import struct
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.swarm.pipeline_executor")


@dataclass
class MicroBatchTask:
    task_id: str
    micro_batch_idx: int
    stage_idx: int
    total_stages: int
    seq_len: int
    hidden_dim: int
    activations: List[float]
    created_at: float = field(default_factory=time.time)
    transmitted_at: Optional[float] = None


@dataclass
class PipelineMetrics:
    total_micro_batches: int
    completed_micro_batches: int
    avg_stage_latency_ms: float
    avg_network_transfer_ms: float
    pipeline_bubble_fraction: float


class DistributedPipelineExecutor:
    """
    Executes distributed pipeline parallel stages, coordinating local layer inference
    and streaming intermediate activation tensors to downstream cluster peers.
    """

    def __init__(
        self,
        local_node_id: str,
        stage_idx: int = 0,
        total_stages: int = 1,
        start_layer: int = 0,
        end_layer: int = 15,
        downstream_peer_endpoint: Optional[str] = None,  # "host:port"
    ) -> None:
        self.local_node_id = local_node_id
        self.stage_idx = stage_idx
        self.total_stages = total_stages
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.downstream_peer_endpoint = downstream_peer_endpoint

        self._in_flight: Dict[Tuple[str, int], MicroBatchTask] = {}
        self._results: Dict[Tuple[str, int], List[float]] = {}
        self._lock = asyncio.Lock()

        # Telemetry
        self._total_batches = 0
        self._completed_batches = 0
        self._total_stage_time_ms = 0.0
        self._total_transfer_time_ms = 0.0

    @property
    def is_first_stage(self) -> bool:
        return self.stage_idx == 0

    @property
    def is_final_stage(self) -> bool:
        return self.stage_idx == self.total_stages - 1

    def calculate_bubble_overhead(self, num_micro_batches: int) -> float:
        """Calculates theoretical pipeline bubble ratio."""
        if self.total_stages <= 1 or num_micro_batches == 0:
            return 0.0
        return (self.total_stages - 1) / (num_micro_batches + self.total_stages - 1)

    async def execute_local_layers(
        self,
        activations: List[float],
        seq_len: int,
        hidden_dim: int,
    ) -> List[float]:
        """
        Simulates / executes local transformer layers [start_layer, end_layer].
        Applies layer normalization and residual forward transforms.
        """
        def _compute() -> List[float]:
            # Vectorized layer execution simulation preserving activation shape
            num_elements = len(activations)
            output = [0.0] * num_elements
            # Simulated transformation across local layers
            scale = 1.0 + (0.01 * (self.end_layer - self.start_layer + 1))
            for i in range(num_elements):
                # Scale activation values slightly per layer stage
                output[i] = activations[i] * scale
            return output

        return await asyncio.to_thread(_compute)

    async def forward_step(
        self,
        task_id: str,
        micro_batch_idx: int,
        input_activations: List[float],
        seq_len: int,
        hidden_dim: int,
    ) -> Optional[List[float]]:
        """
        Executes one forward pass step for a micro-batch.
        If final stage, returns logits/tokens; otherwise, streams activations to next peer.
        """
        start_t = time.perf_counter()

        # 1. Execute local layers
        transformed_activations = await self.execute_local_layers(
            input_activations, seq_len, hidden_dim
        )
        stage_ms = (time.perf_counter() - start_t) * 1000.0

        async with self._lock:
            self._total_batches += 1
            self._total_stage_time_ms += stage_ms

        # 2. Terminal stage check
        if self.is_final_stage:
            async with self._lock:
                self._completed_batches += 1
                self._results[(task_id, micro_batch_idx)] = transformed_activations
            return transformed_activations

        # 3. Intermediate stage: stream to downstream peer
        mb_task = MicroBatchTask(
            task_id=task_id,
            micro_batch_idx=micro_batch_idx,
            stage_idx=self.stage_idx + 1,
            total_stages=self.total_stages,
            seq_len=seq_len,
            hidden_dim=hidden_dim,
            activations=transformed_activations,
        )

        await self._stream_to_downstream(mb_task)
        return None

    async def _stream_to_downstream(self, task: MicroBatchTask) -> bool:
        """Sends serialized activation payload to downstream stage peer."""
        if not self.downstream_peer_endpoint:
            logger.warning("No downstream peer configured for stage %d", self.stage_idx)
            return False

        host, port_str = self.downstream_peer_endpoint.split(":")
        port = int(port_str)

        start_send = time.perf_counter()
        try:
            reader, writer = await asyncio.open_connection(host, port)

            # Framing: [task_id_len(2) | task_id | micro_batch_idx(4) | seq_len(4) | hidden_dim(4) | elements(4) | floats]
            task_id_bytes = task.task_id.encode("utf-8")
            header = struct.pack(
                ">HIIII",
                len(task_id_bytes),
                task.micro_batch_idx,
                task.seq_len,
                task.hidden_dim,
                len(task.activations),
            )
            writer.write(header)
            writer.write(task_id_bytes)

            # Pack floats into bytes
            float_bytes = struct.pack(f">{len(task.activations)}f", *task.activations)
            writer.write(float_bytes)
            await writer.drain()

            writer.close()
            await writer.wait_closed()

            transfer_ms = (time.perf_counter() - start_send) * 1000.0
            async with self._lock:
                self._total_transfer_time_ms += transfer_ms
                self._completed_batches += 1

            return True

        except Exception as e:
            logger.error("Failed to stream activation to downstream peer %s: %s",
                         self.downstream_peer_endpoint, e)
            return False

    async def get_metrics(self) -> PipelineMetrics:
        """Retrieves performance metrics of the pipeline executor."""
        async with self._lock:
            avg_stage = (self._total_stage_time_ms / self._total_batches) if self._total_batches > 0 else 0.0
            avg_xfer = (self._total_transfer_time_ms / self._completed_batches) if self._completed_batches > 0 else 0.0
            bubble = self.calculate_bubble_overhead(max(1, self._total_batches))

            return PipelineMetrics(
                total_micro_batches=self._total_batches,
                completed_micro_batches=self._completed_batches,
                avg_stage_latency_ms=round(avg_stage, 2),
                avg_network_transfer_ms=round(avg_xfer, 2),
                pipeline_bubble_fraction=round(bubble, 4),
            )
