"""Prefill-Decode (PD) Disaggregated Serving Global Scheduler for Mooncake.

Implements a serial two-stage global optimizer that solves the Prefill parallel
strategy and instance allocation subject to TTFT and VRAM constraints, followed by
Decode instance allocation under TPOT and KV cache memory bounds.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Final, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GpuDeviceProfile:
    """Hardware profile for a GPU type in the cluster."""

    vendor: str
    vram_bytes: int
    flop_rate_fp16: float  # TFLOP/s
    mem_bandwidth_gbps: float  # GB/s
    inter_node_bandwidth_gbps: float


@dataclass(frozen=True)
class SlaConstraints:
    """SLA latency constraints for disaggregated inference."""

    ttft_max_ms: float = 250.0  # Time-to-First-Token SLA
    tpot_max_ms: float = 35.0   # Time-per-Output-Token SLA
    max_queue_wait_ms: float = 100.0


@dataclass(frozen=True)
class PrefillAllocationResult:
    """Optimized configuration for the Prefill instance pool."""

    num_instances: int
    tensor_parallel_size: int
    pipeline_parallel_size: int
    vram_per_gpu_bytes: int
    estimated_ttft_ms: float
    is_feasible: bool


@dataclass(frozen=True)
class DecodeAllocationResult:
    """Optimized configuration for the Decode instance pool."""

    num_instances: int
    tensor_parallel_size: int
    kv_cache_capacity_tokens: int
    estimated_tpot_ms: float
    is_feasible: bool


@dataclass(frozen=True)
class GlobalClusterSchedule:
    """Global cluster partition between Prefill and Decode pools."""

    prefill: PrefillAllocationResult
    decode: DecodeAllocationResult
    total_gpus_allocated: int
    system_throughput_qps: float


class PdDisaggScheduler:
    """Serial two-stage optimizer allocating GPUs between Prefill and Decode."""

    def __init__(
        self,
        gpu_profile: Optional[GpuDeviceProfile] = None,
        sla: Optional[SlaConstraints] = None,
    ) -> None:
        self.gpu: Final[GpuDeviceProfile] = gpu_profile or GpuDeviceProfile(
            vendor="NVIDIA H100",
            vram_bytes=80 * 1024 * 1024 * 1024,  # 80 GiB
            flop_rate_fp16=989.0,                # 989 TFLOPS
            mem_bandwidth_gbps=3350.0,
            inter_node_bandwidth_gbps=400.0,
        )
        self.sla: Final[SlaConstraints] = sla or SlaConstraints()

    async def solve_optimal_schedule(
        self,
        model_weights_bytes: int,
        arrival_rate_qps: float,
        avg_prompt_tokens: int,
        avg_decode_tokens: int,
        total_available_gpus: int,
    ) -> GlobalClusterSchedule:
        """Asynchronously solves the two-stage Prefill-then-Decode global allocation."""
        return await asyncio.to_thread(
            self._solve_sync,
            model_weights_bytes,
            arrival_rate_qps,
            avg_prompt_tokens,
            avg_decode_tokens,
            total_available_gpus,
        )

    def _solve_sync(
        self,
        model_weights_bytes: int,
        arrival_rate_qps: float,
        avg_prompt_tokens: int,
        avg_decode_tokens: int,
        total_available_gpus: int,
    ) -> GlobalClusterSchedule:
        # Stage 1: Solve Prefill Allocation
        prefill_result = self._optimize_prefill(
            model_weights_bytes=model_weights_bytes,
            arrival_rate=arrival_rate_qps,
            prompt_tokens=avg_prompt_tokens,
            max_gpus=total_available_gpus,
        )

        gpus_for_prefill = (
            prefill_result.num_instances
            * prefill_result.tensor_parallel_size
            * prefill_result.pipeline_parallel_size
        )
        remaining_gpus = max(0, total_available_gpus - gpus_for_prefill)

        # Stage 2: Solve Decode Allocation on Remaining GPUs
        decode_result = self._optimize_decode(
            model_weights_bytes=model_weights_bytes,
            arrival_rate=arrival_rate_qps,
            decode_tokens=avg_decode_tokens,
            available_gpus=remaining_gpus,
        )

        total_gpus = gpus_for_prefill + (
            decode_result.num_instances * decode_result.tensor_parallel_size
        )

        # Theoretical system throughput bounded by arrival rate and feasibility
        throughput = (
            arrival_rate_qps
            if (prefill_result.is_feasible and decode_result.is_feasible)
            else 0.0
        )

        return GlobalClusterSchedule(
            prefill=prefill_result,
            decode=decode_result,
            total_gpus_allocated=total_gpus,
            system_throughput_qps=throughput,
        )

    def _optimize_prefill(
        self,
        model_weights_bytes: int,
        arrival_rate: float,
        prompt_tokens: int,
        max_gpus: int,
    ) -> PrefillAllocationResult:
        """Solves m_p = m_{p,weight} + m_{p,act} <= M_p and l_p <= L_ttft."""
        best_instances = 1
        best_tp = 1
        best_pp = 1
        best_vram = self.gpu.vram_bytes
        best_ttft = float("inf")
        feasible = False

        # Search TP in {1, 2, 4, 8}
        for tp in [1, 2, 4, 8]:
            if tp > max_gpus:
                continue

            weight_per_gpu = model_weights_bytes // tp
            # Activation memory ~ 2 * tokens * d_model / TP
            act_per_gpu = int((2.0 * prompt_tokens * 4096 * 2) / tp)
            total_mem = weight_per_gpu + act_per_gpu

            if total_mem > self.gpu.vram_bytes:
                continue

            # Estimate TTFT: compute time + communication overhead
            # Compute time: 2 * FLOPs / (TP * FLOP_RATE)
            flops = 2.0 * float(prompt_tokens) * (model_weights_bytes / 2.0)
            compute_time_s = flops / (tp * self.gpu.flop_rate_fp16 * 1e12)
            comm_time_s = (float(prompt_tokens * 4096 * 2) / (self.gpu.inter_node_bandwidth_gbps * 1e9)) if tp > 1 else 0.0
            ttft_ms = (compute_time_s + comm_time_s) * 1000.0

            if ttft_ms <= self.sla.ttft_max_ms:
                # Estimate needed instances to sustain arrival rate
                capacity_per_instance = 1000.0 / max(ttft_ms, 1.0)
                needed_instances = max(1, math.ceil(arrival_rate / max(capacity_per_instance, 0.1)))

                if needed_instances * tp <= max_gpus:
                    best_instances = needed_instances
                    best_tp = tp
                    best_vram = total_mem
                    best_ttft = ttft_ms
                    feasible = True
                    break

        return PrefillAllocationResult(
            num_instances=best_instances,
            tensor_parallel_size=best_tp,
            pipeline_parallel_size=best_pp,
            vram_per_gpu_bytes=best_vram,
            estimated_ttft_ms=best_ttft,
            is_feasible=feasible,
        )

    def _optimize_decode(
        self,
        model_weights_bytes: int,
        arrival_rate: float,
        decode_tokens: int,
        available_gpus: int,
    ) -> DecodeAllocationResult:
        """Solves Decode instance allocation under TPOT and VRAM constraints."""
        best_instances = 1
        best_tp = 1
        best_tpot = float("inf")
        best_kv_cap = 0
        feasible = False

        for tp in [1, 2, 4, 8]:
            if tp > available_gpus or tp == 0:
                continue

            weight_per_gpu = model_weights_bytes // tp
            if weight_per_gpu >= self.gpu.vram_bytes:
                continue

            vram_for_kv = self.gpu.vram_bytes - weight_per_gpu
            # Memory per token KV ~ 2 * num_layers * kv_heads * head_dim * 2 bytes
            bytes_per_token = (2 * 32 * 8 * 128 * 2) // tp
            kv_tokens_capacity = vram_for_kv // max(bytes_per_token, 1)

            # TPOT memory-bound bandwidth model: 2 * weights / Bandwidth
            tpot_s = (2.0 * float(model_weights_bytes)) / (tp * self.gpu.mem_bandwidth_gbps * 1e9)
            tpot_ms = tpot_s * 1000.0

            if tpot_ms <= self.sla.tpot_max_ms:
                instances = available_gpus // tp
                if instances >= 1:
                    best_instances = instances
                    best_tp = tp
                    best_tpot = tpot_ms
                    best_kv_cap = kv_tokens_capacity
                    feasible = True
                    break

        return DecodeAllocationResult(
            num_instances=best_instances,
            tensor_parallel_size=best_tp,
            kv_cache_capacity_tokens=best_kv_cap,
            estimated_tpot_ms=best_tpot,
            is_feasible=feasible,
        )
