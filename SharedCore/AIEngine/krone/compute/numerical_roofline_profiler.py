"""Numerical Roofline Model and FLOPS/Memory-Bandwidth Profiler.

Profiles neural operations against theoretical hardware ceilings of NVIDIA Hopper
(H100, H200) and Blackwell (B200, GB200) GPU architectures.
Determines memory-bound vs. compute-bound operational regimes and quantifies
attainable speedups when transitioning between FP16, FP8, and NVFP4.
"""

from __future__ import annotations

import asyncio
import enum
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


class OperationalRegime(str, enum.Enum):
    """Execution classification in the Roofline Model."""

    MEMORY_BOUND = "MEMORY_BOUND"
    COMPUTE_BOUND = "COMPUTE_BOUND"


@dataclass(frozen=True)
class HardwareRooflineCeilings:
    """Hardware roofline specifications for an accelerator target."""

    device_name: str
    memory_bandwidth_tb_per_sec: float
    peak_fp16_tflops: float
    peak_fp8_tflops: float
    peak_nvfp4_tflops: Optional[float] = None

    @property
    def ridge_point_fp16(self) -> float:
        """Arithmetic intensity boundary (FLOPs/byte) where compute matches bandwidth."""
        return (self.peak_fp16_tflops * 1e12) / (self.memory_bandwidth_tb_per_sec * 1e12)

    @property
    def ridge_point_fp8(self) -> float:
        """Arithmetic intensity boundary for FP8 tensor cores."""
        return (self.peak_fp8_tflops * 1e12) / (self.memory_bandwidth_tb_per_sec * 1e12)

    @property
    def ridge_point_nvfp4(self) -> Optional[float]:
        """Arithmetic intensity boundary for Blackwell NVFP4 5th-gen tensor cores."""
        if self.peak_nvfp4_tflops is None:
            return None
        return (self.peak_nvfp4_tflops * 1e12) / (self.memory_bandwidth_tb_per_sec * 1e12)


# Known accelerator profiles
NVIDIA_H100_SXM: HardwareRooflineCeilings = HardwareRooflineCeilings(
    device_name="NVIDIA H100 SXM 80GB (Hopper)",
    memory_bandwidth_tb_per_sec=3.35,
    peak_fp16_tflops=989.0,
    peak_fp8_tflops=1979.0,
    peak_nvfp4_tflops=None,
)

NVIDIA_H200_SXM: HardwareRooflineCeilings = HardwareRooflineCeilings(
    device_name="NVIDIA H200 SXM 141GB (Hopper)",
    memory_bandwidth_tb_per_sec=4.80,
    peak_fp16_tflops=989.0,
    peak_fp8_tflops=1979.0,
    peak_nvfp4_tflops=None,
)

NVIDIA_B200_SXM: HardwareRooflineCeilings = HardwareRooflineCeilings(
    device_name="NVIDIA B200 SXM 192GB (Blackwell)",
    memory_bandwidth_tb_per_sec=8.00,
    peak_fp16_tflops=2250.0,
    peak_fp8_tflops=4500.0,
    peak_nvfp4_tflops=9000.0,
)


@dataclass(frozen=True)
class RooflineAnalysisResult:
    """Detailed operational analysis of an algorithm on target hardware."""

    kernel_name: str
    target_hardware: str
    precision: str
    total_flops: float
    total_memory_traffic_bytes: int
    arithmetic_intensity_flops_per_byte: float
    regime: OperationalRegime
    attainable_performance_tflops: float
    efficiency_percentage: float
    recommendation: str


class NumericalRooflineProfiler:
    """Profiles operational intensity and computes attainable bounds."""

    def __init__(
        self,
        hardware: HardwareRooflineCeilings = NVIDIA_B200_SXM,
    ) -> None:
        self.hardware = hardware

    def analyze_kernel(
        self,
        kernel_name: str,
        total_flops: float,
        total_bytes: int,
        precision: str = "FP16",
    ) -> RooflineAnalysisResult:
        """Evaluates a kernel against target hardware rooflines."""
        if total_bytes <= 0:
            intensity = 0.0
        else:
            intensity = total_flops / float(total_bytes)

        # Select peak compute ceiling based on precision
        upper_prec = precision.upper()
        if "FP4" in upper_prec or "NVFP4" in upper_prec:
            peak_tflops = (
                self.hardware.peak_nvfp4_tflops
                if self.hardware.peak_nvfp4_tflops is not None
                else self.hardware.peak_fp8_tflops
            )
        elif "FP8" in upper_prec:
            peak_tflops = self.hardware.peak_fp8_tflops
        else:
            peak_tflops = self.hardware.peak_fp16_tflops

        bandwidth_limit_tflops = (intensity * (self.hardware.memory_bandwidth_tb_per_sec * 1e12)) / 1e12
        attainable_tflops = min(peak_tflops, bandwidth_limit_tflops)

        regime = (
            OperationalRegime.MEMORY_BOUND
            if bandwidth_limit_tflops < peak_tflops
            else OperationalRegime.COMPUTE_BOUND
        )

        efficiency = (attainable_tflops / peak_tflops) * 100.0 if peak_tflops > 0.0 else 0.0

        # Generate recommendation
        if regime == OperationalRegime.MEMORY_BOUND:
            if upper_prec == "FP16":
                rec = (
                    "Kernel is memory bandwidth bound. Demoting weights/KV-cache to FP8 or NVFP4 "
                    "will reduce memory traffic and yield up to 2x-4x speedup."
                )
            elif upper_prec == "FP8":
                rec = (
                    "Kernel is memory bandwidth bound. Transitioning to Blackwell NVFP4 micro-blocks "
                    "will reduce memory traffic by an additional 44%."
                )
            else:
                rec = (
                    "Kernel is memory bound even in NVFP4. Consider kernel fusion or increasing batch/context size."
                )
        else:
            rec = (
                f"Kernel is compute bound operating at {attainable_tflops:.1f} TFLOPS. "
                "Utilize TMA asynchronous multi-stage pipelines and WGMMA instructions to saturate tensor cores."
            )

        return RooflineAnalysisResult(
            kernel_name=kernel_name,
            target_hardware=self.hardware.device_name,
            precision=precision,
            total_flops=total_flops,
            total_memory_traffic_bytes=total_bytes,
            arithmetic_intensity_flops_per_byte=intensity,
            regime=regime,
            attainable_performance_tflops=attainable_tflops,
            efficiency_percentage=efficiency,
            recommendation=rec,
        )

    async def analyze_kernel_async(
        self,
        kernel_name: str,
        total_flops: float,
        total_bytes: int,
        precision: str = "FP16",
    ) -> RooflineAnalysisResult:
        """Asynchronously profiles a kernel offloaded to background thread."""
        return await asyncio.to_thread(
            self.analyze_kernel, kernel_name, total_flops, total_bytes, precision
        )
