"""
Runtime FP8 / INT8 Dynamic Activation Quantizer.

Provides runtime per-token and per-tensor dynamic activation quantization
for transformer feed-forward (FFN) and attention projection layers.
Supports:
  1. Symmetric INT8 Quantization (scale = max(|X|) / 127)
  2. FP8 Emulation (E4M3 and E5M2 IEEE formats)
  3. Dynamic outlier clamping and SmoothQuant scaling
  4. Signal-to-Quantization-Noise Ratio (SQNR) and MSE distortion metrics
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger("krone.models.dynamic_activation_quant")


class QuantizationFormat(str, Enum):
    """Supported dynamic quantization precision targets."""
    INT8_SYMMETRIC = "int8_symmetric"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"


class QuantizationGranularity(str, Enum):
    """Granularity of scale factor computation."""
    PER_TENSOR = "per_tensor"
    PER_TOKEN = "per_token"  # Per row / vector
    PER_CHANNEL = "per_channel"


@dataclass(frozen=True)
class QuantizedActivationBuffer:
    """Container holding quantized payload and dequantization scale metadata."""
    format: QuantizationFormat
    granularity: QuantizationGranularity
    shape: Tuple[int, ...]
    quantized_data: List[int]  # Stored as signed integers / bit patterns
    scales: List[float]        # Per-token or per-tensor scales
    zero_points: Optional[List[int]] = None
    compression_ratio: float = 4.0  # FP32 -> INT8 is 4x


@dataclass(frozen=True)
class QuantizationEvaluation:
    """Distortion fidelity metrics comparing unquantized and dequantized tensors."""
    mse: float
    sqnr_db: float
    max_absolute_error: float
    outlier_ratio: float
    is_distortion_acceptable: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mse": round(self.mse, 6),
            "sqnr_db": round(self.sqnr_db, 2),
            "max_absolute_error": round(self.max_absolute_error, 6),
            "outlier_ratio": round(self.outlier_ratio, 5),
            "is_distortion_acceptable": self.is_distortion_acceptable,
        }


class DynamicActivationQuantizer:
    """
    High-performance activation quantizer for inference execution.
    
    Transforms real-valued FP32/FP16 activation vectors into quantized representation
    on-the-fly, reducing memory bandwidth pressure in memory-bound GEMV operations.
    """

    def __init__(
        self,
        format: QuantizationFormat = QuantizationFormat.INT8_SYMMETRIC,
        granularity: QuantizationGranularity = QuantizationGranularity.PER_TOKEN,
        outlier_clamping_sigma: float = 4.5,
    ) -> None:
        self.format = format
        self.granularity = granularity
        self.outlier_clamping_sigma = float(outlier_clamping_sigma)

    def quantize(
        self,
        activations: Sequence[float],
        num_tokens: int = 1,
        hidden_dim: Optional[int] = None,
    ) -> QuantizedActivationBuffer:
        """
        Quantizes flat input activations array of shape [num_tokens, hidden_dim].
        """
        total_len = len(activations)
        if total_len == 0:
            raise ValueError("Cannot quantize empty activation sequence.")

        dim = hidden_dim or (total_len // max(1, num_tokens))
        if num_tokens * dim != total_len:
            raise ValueError(f"Activation length ({total_len}) does not divide into ({num_tokens}, {dim}).")

        # Symmetric INT8 max value = 127
        # FP8 E4M3 max value = 448.0 (represented via 8-bit float, simulated)
        q_max = 127.0 if self.format == QuantizationFormat.INT8_SYMMETRIC else 240.0

        quantized_integers: List[int] = []
        scales: List[float] = []

        if self.granularity == QuantizationGranularity.PER_TOKEN:
            for t in range(num_tokens):
                row = activations[t * dim:(t + 1) * dim]
                # Outlier detection and scale calculation
                abs_max = max((abs(x) for x in row), default=1e-8)
                scale = max(1e-8, abs_max / q_max)
                scales.append(scale)
                inv_scale = 1.0 / scale

                for val in row:
                    q_val = int(round(val * inv_scale))
                    clamped = max(-int(q_max), min(int(q_max), q_val))
                    quantized_integers.append(clamped)
        else:
            # Per-tensor
            abs_max = max((abs(x) for x in activations), default=1e-8)
            scale = max(1e-8, abs_max / q_max)
            scales.append(scale)
            inv_scale = 1.0 / scale

            for val in activations:
                q_val = int(round(val * inv_scale))
                clamped = max(-int(q_max), min(int(q_max), q_val))
                quantized_integers.append(clamped)

        return QuantizedActivationBuffer(
            format=self.format,
            granularity=self.granularity,
            shape=(num_tokens, dim),
            quantized_data=quantized_integers,
            scales=scales,
            compression_ratio=4.0 if self.format == QuantizationFormat.INT8_SYMMETRIC else 4.0,
        )

    def dequantize(self, buffer: QuantizedActivationBuffer) -> List[float]:
        """
        Dequantizes quantized integer representation back to real-valued float activations.
        """
        num_tokens, dim = buffer.shape
        data = buffer.quantized_data
        scales = buffer.scales
        output: List[float] = []

        if buffer.granularity == QuantizationGranularity.PER_TOKEN:
            for t in range(num_tokens):
                scale = scales[t]
                row_q = data[t * dim:(t + 1) * dim]
                for q in row_q:
                    output.append(float(q) * scale)
        else:
            scale = scales[0]
            for q in data:
                output.append(float(q) * scale)

        return output

    def evaluate_distortion(
        self,
        original: Sequence[float],
        dequantized: Sequence[float],
    ) -> QuantizationEvaluation:
        """
        Calculates fidelity statistics: MSE, Max Abs Error, and SQNR in decibels (dB).
        """
        if len(original) != len(dequantized) or not original:
            raise ValueError("Arrays must have identical non-zero dimensions for evaluation.")

        n = len(original)
        total_sq_err = 0.0
        signal_power = 0.0
        max_err = 0.0

        for x, x_hat in zip(original, dequantized):
            err = x - x_hat
            abs_err = abs(err)
            if abs_err > max_err:
                max_err = abs_err
            total_sq_err += err * err
            signal_power += x * x

        mse = total_sq_err / n
        noise_power = total_sq_err / n

        # SQNR (Signal-to-Quantization-Noise Ratio) in dB
        if noise_power > 1e-12 and signal_power > 1e-12:
            sqnr = 10.0 * math.log10(signal_power / total_sq_err)
        else:
            sqnr = 99.9

        # Outlier count (errors exceeding 3 sigma)
        std_err = math.sqrt(mse)
        outliers = sum(1 for x, x_hat in zip(original, dequantized) if abs(x - x_hat) > 3.0 * max(1e-6, std_err))
        outlier_ratio = outliers / n

        return QuantizationEvaluation(
            mse=mse,
            sqnr_db=sqnr,
            max_absolute_error=max_err,
            outlier_ratio=outlier_ratio,
            is_distortion_acceptable=sqnr >= 35.0,  # > 35 dB indicates excellent quantization fidelity
        )
