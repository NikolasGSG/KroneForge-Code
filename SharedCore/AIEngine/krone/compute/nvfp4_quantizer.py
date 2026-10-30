"""NVIDIA Blackwell 5th-Generation Tensor Core NVFP4 Quantizer.

Implements NVFP4 micro-block quantization with 16 contiguous elements per block,
FP8 E4M3 micro-block scale factors, and per-tensor FP32 global scaling.
Provides zero-copy packing and deterministic, async non-blocking execution.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Sequence, Tuple


# Standard IEEE/NVIDIA FP4 E2M1 lookup table: [sign: 1, exp: 2, mant: 1]
# Indices 0..7 are positive magnitudes; indices 8..15 are negative counterparts
FP4_E2M1_TABLE: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

MICRO_BLOCK_SIZE: int = 16
FP4_MAX_MAGNITUDE: float = 6.0
FP8_E4M3_MAX: float = 448.0


@dataclass(frozen=True)
class Nvfp4QuantizedTensor:
    """Immutable container holding an NVFP4 quantized tensor."""

    packed_data: bytes
    block_scales: bytes  # FP8 E4M3 scale factor per 16 elements
    global_scale: float
    shape: Tuple[int, ...]
    num_elements: int
    sha256_checksum: str

    @property
    def compression_ratio_vs_fp16(self) -> float:
        """Calculates theoretical compression ratio compared to 16-bit float (2 bytes/elem)."""
        original_bytes = self.num_elements * 2
        quantized_bytes = len(self.packed_data) + len(self.block_scales) + 4
        if quantized_bytes == 0:
            return 1.0
        return original_bytes / quantized_bytes


class Nvfp4Quantizer:
    """Blackwell NVFP4 Quantizer and Dequantizer with threadpool offloading."""

    @staticmethod
    def float_to_fp8_e4m3(val: float) -> int:
        """Quantizes an f32 scalar into FP8 E4M3 byte (0..255)."""
        if math.isnan(val):
            return 0x7F
        sign = 0x80 if val < 0.0 else 0x00
        abs_v = abs(val)
        if abs_v == 0.0:
            return sign
        if abs_v >= FP8_E4M3_MAX:
            return sign | 0x7E

        # Compute exponent and mantissa
        unbiased_exp = int(math.floor(math.log2(abs_v)))
        biased_exp = unbiased_exp + 7

        if biased_exp <= 0:
            # Subnormal
            mant = int(round(abs_v / (2.0 ** -6) * 8.0))
            return sign | min(7, max(0, mant))
        if biased_exp >= 15:
            return sign | 0x7E

        # Normal
        norm_mant = (abs_v / (2.0 ** unbiased_exp)) - 1.0
        mant3 = int(round(norm_mant * 8.0))
        if mant3 >= 8:
            biased_exp += 1
            mant3 = 0
            if biased_exp >= 15:
                return sign | 0x7E

        return sign | ((biased_exp & 0x0F) << 3) | (mant3 & 0x07)

    @staticmethod
    def fp8_e4m3_to_float(byte_val: int) -> float:
        """Dequantizes an FP8 E4M3 byte into an f32 scalar."""
        sign = -1.0 if (byte_val & 0x80) != 0 else 1.0
        exp = (byte_val >> 3) & 0x0F
        mant = byte_val & 0x07

        if exp == 0x0F and mant == 0x07:
            return float("nan")
        if exp == 0:
            if mant == 0:
                return 0.0 * sign
            return sign * (mant / 8.0) * (2.0 ** -6)
        return sign * (1.0 + (mant / 8.0)) * (2.0 ** (exp - 7))

    @staticmethod
    def float_to_fp4_e2m1(val: float) -> int:
        """Encodes an f32 value into a 4-bit FP4 E2M1 nibble."""
        sign_bit = 0x08 if val < 0.0 else 0x00
        abs_v = abs(val)

        if abs_v < 0.25:
            idx = 0
        elif abs_v < 0.75:
            idx = 1
        elif abs_v < 1.25:
            idx = 2
        elif abs_v < 1.75:
            idx = 3
        elif abs_v < 2.5:
            idx = 4
        elif abs_v < 3.5:
            idx = 5
        elif abs_v < 5.0:
            idx = 6
        else:
            idx = 7

        return sign_bit | idx

    @staticmethod
    def fp4_e2m1_to_float(nibble: int) -> float:
        """Decodes a 4-bit FP4 E2M1 nibble into f32 scalar."""
        return FP4_E2M1_TABLE[nibble & 0x0F]

    @classmethod
    def quantize_sync(
        cls,
        data: Sequence[float],
        shape: Tuple[int, ...],
    ) -> Nvfp4QuantizedTensor:
        """Synchronously quantizes a contiguous float array into NVFP4 micro-blocks."""
        num_elements = len(data)
        if num_elements % MICRO_BLOCK_SIZE != 0:
            raise ValueError(
                f"Element count {num_elements} must be a multiple of {MICRO_BLOCK_SIZE}"
            )

        expected_elements = 1
        for dim in shape:
            expected_elements *= dim
        if expected_elements != num_elements:
            raise ValueError(
                f"Shape {shape} product {expected_elements} != length {num_elements}"
            )

        # 1. Determine global tensor scale
        max_abs = 0.0
        for x in data:
            ax = abs(x)
            if ax > max_abs:
                max_abs = ax

        global_scale = max_abs / (FP4_MAX_MAGNITUDE * FP8_E4M3_MAX) if max_abs > 0.0 else 1.0
        inv_global = 1.0 / global_scale if global_scale > 0.0 else 1.0

        num_blocks = num_elements // MICRO_BLOCK_SIZE
        packed_bytes = bytearray(num_elements // 2)
        block_scale_bytes = bytearray(num_blocks)

        for blk in range(num_blocks):
            blk_offset = blk * MICRO_BLOCK_SIZE
            blk_slice = data[blk_offset : blk_offset + MICRO_BLOCK_SIZE]

            # Find block maximum
            blk_max = 0.0
            for val in blk_slice:
                norm_val = abs(val * inv_global)
                if norm_val > blk_max:
                    blk_max = norm_val

            raw_scale = blk_max / FP4_MAX_MAGNITUDE if blk_max > 0.0 else 1.0
            fp8_scale = cls.float_to_fp8_e4m3(raw_scale)
            recon_scale = cls.fp8_e4m3_to_float(fp8_scale)
            effective_scale = recon_scale * global_scale
            inv_effective = 1.0 / effective_scale if effective_scale > 0.0 else 1.0

            block_scale_bytes[blk] = fp8_scale

            # Pack 16 elements into 8 bytes (2 elements per byte)
            byte_start = blk * (MICRO_BLOCK_SIZE // 2)
            for i in range(MICRO_BLOCK_SIZE // 2):
                v0 = blk_slice[2 * i] * inv_effective
                v1 = blk_slice[2 * i + 1] * inv_effective
                n0 = cls.float_to_fp4_e2m1(v0)
                n1 = cls.float_to_fp4_e2m1(v1)
                packed_bytes[byte_start + i] = (n1 << 4) | (n0 & 0x0F)

        packed_final = bytes(packed_bytes)
        scales_final = bytes(block_scale_bytes)
        checksum = hashlib.sha256(packed_final + scales_final).hexdigest()

        return Nvfp4QuantizedTensor(
            packed_data=packed_final,
            block_scales=scales_final,
            global_scale=global_scale,
            shape=shape,
            num_elements=num_elements,
            sha256_checksum=checksum,
        )

    @classmethod
    async def quantize_async(
        cls,
        data: Sequence[float],
        shape: Tuple[int, ...],
    ) -> Nvfp4QuantizedTensor:
        """Asynchronously quantizes floats into NVFP4 offloaded to thread pool."""
        return await asyncio.to_thread(cls.quantize_sync, data, shape)

    @classmethod
    def dequantize_sync(cls, tensor: Nvfp4QuantizedTensor) -> list[float]:
        """Synchronously dequantizes NVFP4 tensor back to f32 list."""
        num_elements = tensor.num_elements
        num_blocks = num_elements // MICRO_BLOCK_SIZE
        output: list[float] = [0.0] * num_elements

        for blk in range(num_blocks):
            fp8_scale = tensor.block_scales[blk]
            recon_scale = cls.fp8_e4m3_to_float(fp8_scale)
            effective_scale = recon_scale * tensor.global_scale

            blk_start = blk * MICRO_BLOCK_SIZE
            byte_start = blk * (MICRO_BLOCK_SIZE // 2)

            for i in range(MICRO_BLOCK_SIZE // 2):
                b = tensor.packed_data[byte_start + i]
                n0 = b & 0x0F
                n1 = (b >> 4) & 0x0F
                output[blk_start + 2 * i] = cls.fp4_e2m1_to_float(n0) * effective_scale
                output[blk_start + 2 * i + 1] = cls.fp4_e2m1_to_float(n1) * effective_scale

        return output

    @classmethod
    async def dequantize_async(cls, tensor: Nvfp4QuantizedTensor) -> list[float]:
        """Asynchronously dequantizes NVFP4 tensor on background worker thread."""
        return await asyncio.to_thread(cls.dequantize_sync, tensor)
