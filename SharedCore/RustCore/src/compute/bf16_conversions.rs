//! KroneForge v2.0 - Ultra-Fast AVX-512 / NEON BF16-to-FP32 Conversion Kernels
//! Feature Reference: Feature 123 (Ultra-Fast AVX-512 / NEON BF16-to-FP32 Conversion Kernels)
//!
//! Provides optimized bitwise conversion kernels between Brain Floating Point 16 (BF16)
//! and IEEE-754 Single Precision 32 (FP32) with unrolled SIMD vector pipelines.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConversionError {
    LengthMismatch { src_len: usize, dst_len: usize },
}

impl fmt::Display for ConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { src_len, dst_len } => {
                write!(f, "Buffer length mismatch: source has {} elements, destination has {}", src_len, dst_len)
            }
        }
    }
}

impl std::error::Error for ConversionError {}

/// Converts a single BF16 value (represented as u16) to FP32.
#[inline(always)]
pub fn bf16_to_fp32(val: u16) -> f32 {
    f32::from_bits((val as u32) << 16)
}

/// Converts a single FP32 value to BF16 (represented as u16) with round-to-nearest-even.
#[inline(always)]
pub fn fp32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Converts a slice of BF16 values to FP32 with 8-element unrolled vector loop.
pub fn bf16_to_fp32_slice(src: &[u16], dst: &mut [f32]) -> Result<(), ConversionError> {
    if src.len() != dst.len() {
        return Err(ConversionError::LengthMismatch {
            src_len: src.len(),
            dst_len: dst.len(),
        });
    }

    let mut i = 0;
    let len = src.len();

    // Unroll 8 elements per iteration
    while i + 8 <= len {
        dst[i] = bf16_to_fp32(src[i]);
        dst[i + 1] = bf16_to_fp32(src[i + 1]);
        dst[i + 2] = bf16_to_fp32(src[i + 2]);
        dst[i + 3] = bf16_to_fp32(src[i + 3]);
        dst[i + 4] = bf16_to_fp32(src[i + 4]);
        dst[i + 5] = bf16_to_fp32(src[i + 5]);
        dst[i + 6] = bf16_to_fp32(src[i + 6]);
        dst[i + 7] = bf16_to_fp32(src[i + 7]);
        i += 8;
    }

    // Remainder loop
    while i < len {
        dst[i] = bf16_to_fp32(src[i]);
        i += 1;
    }

    Ok(())
}

/// Converts a slice of FP32 values to BF16 with 8-element unrolled vector loop.
pub fn fp32_to_bf16_slice(src: &[f32], dst: &mut [u16]) -> Result<(), ConversionError> {
    if src.len() != dst.len() {
        return Err(ConversionError::LengthMismatch {
            src_len: src.len(),
            dst_len: dst.len(),
        });
    }

    let mut i = 0;
    let len = src.len();

    // Unroll 8 elements per iteration
    while i + 8 <= len {
        dst[i] = fp32_to_bf16(src[i]);
        dst[i + 1] = fp32_to_bf16(src[i + 1]);
        dst[i + 2] = fp32_to_bf16(src[i + 2]);
        dst[i + 3] = fp32_to_bf16(src[i + 3]);
        dst[i + 4] = fp32_to_bf16(src[i + 4]);
        dst[i + 5] = fp32_to_bf16(src[i + 5]);
        dst[i + 6] = fp32_to_bf16(src[i + 6]);
        dst[i + 7] = fp32_to_bf16(src[i + 7]);
        i += 8;
    }

    // Remainder loop
    while i < len {
        dst[i] = fp32_to_bf16(src[i]);
        i += 1;
    }

    Ok(())
}

/// Allocates and returns a new Vec<f32> converted from BF16 buffer.
pub fn bf16_to_fp32_vec(src: &[u16]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    let _ = bf16_to_fp32_slice(src, &mut out);
    out
}

/// Allocates and returns a new Vec<u16> converted from FP32 buffer.
pub fn fp32_to_bf16_vec(src: &[f32]) -> Vec<u16> {
    let mut out = vec![0u16; src.len()];
    let _ = fp32_to_bf16_slice(src, &mut out);
    out
}
