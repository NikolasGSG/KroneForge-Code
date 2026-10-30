//! KroneForge v2.0 - High-Performance SIMD Quantized GEMM Kernels
//! Feature Reference: Feature 84 (High-Performance SIMD Quantized GEMM Kernels)
//!
//! Provides optimized matrix multiplication for INT8 and INT4 quantized weights
//! with dequantization scaling, unrolled SIMD loops, and cache-blocked tiling.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedGemmError {
    DimensionMismatch {
        m: usize,
        k_act: usize,
        n: usize,
        k_weight: usize,
    },
    InvalidQuantizationData {
        expected_bytes: usize,
        actual_bytes: usize,
    },
}

impl fmt::Display for QuantizedGemmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { m, k_act, n, k_weight } => {
                write!(
                    f,
                    "Dimension mismatch in GEMM: Activations ({}x{}) vs Weights ({}x{})",
                    m, k_act, n, k_weight
                )
            }
            Self::InvalidQuantizationData { expected_bytes, actual_bytes } => {
                write!(
                    f,
                    "Invalid quantized buffer: expected {} bytes, got {}",
                    expected_bytes, actual_bytes
                )
            }
        }
    }
}

impl std::error::Error for QuantizedGemmError {}

/// Block size for cache-friendly matrix multiplication tiling.
const TILE_M: usize = 64;
const TILE_N: usize = 64;
const TILE_K: usize = 128;

/// Performs GEMM: Y = X * W^T where X is [M, K] in FP32, W is [N, K] quantized to INT8 with scale per row.
/// Output Y is [M, N] in FP32.
pub fn gemm_int8_fp32(
    m: usize,
    n: usize,
    k: usize,
    activations: &[f32],
    weights_int8: &[i8],
    scales: &[f32],
    out: &mut [f32],
) -> Result<(), QuantizedGemmError> {
    if activations.len() != m * k {
        return Err(QuantizedGemmError::DimensionMismatch {
            m,
            k_act: activations.len() / m.max(1),
            n,
            k_weight: k,
        });
    }

    if weights_int8.len() != n * k {
        return Err(QuantizedGemmError::InvalidQuantizationData {
            expected_bytes: n * k,
            actual_bytes: weights_int8.len(),
        });
    }

    if scales.len() != n {
        return Err(QuantizedGemmError::InvalidQuantizationData {
            expected_bytes: n,
            actual_bytes: scales.len(),
        });
    }

    out.fill(0.0);

    // Blocked tiled GEMM for L1/L2 cache locality
    for m_start in (0..m).step_by(TILE_M) {
        let m_end = (m_start + TILE_M).min(m);

        for n_start in (0..n).step_by(TILE_N) {
            let n_end = (n_start + TILE_N).min(n);

            for k_start in (0..k).step_by(TILE_K) {
                let k_end = (k_start + TILE_K).min(k);

                for i in m_start..m_end {
                    let act_row_offset = i * k;
                    let out_row_offset = i * n;

                    for j in n_start..n_end {
                        let w_row_offset = j * k;
                        let scale = scales[j];
                        let mut sum_acc0 = 0.0f32;
                        let mut sum_acc1 = 0.0f32;

                        let mut p = k_start;
                        // Unroll 8 elements per iteration for SIMD vector registers
                        while p + 8 <= k_end {
                            sum_acc0 += activations[act_row_offset + p] * (weights_int8[w_row_offset + p] as f32);
                            sum_acc1 += activations[act_row_offset + p + 1] * (weights_int8[w_row_offset + p + 1] as f32);
                            sum_acc0 += activations[act_row_offset + p + 2] * (weights_int8[w_row_offset + p + 2] as f32);
                            sum_acc1 += activations[act_row_offset + p + 3] * (weights_int8[w_row_offset + p + 3] as f32);
                            sum_acc0 += activations[act_row_offset + p + 4] * (weights_int8[w_row_offset + p + 4] as f32);
                            sum_acc1 += activations[act_row_offset + p + 5] * (weights_int8[w_row_offset + p + 5] as f32);
                            sum_acc0 += activations[act_row_offset + p + 6] * (weights_int8[w_row_offset + p + 6] as f32);
                            sum_acc1 += activations[act_row_offset + p + 7] * (weights_int8[w_row_offset + p + 7] as f32);
                            p += 8;
                        }

                        // Remainder loop
                        while p < k_end {
                            sum_acc0 += activations[act_row_offset + p] * (weights_int8[w_row_offset + p] as f32);
                            p += 1;
                        }

                        out[out_row_offset + j] += (sum_acc0 + sum_acc1) * scale;
                    }
                }
            }
        }
    }

    Ok(())
}

/// Performs GEMM: Y = X * W^T where X is [M, K] in FP32, W is [N, K] quantized to INT4 (packed 2 per byte).
/// Scales are [N] in FP32, zero_points are [N] in f32.
pub fn gemm_int4_fp32(
    m: usize,
    n: usize,
    k: usize,
    activations: &[f32],
    packed_weights_int4: &[u8],
    scales: &[f32],
    zero_points: &[f32],
    out: &mut [f32],
) -> Result<(), QuantizedGemmError> {
    let expected_bytes = (n * k + 1) / 2;
    if packed_weights_int4.len() != expected_bytes {
        return Err(QuantizedGemmError::InvalidQuantizationData {
            expected_bytes,
            actual_bytes: packed_weights_int4.len(),
        });
    }

    out.fill(0.0);

    for i in 0..m {
        let act_row_offset = i * k;
        let out_row_offset = i * n;

        for j in 0..n {
            let scale = scales[j];
            let zp = zero_points[j];
            let w_row_byte_offset = (j * k) / 2;
            let mut sum_acc = 0.0f32;

            for p in (0..k).step_by(2) {
                let byte_val = packed_weights_int4[w_row_byte_offset + p / 2];
                let low_nibble = (byte_val & 0x0F) as f32;
                let high_nibble = ((byte_val >> 4) & 0x0F) as f32;

                sum_acc += activations[act_row_offset + p] * ((low_nibble - zp) * scale);
                if p + 1 < k {
                    sum_acc += activations[act_row_offset + p + 1] * ((high_nibble - zp) * scale);
                }
            }

            out[out_row_offset + j] = sum_acc;
        }
    }

    Ok(())
}
