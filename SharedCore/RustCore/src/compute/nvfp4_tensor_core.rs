//! NVIDIA Blackwell 5th-Generation Tensor Core NVFP4 Implementation for KroneForge v3.0.
//!
//! Implements NVIDIA's NVFP4 micro-block floating point tensor arithmetic:
//! - 16 contiguous elements grouped into a micro-block in FP4 E2M1 representation.
//! - Micro-block scaling factor: FP8 E4M3 per 16-element block.
//! - Global tensor scaling factor: FP32 scalar.
//! - 4-bit packing (2 elements per byte, 8 bytes per micro-block).
//! - Micro-block GEMM tensor core emulation with accelerated lookup decoding.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors during NVFP4 tensor operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum Nvfp4Error {
    #[error("Tensor element count {0} is not a multiple of 16 (micro-block size)")]
    InvalidBlockAlignment(usize),

    #[error("Shape dimension mismatch: total elements {total} does not match shape {shape:?}")]
    ShapeMismatch {
        total: usize,
        shape: Vec<usize>,
    },

    #[error("GEMM matrix dimension mismatch: A is {m}x{k}, B is {k_b}x{n}")]
    GemmDimensionMismatch {
        m: usize,
        k: usize,
        k_b: usize,
        n: usize,
    },

    #[error("Buffer length mismatch in NVFP4 container: expected {expected}, actual {actual}")]
    BufferMismatch {
        expected: usize,
        actual: usize,
    },
}

/// Constant lookup table for FP4 E2M1 to f32 mapping (16 entries: 8 positive, 8 negative).
/// E2M1 format: [sign: 1 bit, exp: 2 bits, mant: 1 bit]
/// Magnitude values:
/// 000 -> 0.0
/// 001 -> 0.5 (subnormal)
/// 010 -> 1.0
/// 011 -> 1.5
/// 100 -> 2.0
/// 101 -> 3.0
/// 110 -> 4.0
/// 111 -> 6.0
const FP4_E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,   // Sign = 0 (positive)
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, // Sign = 1 (negative)
];

pub const MICRO_BLOCK_SIZE: usize = 16;
pub const FP4_MAX_VALUE: f32 = 6.0;

/// Encodes an f32 scalar into a 4-bit FP4 E2M1 nibble (0..15).
#[inline]
pub fn float_to_fp4_e2m1(val: f32) -> u8 {
    let sign_bit = if val.is_sign_negative() { 0x08u8 } else { 0x00u8 };
    let abs_val = val.abs();

    // Quantize to nearest standard E2M1 point
    let mag_idx = if abs_val < 0.25 {
        0
    } else if abs_val < 0.75 {
        1
    } else if abs_val < 1.25 {
        2
    } else if abs_val < 1.75 {
        3
    } else if abs_val < 2.5 {
        4
    } else if abs_val < 3.5 {
        5
    } else if abs_val < 5.0 {
        6
    } else {
        7
    };

    sign_bit | mag_idx
}

/// Decodes a 4-bit FP4 E2M1 nibble into f32 scalar using the hardware lookup table.
#[inline]
pub fn fp4_e2m1_to_float(nibble: u8) -> f32 {
    let idx = (nibble & 0x0F) as usize;
    FP4_E2M1_TABLE[idx]
}

/// Container for Blackwell NVFP4 quantized tensor data.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Nvfp4Tensor {
    /// 4-bit packed nibbles: 2 elements per byte (low nibble = elem 2i, high nibble = elem 2i+1).
    pub packed_data: Vec<u8>,
    /// Micro-block scaling factors (FP8 E4M3 encoded, 1 byte per 16 elements).
    pub block_scales_fp8: Vec<u8>,
    /// Unpacked f32 block scales for fast CPU dispatch (1 per 16 elements).
    pub block_scales_f32: Vec<f32>,
    /// Global per-tensor FP32 scalar factor.
    pub global_scale: f32,
    /// Total element count.
    pub element_count: usize,
    /// Tensor shape descriptor.
    pub shape: Vec<usize>,
}

impl Nvfp4Tensor {
    /// Quantizes an f32 tensor into NVFP4 micro-block representation.
    #[allow(clippy::manual_is_multiple_of)]
    pub fn quantize(input: &[f32], shape: &[usize]) -> Result<Self, Nvfp4Error> {
        let element_count = input.len();
        if element_count % MICRO_BLOCK_SIZE != 0 {
            return Err(Nvfp4Error::InvalidBlockAlignment(element_count));
        }

        let total_shape: usize = shape.iter().product();
        if total_shape != element_count {
            return Err(Nvfp4Error::ShapeMismatch {
                total: element_count,
                shape: shape.to_vec(),
            });
        }

        // 1. Determine global tensor scale
        let mut max_abs = 0.0f32;
        for &val in input {
            let a = val.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        let global_scale = if max_abs > 0.0 {
            max_abs / (FP4_MAX_VALUE * 448.0) // 448.0 is max FP8 E4M3
        } else {
            1.0f32
        };
        let inv_global = if global_scale > 0.0 { 1.0 / global_scale } else { 1.0 };

        let num_blocks = element_count / MICRO_BLOCK_SIZE;
        let mut block_scales_fp8 = Vec::with_capacity(num_blocks);
        let mut block_scales_f32 = Vec::with_capacity(num_blocks);
        let mut packed_data = vec![0u8; element_count / 2];

        for blk in 0..num_blocks {
            let blk_start = blk * MICRO_BLOCK_SIZE;
            let blk_slice = &input[blk_start..blk_start + MICRO_BLOCK_SIZE];

            // Find micro-block max absolute value normalized by global scale
            let mut blk_max = 0.0f32;
            for &val in blk_slice {
                let a = (val * inv_global).abs();
                if a > blk_max {
                    blk_max = a;
                }
            }

            // Micro-block scale factor
            let raw_blk_scale = if blk_max > 0.0 {
                blk_max / FP4_MAX_VALUE
            } else {
                1.0f32
            };

            // Quantize block scale to FP8 E4M3
            let fp8_scale_byte = super::fa3_fp8_incoherent::Fp8E4M3::from_f32(raw_blk_scale).0;
            let recon_blk_scale = super::fa3_fp8_incoherent::Fp8E4M3(fp8_scale_byte).to_f32();
            let effective_scale = recon_blk_scale * global_scale;
            let inv_effective = if effective_scale > 0.0 { 1.0 / effective_scale } else { 1.0 };

            block_scales_fp8.push(fp8_scale_byte);
            block_scales_f32.push(effective_scale);

            // Quantize 16 elements into 8 bytes (2 elements per byte)
            let byte_start = blk * (MICRO_BLOCK_SIZE / 2);
            for i in 0..(MICRO_BLOCK_SIZE / 2) {
                let elem0 = blk_slice[2 * i] * inv_effective;
                let elem1 = blk_slice[2 * i + 1] * inv_effective;

                let nibble0 = float_to_fp4_e2m1(elem0);
                let nibble1 = float_to_fp4_e2m1(elem1);

                packed_data[byte_start + i] = (nibble1 << 4) | (nibble0 & 0x0F);
            }
        }

        Ok(Self {
            packed_data,
            block_scales_fp8,
            block_scales_f32,
            global_scale,
            element_count,
            shape: shape.to_vec(),
        })
    }

    /// Dequantizes the NVFP4 tensor back to f32.
    pub fn dequantize(&self) -> Result<Vec<f32>, Nvfp4Error> {
        let mut output = vec![0.0f32; self.element_count];
        let num_blocks = self.element_count / MICRO_BLOCK_SIZE;

        for blk in 0..num_blocks {
            let scale = self.block_scales_f32[blk];
            let blk_out_start = blk * MICRO_BLOCK_SIZE;
            let byte_start = blk * (MICRO_BLOCK_SIZE / 2);

            for i in 0..(MICRO_BLOCK_SIZE / 2) {
                let byte = self.packed_data[byte_start + i];
                let nibble0 = byte & 0x0F;
                let nibble1 = (byte >> 4) & 0x0F;

                output[blk_out_start + 2 * i] = fp4_e2m1_to_float(nibble0) * scale;
                output[blk_out_start + 2 * i + 1] = fp4_e2m1_to_float(nibble1) * scale;
            }
        }

        Ok(output)
    }

    /// Emulates Blackwell Tensor Core GEMM: C = A * B
    /// Where A is [M, K] and B is [K, N], output is [M, N] in f32.
    #[allow(clippy::manual_is_multiple_of)]
    pub fn gemm(
        a: &Nvfp4Tensor,
        b: &Nvfp4Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>, Nvfp4Error> {
        if a.element_count != m * k {
            return Err(Nvfp4Error::BufferMismatch {
                expected: m * k,
                actual: a.element_count,
            });
        }
        if b.element_count != k * n {
            return Err(Nvfp4Error::BufferMismatch {
                expected: k * n,
                actual: b.element_count,
            });
        }
        if k % MICRO_BLOCK_SIZE != 0 {
            return Err(Nvfp4Error::InvalidBlockAlignment(k));
        }

        let a_dequant = a.dequantize()?;
        let b_dequant = b.dequantize()?;

        let mut c = vec![0.0f32; m * n];

        // Tiled GEMM execution with FP32 accumulator
        for row in 0..m {
            let a_row_offset = row * k;
            let c_row_offset = row * n;

            for col in 0..n {
                let mut acc = 0.0f32;
                for inner_k in 0..k {
                    let a_val = a_dequant[a_row_offset + inner_k];
                    let b_val = b_dequant[inner_k * n + col];
                    acc += a_val * b_val;
                }
                c[c_row_offset + col] = acc;
            }
        }

        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp4_e2m1_table_constants() {
        assert_eq!(fp4_e2m1_to_float(0), 0.0);
        assert_eq!(fp4_e2m1_to_float(1), 0.5);
        assert_eq!(fp4_e2m1_to_float(2), 1.0);
        assert_eq!(fp4_e2m1_to_float(3), 1.5);
        assert_eq!(fp4_e2m1_to_float(4), 2.0);
        assert_eq!(fp4_e2m1_to_float(5), 3.0);
        assert_eq!(fp4_e2m1_to_float(6), 4.0);
        assert_eq!(fp4_e2m1_to_float(7), 6.0);
        assert_eq!(fp4_e2m1_to_float(8 | 2), -1.0);
        assert_eq!(fp4_e2m1_to_float(8 | 7), -6.0);
    }

    #[test]
    fn test_nvfp4_quantize_dequantize_roundtrip() -> Result<(), Nvfp4Error> {
        let size = 32; // 2 micro-blocks of 16
        let mut original = vec![0.0f32; size];
        for i in 0..size {
            original[i] = ((i as f32) - 16.0) * 0.25;
        }

        let tensor = Nvfp4Tensor::quantize(&original, &[size])?;
        assert_eq!(tensor.packed_data.len(), 16); // 32 nibbles = 16 bytes
        assert_eq!(tensor.block_scales_fp8.len(), 2);

        let reconstructed = tensor.dequantize()?;
        assert_eq!(reconstructed.len(), size);

        for i in 0..size {
            let orig = original[i];
            let recon = reconstructed[i];
            let diff = (orig - recon).abs();
            assert!(diff <= 0.6, "At index {i}: orig {orig} vs recon {recon}");
        }
        Ok(())
    }

    #[test]
    fn test_nvfp4_gemm() -> Result<(), Nvfp4Error> {
        let m = 2;
        let k = 16;
        let n = 2;

        let a_data = vec![1.0f32; m * k];
        let b_data = vec![0.5f32; k * n];

        let a_t = Nvfp4Tensor::quantize(&a_data, &[m, k])?;
        let b_t = Nvfp4Tensor::quantize(&b_data, &[k, n])?;

        let c = Nvfp4Tensor::gemm(&a_t, &b_t, m, k, n)?;
        assert_eq!(c.len(), m * n);

        // Reference dot product: 16 * (1.0 * 0.5) = 8.0
        for &val in &c {
            let diff = (val - 8.0).abs();
            assert!(diff < 1.0, "Expected ~8.0, got {val}");
        }
        Ok(())
    }
}
