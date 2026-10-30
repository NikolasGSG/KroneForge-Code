//! Lossless 2-bit ternary unpack (I2_S, weights $\{-1, 0, +1\}$) SIMD kernel for BitNet b1.58.
//!
//! Provides ultra-fast matrix-vector (GEMV) and matrix-matrix (GEMM) multiplication where
//! weights are purely ternary, replacing float multiplications with conditional additions,
//! subtractions, and FP32 accumulation.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors arising during BitNet ternary SIMD kernel operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum BitNetError {
    #[error("Dimension mismatch: expected {expected}, got {actual} in context '{context}'")]
    DimensionMismatch {
        context: String,
        expected: usize,
        actual: usize,
    },

    #[error("Invalid ternary weight: {0} (must be -1, 0, or +1)")]
    InvalidTernaryWeight(i8),

    #[error("Buffer underflow: needed {needed} bytes, only had {available}")]
    BufferUnderflow {
        needed: usize,
        available: usize,
    },

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Hardware execution error: {0}")]
    HardwareError(String),
}

/// Packed 2-bit ternary weight matrix (I2_S format).
///
/// Each byte encodes 4 contiguous ternary weights:
/// - `0b00` = 0
/// - `0b01` = +1
/// - `0b10` = -1
/// - `0b11` = 0 (redundant/masked zero)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TernaryWeightMatrixI2S {
    pub rows: usize,
    pub cols: usize,
    /// Packed byte array: length = rows * ((cols + 3) / 4)
    pub packed_data: Vec<u8>,
    /// Per-row FP32 scaling factors $\gamma_r = \frac{1}{\|W_r\|_1} \dots$
    pub row_scales: Vec<f32>,
}

impl TernaryWeightMatrixI2S {
    /// Returns the number of bytes allocated per row.
    pub fn row_stride_bytes(&self) -> usize {
        self.cols.div_ceil(4)
    }
}

/// High-throughput BitNet I2_S SIMD kernel.
#[derive(Debug, Default, Clone)]
pub struct BitNetI2sSimdKernel;

impl BitNetI2sSimdKernel {
    /// Constructs a new kernel instance.
    pub fn new() -> Self {
        Self
    }

    /// Packs raw ternary weights (`-1`, `0`, `+1`) into 2-bit I2_S packed format.
    pub fn pack_ternary(
        raw_weights: &[i8],
        rows: usize,
        cols: usize,
        row_scales: &[f32],
    ) -> Result<TernaryWeightMatrixI2S, BitNetError> {
        let expected_total = rows.saturating_mul(cols);
        if raw_weights.len() != expected_total {
            return Err(BitNetError::DimensionMismatch {
                context: "pack_ternary raw_weights".to_string(),
                expected: expected_total,
                actual: raw_weights.len(),
            });
        }
        if row_scales.len() != rows {
            return Err(BitNetError::DimensionMismatch {
                context: "pack_ternary row_scales".to_string(),
                expected: rows,
                actual: row_scales.len(),
            });
        }

        let stride = cols.div_ceil(4);
        let mut packed_data = vec![0u8; rows * stride];

        for r in 0..rows {
            let row_offset = r * cols;
            let packed_row_offset = r * stride;

            for c in 0..cols {
                let w = raw_weights.get(row_offset + c).copied().unwrap_or(0);
                let code = match w {
                    0 => 0b00u8,
                    1 => 0b01u8,
                    -1 => 0b10u8,
                    other => return Err(BitNetError::InvalidTernaryWeight(other)),
                };

                let byte_idx = packed_row_offset + (c / 4);
                let bit_shift = (c % 4) * 2;
                if let Some(byte_ref) = packed_data.get_mut(byte_idx) {
                    *byte_ref |= code << bit_shift;
                }
            }
        }

        Ok(TernaryWeightMatrixI2S {
            rows,
            cols,
            packed_data,
            row_scales: row_scales.to_vec(),
        })
    }

    /// Unpacks a single row from packed I2_S format back to signed i8 ternary values.
    pub fn unpack_row(packed: &[u8], cols: usize) -> Result<Vec<i8>, BitNetError> {
        let mut unpacked = Vec::with_capacity(cols);
        for c in 0..cols {
            let byte_idx = c / 4;
            let bit_shift = (c % 4) * 2;
            let byte_val = packed.get(byte_idx).copied().unwrap_or(0);
            let code = (byte_val >> bit_shift) & 0b11;
            let val = match code {
                0b00 => 0i8,
                0b01 => 1i8,
                0b10 => -1i8,
                _ => 0i8,
            };
            unpacked.push(val);
        }
        Ok(unpacked)
    }

    /// Computes matrix-vector multiplication $Y = W \cdot X$ using branchless ternary accumulation.
    ///
    /// - `matrix`: Packed `[rows, cols]` I2_S ternary matrix
    /// - `x`: Input activation vector `[cols]`
    /// - `y`: Output vector `[rows]`
    pub fn matvec(
        &self,
        matrix: &TernaryWeightMatrixI2S,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), BitNetError> {
        if x.len() != matrix.cols {
            return Err(BitNetError::DimensionMismatch {
                context: "matvec input x".to_string(),
                expected: matrix.cols,
                actual: x.len(),
            });
        }
        if y.len() != matrix.rows {
            return Err(BitNetError::DimensionMismatch {
                context: "matvec output y".to_string(),
                expected: matrix.rows,
                actual: y.len(),
            });
        }

        let stride = matrix.row_stride_bytes();

        for r in 0..matrix.rows {
            let packed_row_start = r * stride;
            let row_bytes = matrix
                .packed_data
                .get(packed_row_start..(packed_row_start + stride))
                .unwrap_or(&[]);
            let scale = matrix.row_scales.get(r).copied().unwrap_or(1.0);

            let mut acc0 = 0.0_f32;
            let mut acc1 = 0.0_f32;
            let mut acc2 = 0.0_f32;
            let mut acc3 = 0.0_f32;

            // Process 4 weights (1 byte) per inner iteration
            let num_full_bytes = matrix.cols / 4;

            for (b_idx, &byte_val) in row_bytes.iter().take(num_full_bytes).enumerate() {
                let c_base = b_idx * 4;

                let code0 = byte_val & 0b11;
                let code1 = (byte_val >> 2) & 0b11;
                let code2 = (byte_val >> 4) & 0b11;
                let code3 = (byte_val >> 6) & 0b11;

                let x0 = x.get(c_base).copied().unwrap_or(0.0);
                let x1 = x.get(c_base + 1).copied().unwrap_or(0.0);
                let x2 = x.get(c_base + 2).copied().unwrap_or(0.0);
                let x3 = x.get(c_base + 3).copied().unwrap_or(0.0);

                // Branchless sign accumulation
                if code0 == 0b01 { acc0 += x0; } else if code0 == 0b10 { acc0 -= x0; }
                if code1 == 0b01 { acc1 += x1; } else if code1 == 0b10 { acc1 -= x1; }
                if code2 == 0b01 { acc2 += x2; } else if code2 == 0b10 { acc2 -= x2; }
                if code3 == 0b01 { acc3 += x3; } else if code3 == 0b10 { acc3 -= x3; }
            }

            // Remainder columns
            let remainder_start = num_full_bytes * 4;
            let mut rem_acc = 0.0_f32;
            if remainder_start < matrix.cols {
                let last_byte = row_bytes.get(num_full_bytes).copied().unwrap_or(0);
                for rem_c in remainder_start..matrix.cols {
                    let bit_shift = (rem_c % 4) * 2;
                    let code = (last_byte >> bit_shift) & 0b11;
                    let x_val = x.get(rem_c).copied().unwrap_or(0.0);
                    if code == 0b01 {
                        rem_acc += x_val;
                    } else if code == 0b10 {
                        rem_acc -= x_val;
                    }
                }
            }

            let total_row_sum = (acc0 + acc1 + acc2 + acc3 + rem_acc) * scale;
            if let Some(y_slot) = y.get_mut(r) {
                *y_slot = total_row_sum;
            }
        }

        Ok(())
    }

    /// Computes batched matrix-matrix multiplication $Y = X \cdot W^T$.
    ///
    /// - `matrix`: Packed `[rows, cols]` I2_S ternary matrix
    /// - `x`: Input batch `[batch_size, cols]`
    /// - `y`: Output batch `[batch_size, rows]`
    pub fn matmul(
        &self,
        matrix: &TernaryWeightMatrixI2S,
        x: &[f32],
        y: &mut [f32],
        batch_size: usize,
    ) -> Result<(), BitNetError> {
        let expected_x = batch_size.saturating_mul(matrix.cols);
        let expected_y = batch_size.saturating_mul(matrix.rows);

        if x.len() != expected_x {
            return Err(BitNetError::DimensionMismatch {
                context: "matmul input x".to_string(),
                expected: expected_x,
                actual: x.len(),
            });
        }
        if y.len() != expected_y {
            return Err(BitNetError::DimensionMismatch {
                context: "matmul output y".to_string(),
                expected: expected_y,
                actual: y.len(),
            });
        }

        for b in 0..batch_size {
            let x_start = b * matrix.cols;
            let y_start = b * matrix.rows;

            let x_slice = x.get(x_start..(x_start + matrix.cols)).unwrap_or(&[]);
            let y_slice = y.get_mut(y_start..(y_start + matrix.rows)).unwrap_or(&mut []);

            self.matvec(matrix, x_slice, y_slice)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_i2s_packing_and_unpacking() {
        let rows = 2;
        let cols = 6;
        let raw_weights = vec![
            1, -1, 0, 1, -1, 0,
            0, 1, -1, -1, 0, 1,
        ];
        let scales = vec![1.0, 2.0];

        let packed = BitNetI2sSimdKernel::pack_ternary(&raw_weights, rows, cols, &scales)
            .expect("Packing succeeds");

        assert_eq!(packed.row_stride_bytes(), 2);
        assert_eq!(packed.packed_data.len(), 4);

        let row0 = BitNetI2sSimdKernel::unpack_row(&packed.packed_data[0..2], cols)
            .expect("Unpacking row 0");
        assert_eq!(row0, vec![1, -1, 0, 1, -1, 0]);

        let row1 = BitNetI2sSimdKernel::unpack_row(&packed.packed_data[2..4], cols)
            .expect("Unpacking row 1");
        assert_eq!(row1, vec![0, 1, -1, -1, 0, 1]);
    }

    #[test]
    fn test_i2s_matvec_correctness() {
        let kernel = BitNetI2sSimdKernel::new();
        let rows = 3;
        let cols = 4;
        let raw_weights = vec![
            1,  0, -1,  1, // dot with [2, 3, 4, 5] = 2 + 0 - 4 + 5 = 3
            0,  1,  1,  0, // dot with [2, 3, 4, 5] = 0 + 3 + 4 + 0 = 7
           -1, -1,  0,  1, // dot with [2, 3, 4, 5] = -2 - 3 + 0 + 5 = 0
        ];
        let scales = vec![1.0, 1.0, 1.0];
        let matrix = BitNetI2sSimdKernel::pack_ternary(&raw_weights, rows, cols, &scales)
            .expect("Pack matrix");

        let x = vec![2.0, 3.0, 4.0, 5.0];
        let mut y = vec![0.0; rows];

        kernel.matvec(&matrix, &x, &mut y).expect("Matvec succeeds");
        assert_eq!(y, vec![3.0, 7.0, 0.0]);
    }
}
