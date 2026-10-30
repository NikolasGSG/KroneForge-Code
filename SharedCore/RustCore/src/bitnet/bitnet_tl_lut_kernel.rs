//! Precomputed lookup-table (LUT) SIMD kernels (TL1 at $g=2$, TL2 at $g=3$) for BitNet b1.58.
//!
//! Replaces element-wise runtime operations with precomputed group linear combination
//! lookups:
//! - TL1 ($g=2$, 2.00 bits/weight): 9 combinations per pair $(w_0, w_1) \in \{-1, 0, +1\}^2$
//! - TL2 ($g=3$, 1.67 bits/weight): 27 combinations per triplet $(w_0, w_1, w_2) \in \{-1, 0, +1\}^3$ packed into 5 bits.

use crate::bitnet::bitnet_i2s_simd_kernel::BitNetError;
use serde::{Deserialize, Serialize};

/// Group size parameter for BitNet Table Lookup GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TlGroupSize {
    /// 2 weights per group (9 LUT states, 2.0 bits/weight)
    TL1Group2 = 2,
    /// 3 weights per group (27 LUT states, 1.67 bits/weight)
    TL2Group3 = 3,
}

/// Packed Table-Lookup matrix storing group index codes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedTlMatrix {
    pub rows: usize,
    pub cols: usize,
    pub group_size: TlGroupSize,
    /// Packed byte indices encoding group state offsets
    pub packed_indices: Vec<u8>,
    /// Per-row scaling factors
    pub row_scales: Vec<f32>,
}

/// Precomputed Lookup Table (LUT) Kernel for BitNet.
#[derive(Debug, Default, Clone)]
pub struct BitNetTlLutKernel;

impl BitNetTlLutKernel {
    pub fn new() -> Self {
        Self
    }

    /// Precomputes the 9 possible linear combinations for a pair of input activations $(x_0, x_1)$.
    ///
    /// Index encoding: $(w_0 + 1) \cdot 3 + (w_1 + 1)$ where $w \in \{-1, 0, +1\}$.
    #[inline(always)]
    pub fn build_lut_tl1(x0: f32, x1: f32) -> [f32; 9] {
        [
            -x0 - x1, // 0: (-1, -1)
            -x0,      // 1: (-1,  0)
            -x0 + x1, // 2: (-1, +1)
            -x1,      // 3: ( 0, -1)
            0.0,      // 4: ( 0,  0)
            x1,       // 5: ( 0, +1)
            x0 - x1,  // 6: (+1, -1)
            x0,       // 7: (+1,  0)
            x0 + x1,  // 8: (+1, +1)
        ]
    }

    /// Precomputes the 27 possible linear combinations for a triplet of input activations $(x_0, x_1, x_2)$.
    ///
    /// Index encoding: $(w_0 + 1) \cdot 9 + (w_1 + 1) \cdot 3 + (w_2 + 1)$.
    #[inline(always)]
    pub fn build_lut_tl2(x0: f32, x1: f32, x2: f32) -> [f32; 27] {
        let mut lut = [0.0_f32; 27];
        let vals = [-1.0_f32, 0.0_f32, 1.0_f32];

        for (i0, &w0) in vals.iter().enumerate() {
            let part0 = w0 * x0;
            for (i1, &w1) in vals.iter().enumerate() {
                let part1 = part0 + w1 * x1;
                for (i2, &w2) in vals.iter().enumerate() {
                    let idx = i0 * 9 + i1 * 3 + i2;
                    if let Some(slot) = lut.get_mut(idx) {
                        *slot = part1 + w2 * x2;
                    }
                }
            }
        }
        lut
    }

    /// Packs raw ternary weights into a `PackedTlMatrix`.
    pub fn pack_weights(
        raw_weights: &[i8],
        rows: usize,
        cols: usize,
        group_size: TlGroupSize,
        row_scales: &[f32],
    ) -> Result<PackedTlMatrix, BitNetError> {
        let expected_weights = rows.saturating_mul(cols);
        if raw_weights.len() != expected_weights {
            return Err(BitNetError::DimensionMismatch {
                context: "pack_weights raw_weights".to_string(),
                expected: expected_weights,
                actual: raw_weights.len(),
            });
        }
        if row_scales.len() != rows {
            return Err(BitNetError::DimensionMismatch {
                context: "pack_weights row_scales".to_string(),
                expected: rows,
                actual: row_scales.len(),
            });
        }

        match group_size {
            TlGroupSize::TL1Group2 => {
                // Two weights per 4-bit nibble; 1 byte stores two pairs (4 weights)
                let num_groups_per_row = cols.div_ceil(2);
                let bytes_per_row = num_groups_per_row.div_ceil(2);
                let mut packed = vec![0u8; rows * bytes_per_row];

                for r in 0..rows {
                    let row_in = r * cols;
                    let row_out = r * bytes_per_row;

                    for g in 0..num_groups_per_row {
                        let c0 = g * 2;
                        let c1 = c0 + 1;

                        let w0 = raw_weights.get(row_in + c0).copied().unwrap_or(0);
                        let w1 = if c1 < cols {
                            raw_weights.get(row_in + c1).copied().unwrap_or(0)
                        } else {
                            0
                        };

                        let code = ((w0 + 1) as u8) * 3 + ((w1 + 1) as u8);
                        let byte_offset = row_out + (g / 2);
                        let is_high = (g % 2) == 1;

                        if let Some(dest) = packed.get_mut(byte_offset) {
                            if is_high {
                                *dest |= (code & 0x0F) << 4;
                            } else {
                                *dest |= code & 0x0F;
                            }
                        }
                    }
                }

                Ok(PackedTlMatrix {
                    rows,
                    cols,
                    group_size,
                    packed_indices: packed,
                    row_scales: row_scales.to_vec(),
                })
            }
            TlGroupSize::TL2Group3 => {
                // Three weights per 5-bit index. Store as 1 byte per triplet (0..26 fits in u8)
                let num_triplets = cols.div_ceil(3);
                let mut packed = vec![0u8; rows * num_triplets];

                for r in 0..rows {
                    let row_in = r * cols;
                    let row_out = r * num_triplets;

                    for g in 0..num_triplets {
                        let c0 = g * 3;
                        let c1 = c0 + 1;
                        let c2 = c0 + 2;

                        let w0 = raw_weights.get(row_in + c0).copied().unwrap_or(0);
                        let w1 = if c1 < cols { raw_weights.get(row_in + c1).copied().unwrap_or(0) } else { 0 };
                        let w2 = if c2 < cols { raw_weights.get(row_in + c2).copied().unwrap_or(0) } else { 0 };

                        let code = ((w0 + 1) as u8) * 9 + ((w1 + 1) as u8) * 3 + ((w2 + 1) as u8);
                        if let Some(dest) = packed.get_mut(row_out + g) {
                            *dest = code;
                        }
                    }
                }

                Ok(PackedTlMatrix {
                    rows,
                    cols,
                    group_size,
                    packed_indices: packed,
                    row_scales: row_scales.to_vec(),
                })
            }
        }
    }

    /// Evaluates matrix-vector multiplication $Y = W \cdot X$ using precomputed LUT lookups.
    pub fn gemv(
        &self,
        matrix: &PackedTlMatrix,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), BitNetError> {
        if x.len() != matrix.cols {
            return Err(BitNetError::DimensionMismatch {
                context: "gemv input x".to_string(),
                expected: matrix.cols,
                actual: x.len(),
            });
        }
        if y.len() != matrix.rows {
            return Err(BitNetError::DimensionMismatch {
                context: "gemv output y".to_string(),
                expected: matrix.rows,
                actual: y.len(),
            });
        }

        match matrix.group_size {
            TlGroupSize::TL1Group2 => {
                let num_groups = matrix.cols.div_ceil(2);
                // Precompute LUTs for all input activation pairs: num_groups * 9 entries
                let mut all_luts = Vec::with_capacity(num_groups * 9);
                for g in 0..num_groups {
                    let x0 = x.get(g * 2).copied().unwrap_or(0.0);
                    let x1 = x.get(g * 2 + 1).copied().unwrap_or(0.0);
                    let lut = Self::build_lut_tl1(x0, x1);
                    all_luts.extend_from_slice(&lut);
                }

                let bytes_per_row = num_groups.div_ceil(2);

                for r in 0..matrix.rows {
                    let row_bytes_offset = r * bytes_per_row;
                    let scale = matrix.row_scales.get(r).copied().unwrap_or(1.0);
                    let mut sum = 0.0_f32;

                    for g in 0..num_groups {
                        let byte_offset = row_bytes_offset + (g / 2);
                        let byte_val = matrix.packed_indices.get(byte_offset).copied().unwrap_or(0);
                        let code = if (g % 2) == 1 {
                            (byte_val >> 4) & 0x0F
                        } else {
                            byte_val & 0x0F
                        } as usize;

                        let lut_offset = g * 9 + code;
                        if let Some(&val) = all_luts.get(lut_offset) {
                            sum += val;
                        }
                    }

                    if let Some(y_slot) = y.get_mut(r) {
                        *y_slot = sum * scale;
                    }
                }
            }
            TlGroupSize::TL2Group3 => {
                let num_triplets = matrix.cols.div_ceil(3);
                let mut all_luts = Vec::with_capacity(num_triplets * 27);

                for g in 0..num_triplets {
                    let x0 = x.get(g * 3).copied().unwrap_or(0.0);
                    let x1 = x.get(g * 3 + 1).copied().unwrap_or(0.0);
                    let x2 = x.get(g * 3 + 2).copied().unwrap_or(0.0);
                    let lut = Self::build_lut_tl2(x0, x1, x2);
                    all_luts.extend_from_slice(&lut);
                }

                for r in 0..matrix.rows {
                    let row_offset = r * num_triplets;
                    let scale = matrix.row_scales.get(r).copied().unwrap_or(1.0);
                    let mut sum = 0.0_f32;

                    for g in 0..num_triplets {
                        let code = matrix.packed_indices.get(row_offset + g).copied().unwrap_or(0) as usize;
                        let lut_offset = g * 27 + code;
                        if let Some(&val) = all_luts.get(lut_offset) {
                            sum += val;
                        }
                    }

                    if let Some(y_slot) = y.get_mut(r) {
                        *y_slot = sum * scale;
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tl1_gemv_equivalence() {
        let kernel = BitNetTlLutKernel::new();
        let rows = 2;
        let cols = 4;
        let weights = vec![
            1, -1,  0,  1, // dot with [1, 2, 3, 4] = 1 - 2 + 0 + 4 = 3
           -1,  0,  1, -1, // dot with [1, 2, 3, 4] = -1 + 0 + 3 - 4 = -2
        ];
        let scales = vec![1.0, 1.0];

        let packed = BitNetTlLutKernel::pack_weights(
            &weights,
            rows,
            cols,
            TlGroupSize::TL1Group2,
            &scales,
        ).expect("Packing TL1");

        let x = vec![1.0, 2.0, 3.0, 4.0];
        let mut y = vec![0.0; rows];

        kernel.gemv(&packed, &x, &mut y).expect("GEMV succeeds");
        assert_eq!(y, vec![3.0, -2.0]);
    }

    #[test]
    fn test_tl2_gemv_equivalence() {
        let kernel = BitNetTlLutKernel::new();
        let rows = 2;
        let cols = 6;
        let weights = vec![
            1, -1,  1,   0,  1, -1, // group0: 1-2+3=2, group1: 0+5-6=-1 => total = 1
            0,  0, -1,   1, -1,  0, // group0: 0+0-3=-3, group1: 4-5+0=-1 => total = -4
        ];
        let scales = vec![1.0, 1.0];

        let packed = BitNetTlLutKernel::pack_weights(
            &weights,
            rows,
            cols,
            TlGroupSize::TL2Group3,
            &scales,
        ).expect("Packing TL2");

        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut y = vec![0.0; rows];

        kernel.gemv(&packed, &x, &mut y).expect("GEMV succeeds");
        assert_eq!(y, vec![1.0, -4.0]);
    }
}
