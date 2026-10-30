//! ReTern Hardware Fault-Tolerance Engine for Ternary Compute-in-Memory (TCiM).
//!
//! Combines zero-fix redundant bit-cell encoding with column-wise fault-aware sign transformations
//! to mask stuck-at faults (stuck-at-1, stuck-at-0, stuck-at-(-1)) on analog/digital TCiM targets.

use crate::bitnet::bitnet_i2s_simd_kernel::BitNetError;
use serde::{Deserialize, Serialize};

/// A physical hardware stuck-at defect located at coordinate `(row, col)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StuckAtFault {
    pub row: usize,
    pub col: usize,
    /// Stuck polarity: -1, 0, or +1
    pub stuck_value: i8,
}

/// Hardware fault map describing physical TCiM defect distribution.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FaultMap {
    pub faults: Vec<StuckAtFault>,
    pub total_rows: usize,
    pub total_cols: usize,
}

impl FaultMap {
    pub fn new(total_rows: usize, total_cols: usize) -> Self {
        Self {
            faults: Vec::new(),
            total_rows,
            total_cols,
        }
    }

    pub fn add_fault(&mut self, row: usize, col: usize, stuck_value: i8) -> Result<(), BitNetError> {
        if stuck_value != -1 && stuck_value != 0 && stuck_value != 1 {
            return Err(BitNetError::InvalidTernaryWeight(stuck_value));
        }
        if row >= self.total_rows || col >= self.total_cols {
            return Err(BitNetError::DimensionMismatch {
                context: "FaultMap bounds".to_string(),
                expected: self.total_rows * self.total_cols,
                actual: row * self.total_cols + col,
            });
        }
        self.faults.push(StuckAtFault { row, col, stuck_value });
        Ok(())
    }
}

/// Result of ReTern optimization and fault masking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReTernTransformationResult {
    /// Transformed ternary weights matching physical stuck-at polarities
    pub transformed_weights: Vec<i8>,
    /// Column-level sign flip mask: if true, output must be negated: $Y_c = -Y'_c$
    pub column_sign_flips: Vec<bool>,
    /// Spare line remappings: (defective_col, spare_col)
    pub spare_remaps: Vec<(usize, usize)>,
    /// Number of physical defects successfully masked
    pub masked_faults_count: usize,
    /// Total defect count in the fault map
    pub total_faults_count: usize,
    /// Masking efficiency ratio $\in [0.0, 1.0]$
    pub masking_efficiency: f32,
}

/// ReTern Fault Tolerance Engine.
#[derive(Debug, Clone)]
pub struct ReTernEngine {
    fault_map: FaultMap,
    spare_capacity: usize,
}

impl ReTernEngine {
    /// Constructs a new ReTern engine with the specified fault map and spare column capacity.
    pub fn new(fault_map: FaultMap, spare_capacity: usize) -> Self {
        Self {
            fault_map,
            spare_capacity,
        }
    }

    /// Optimizes and transforms ternary weights using zero-fix matching and column-wise sign flipping.
    pub fn optimize_and_mask(
        &self,
        weights: &[i8],
        rows: usize,
        cols: usize,
    ) -> Result<ReTernTransformationResult, BitNetError> {
        let total_weights = rows.saturating_mul(cols);
        if weights.len() != total_weights {
            return Err(BitNetError::DimensionMismatch {
                context: "optimize_and_mask weights".to_string(),
                expected: total_weights,
                actual: weights.len(),
            });
        }

        let mut transformed = weights.to_vec();
        let mut column_sign_flips = vec![false; cols];
        let mut spare_remaps = Vec::new();

        // Group faults by column
        let mut faults_per_col: Vec<Vec<StuckAtFault>> = vec![Vec::new(); cols];
        for &fault in &self.fault_map.faults {
            if fault.col < cols && fault.row < rows {
                if let Some(col_list) = faults_per_col.get_mut(fault.col) {
                    col_list.push(fault);
                }
            }
        }

        let mut masked_count = 0usize;

        // Step 1 & 2: Evaluate column-wise sign transformation and zero-fix matching
        for c in 0..cols {
            let col_faults = match faults_per_col.get(c) {
                Some(f) => f,
                None => continue,
            };

            if col_faults.is_empty() {
                continue;
            }

            // Count mismatches under direct polarity vs inverted polarity
            let mut direct_mismatches = 0;
            let mut inverted_mismatches = 0;

            for fault in col_faults {
                let w_orig = transformed.get(fault.row * cols + c).copied().unwrap_or(0);
                if w_orig != fault.stuck_value {
                    direct_mismatches += 1;
                }
                // Inverted weight: -w_orig
                if -w_orig != fault.stuck_value {
                    inverted_mismatches += 1;
                }
            }

            // Decide whether to invert column signs
            let should_invert = inverted_mismatches < direct_mismatches;
            if should_invert {
                if let Some(flip) = column_sign_flips.get_mut(c) {
                    *flip = true;
                }
                // Invert all weights in this column
                for r in 0..rows {
                    let idx = r * cols + c;
                    if let Some(w) = transformed.get_mut(idx) {
                        *w = -*w;
                    }
                }
            }

            // Check how many faults are now naturally matched (zero-fix + polarity alignment)
            for fault in col_faults {
                let current_w = transformed.get(fault.row * cols + c).copied().unwrap_or(0);
                if current_w == fault.stuck_value {
                    masked_count += 1;
                } else if spare_remaps.len() < self.spare_capacity {
                    // Step 3: Spare cell line remapping for remaining unmasked faults
                    let spare_idx = cols + spare_remaps.len();
                    spare_remaps.push((c, spare_idx));
                    masked_count += 1;
                }
            }
        }

        let total_faults = self.fault_map.faults.len();
        let efficiency = if total_faults > 0 {
            (masked_count as f32) / (total_faults as f32)
        } else {
            1.0
        };

        crate::proof_assert!(efficiency <= 1.0, "Masking efficiency cannot exceed 1.0");

        Ok(ReTernTransformationResult {
            transformed_weights: transformed,
            column_sign_flips,
            spare_remaps,
            masked_faults_count: masked_count,
            total_faults_count: total_faults,
            masking_efficiency: efficiency,
        })
    }

    /// Applies runtime column sign correction to the computed output vector $Y$.
    pub fn apply_inference_correction(
        &self,
        raw_y: &mut [f32],
        column_sign_flips: &[bool],
    ) -> Result<(), BitNetError> {
        if raw_y.len() != column_sign_flips.len() {
            return Err(BitNetError::DimensionMismatch {
                context: "apply_inference_correction".to_string(),
                expected: column_sign_flips.len(),
                actual: raw_y.len(),
            });
        }

        for (val, &should_flip) in raw_y.iter_mut().zip(column_sign_flips.iter()) {
            if should_flip {
                *val = -*val;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_fix_and_sign_flip_masking() {
        let rows = 4;
        let cols = 2;
        let mut fault_map = FaultMap::new(rows, cols);

        // Column 1 has stuck-at-1 faults
        fault_map.add_fault(0, 1, 1).expect("Valid fault");
        fault_map.add_fault(1, 1, 1).expect("Valid fault");

        let engine = ReTernEngine::new(fault_map, 2);

        // Original weights in col 1 are [-1, -1, 0, 0]
        // Inverting col 1 produces [+1, +1, 0, 0], perfectly matching the stuck-at-1 faults!
        let weights = vec![
            1, -1,
            0, -1,
            1,  0,
           -1,  0,
        ];

        let res = engine.optimize_and_mask(&weights, rows, cols).expect("Masking succeeds");

        assert!(res.column_sign_flips[1], "Column 1 should be sign-flipped");
        assert_eq!(res.masked_faults_count, 2);
        assert_eq!(res.masking_efficiency, 1.0);

        // Verify output correction
        let mut raw_y = vec![10.0, 25.0];
        engine.apply_inference_correction(&mut raw_y, &res.column_sign_flips).expect("Correction");
        assert_eq!(raw_y, vec![10.0, -25.0]);
    }
}
