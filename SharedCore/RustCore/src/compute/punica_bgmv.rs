//! Punica Batched GEMV (BGMV) Segmented Kernel for KroneForge v3.0.
//!
//! Executes multi-tenant LoRA forward passes across heterogeneous adapters in a single
//! batched kernel launch:
//! $y_i = \frac{\alpha_i}{r_i} B_i (A_i x_i)$
//! Supports dynamic adapter assignment per request, varying ranks $r \in \{8, 16, 32, 64\}$,
//! and zero-copy segmented memory indexing.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors arising during Punica BGMV segmented GEMM operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum PunicaBgmvError {
    #[error("Batch size mismatch: tokens length ({num_tokens}) != adapter assignments ({num_adapters})")]
    BatchSizeMismatch {
        num_tokens: usize,
        num_adapters: usize,
    },

    #[error("Adapter rank {0} is unsupported: must be 8, 16, 32, or 64")]
    UnsupportedRank(usize),

    #[error("Buffer length mismatch in tensor '{tensor}': expected {expected}, actual {actual}")]
    BufferMismatch {
        tensor: String,
        expected: usize,
        actual: usize,
    },

    #[error("Segment index out of bounds: {index} >= {total}")]
    IndexOutOfBounds { index: usize, total: usize },
}

/// Metadata describing a single LoRA adapter slot in GPU memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraAdapterDescriptor {
    pub adapter_id: u32,
    pub rank: usize,
    pub scaling: f32, // alpha / r
    pub a_weight_offset: usize,
    pub b_weight_offset: usize,
}

impl LoraAdapterDescriptor {
    pub fn new(
        adapter_id: u32,
        rank: usize,
        alpha: f32,
        a_weight_offset: usize,
        b_weight_offset: usize,
    ) -> Result<Self, PunicaBgmvError> {
        if rank != 8 && rank != 16 && rank != 32 && rank != 64 {
            return Err(PunicaBgmvError::UnsupportedRank(rank));
        }
        let scaling = if rank > 0 { alpha / (rank as f32) } else { 1.0 };
        Ok(Self {
            adapter_id,
            rank,
            scaling,
            a_weight_offset,
            b_weight_offset,
        })
    }
}

/// Punica BGMV Dispatcher for segmented batched matrix-vector multiplications.
pub struct PunicaBgmvDispatcher {
    d_in: usize,
    d_out: usize,
}

impl PunicaBgmvDispatcher {
    pub const fn new(d_in: usize, d_out: usize) -> Self {
        Self { d_in, d_out }
    }

    /// Evaluates batched LoRA forward pass:
    /// For each token $i$ in batch of size $B$:
    /// 1. $z_i = A_i \cdot x_i$ ($r_i \times d_{\text{in}} \cdot d_{\text{in}} \to r_i$)
    /// 2. $y_i = \text{scaling}_i \cdot B_i \cdot z_i$ ($d_{\text{out}} \times r_i \cdot r_i \to d_{\text{out}}$)
    pub fn dispatch_bgmv(
        &self,
        x_batch: &[f32],                     // [batch_size, d_in]
        adapter_pool: &[f32],                // Unified weight pool for A and B matrices
        adapters: &[LoraAdapterDescriptor],  // Available adapter descriptors
        token_adapter_indices: &[usize],     // Index into `adapters` for each token in batch
        y_batch: &mut [f32],                 // [batch_size, d_out]
    ) -> Result<(), PunicaBgmvError> {
        let batch_size = token_adapter_indices.len();
        let expected_x = batch_size * self.d_in;
        let expected_y = batch_size * self.d_out;

        if x_batch.len() != expected_x {
            return Err(PunicaBgmvError::BufferMismatch {
                tensor: "x_batch".to_string(),
                expected: expected_x,
                actual: x_batch.len(),
            });
        }
        if y_batch.len() != expected_y {
            return Err(PunicaBgmvError::BufferMismatch {
                tensor: "y_batch".to_string(),
                expected: expected_y,
                actual: y_batch.len(),
            });
        }

        // Process each request in the heterogeneous batch
        for i in 0..batch_size {
            let adapter_idx = token_adapter_indices[i];
            if adapter_idx >= adapters.len() {
                return Err(PunicaBgmvError::IndexOutOfBounds {
                    index: adapter_idx,
                    total: adapters.len(),
                });
            }

            let adapter = &adapters[adapter_idx];
            let r = adapter.rank;
            let scale = adapter.scaling;

            let x_slice = &x_batch[i * self.d_in..(i + 1) * self.d_in];
            let y_slice = &mut y_batch[i * self.d_out..(i + 1) * self.d_out];

            // 1. Compute intermediate z = A * x: [r, d_in] * [d_in] -> [r]
            let a_slice = &adapter_pool[adapter.a_weight_offset..adapter.a_weight_offset + r * self.d_in];
            let mut z = vec![0.0f32; r];

            for row in 0..r {
                let a_row_offset = row * self.d_in;
                let mut sum = 0.0f32;
                for col in 0..self.d_in {
                    sum += a_slice[a_row_offset + col] * x_slice[col];
                }
                z[row] = sum;
            }

            // 2. Compute y = scale * B * z: [d_out, r] * [r] -> [d_out]
            let b_slice = &adapter_pool[adapter.b_weight_offset..adapter.b_weight_offset + self.d_out * r];

            for row in 0..self.d_out {
                let b_row_offset = row * r;
                let mut sum = 0.0f32;
                for col in 0..r {
                    sum += b_slice[b_row_offset + col] * z[col];
                }
                y_slice[row] = sum * scale;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_punica_bgmv_heterogeneous_batch() -> Result<(), PunicaBgmvError> {
        let d_in = 4;
        let d_out = 4;
        let dispatcher = PunicaBgmvDispatcher::new(d_in, d_out);

        // Define two adapters:
        // Adapter 0: rank 8, alpha 16 (scale 2.0)
        // Adapter 1: rank 16, alpha 32 (scale 2.0)
        let r0 = 8;
        let r1 = 16;

        let a0_size = r0 * d_in;
        let b0_size = d_out * r0;
        let a1_size = r1 * d_in;
        let b1_size = d_out * r1;

        let a0_off = 0;
        let b0_off = a0_off + a0_size;
        let a1_off = b0_off + b0_size;
        let b1_off = a1_off + a1_size;
        let total_pool_size = b1_off + b1_size;

        let mut pool = vec![0.0f32; total_pool_size];
        // Populate A and B weights with test values
        for i in 0..total_pool_size {
            pool[i] = 0.1f32;
        }

        let desc0 = LoraAdapterDescriptor::new(101, r0, 16.0, a0_off, b0_off)?;
        let desc1 = LoraAdapterDescriptor::new(102, r1, 32.0, a1_off, b1_off)?;
        let adapters = vec![desc0, desc1];

        // Batch of 2 tokens: token 0 uses adapter 0, token 1 uses adapter 1
        let x_batch = vec![1.0f32; 2 * d_in];
        let token_adapters = vec![0, 1];
        let mut y_batch = vec![0.0f32; 2 * d_out];

        dispatcher.dispatch_bgmv(
            &x_batch,
            &pool,
            &adapters,
            &token_adapters,
            &mut y_batch,
        )?;

        // Verify outputs are computed
        for &val in &y_batch {
            assert!(val.is_finite());
            assert!(val > 0.0);
        }

        Ok(())
    }
}
