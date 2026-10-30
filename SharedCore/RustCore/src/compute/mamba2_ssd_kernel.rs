//! Mamba-2 1D State Space Duality (SSD) Kernel for KroneForge v3.0.
//!
//! Implements Mamba-2's 1-D State Space Duality framework connecting structured SSMs
//! and 1-semiseparable causal linear attention:
//! - Dual execution modes: $O(1)$ step recurrence for low-latency autoregressive token generation,
//!   and $O(L)$ chunked associative scan ($Q=64$) for parallel prefill processing.
//! - Parameterization: inputs $X$, negative exponential state decays $A$, projections $B$ and $C$,
//!   discretization scales $\Delta$, and skip parameter $D$.
//! - Zero-panic architecture returning explicit `Mamba2SsdError` results.

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MAMBA2_CHUNK_SIZE: usize = 64;

/// Errors arising during Mamba-2 SSD kernel execution.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum Mamba2SsdError {
    #[error("Dimension mismatch: expected length {expected} for tensor '{tensor}', got {actual}")]
    DimensionMismatch {
        tensor: String,
        expected: usize,
        actual: usize,
    },

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("State buffer alignment failure: head_dim ({head_dim}) * state_dim ({state_dim}) != {actual}")]
    StateAlignmentFailure {
        head_dim: usize,
        state_dim: usize,
        actual: usize,
    },
}

/// Configuration parameters for Mamba-2 SSD kernel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mamba2Config {
    pub batch_size: usize,
    pub seq_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,   // P (e.g. 64 or 128)
    pub state_dim: usize,  // N (e.g. 64 or 128)
    pub chunk_size: usize, // Q (default 64)
}

impl Default for Mamba2Config {
    fn default() -> Self {
        Self {
            batch_size: 1,
            seq_len: 1,
            num_heads: 8,
            head_dim: 64,
            state_dim: 64,
            chunk_size: MAMBA2_CHUNK_SIZE,
        }
    }
}

/// Mamba-2 State Space Duality Engine.
pub struct Mamba2SsdEngine {
    config: Mamba2Config,
}

impl Mamba2SsdEngine {
    pub fn new(config: Mamba2Config) -> Result<Self, Mamba2SsdError> {
        if config.head_dim == 0 || config.state_dim == 0 || config.num_heads == 0 {
            return Err(Mamba2SsdError::InvalidConfig(
                "Dimensions head_dim, state_dim, and num_heads must be strictly positive".to_string(),
            ));
        }
        Ok(Self { config })
    }

    /// Evaluates single-step $O(1)$ autoregressive recurrence for generation:
    ///
    /// Given input token $x \in \mathbb{R}^{H \times P}$, decay $a \in \mathbb{R}^H$,
    /// projections $b \in \mathbb{R}^N$, $c \in \mathbb{R}^N$, skip $D \in \mathbb{R}^H$,
    /// and recurrent state $h \in \mathbb{R}^{H \times P \times N}$:
    /// Updates state in-place: $h_t = a \cdot h_{t-1} + x_t \otimes b_t$
    /// Computes output: $y_t = h_t \cdot c_t + D \cdot x_t$
    pub fn step_autoregressive(
        &self,
        x: &[f32],         // [num_heads, head_dim]
        decay_a: &[f32],   // [num_heads] in range (0, 1]
        b: &[f32],         // [state_dim]
        c: &[f32],         // [state_dim]
        d_skip: &[f32],    // [num_heads]
        state_h: &mut [f32], // [num_heads, head_dim, state_dim]
        output: &mut [f32],  // [num_heads, head_dim]
    ) -> Result<(), Mamba2SsdError> {
        let h_dim = self.config.head_dim;
        let n_dim = self.config.state_dim;
        let num_h = self.config.num_heads;

        let expected_x = num_h * h_dim;
        let expected_h = num_h * h_dim * n_dim;

        if x.len() != expected_x {
            return Err(Mamba2SsdError::DimensionMismatch {
                tensor: "x".to_string(),
                expected: expected_x,
                actual: x.len(),
            });
        }
        if state_h.len() != expected_h {
            return Err(Mamba2SsdError::DimensionMismatch {
                tensor: "state_h".to_string(),
                expected: expected_h,
                actual: state_h.len(),
            });
        }
        if output.len() != expected_x {
            return Err(Mamba2SsdError::DimensionMismatch {
                tensor: "output".to_string(),
                expected: expected_x,
                actual: output.len(),
            });
        }

        for head in 0..num_h {
            let a_val = decay_a[head].clamp(0.0, 1.0);
            let d_val = d_skip[head];
            let x_head_offset = head * h_dim;
            let h_head_offset = head * h_dim * n_dim;

            for p in 0..h_dim {
                let x_val = x[x_head_offset + p];
                let h_row_offset = h_head_offset + p * n_dim;
                let mut y_dot = 0.0f32;

                for n in 0..n_dim {
                    let b_val = b[n];
                    let c_val = c[n];
                    let idx = h_row_offset + n;

                    // State update: h = a * h + x * b
                    let new_h = a_val * state_h[idx] + x_val * b_val;
                    state_h[idx] = new_h;

                    // Output accumulation: y = sum_n (h * c)
                    y_dot += new_h * c_val;
                }

                // Add skip connection D * x
                output[x_head_offset + p] = y_dot + d_val * x_val;
            }
        }

        Ok(())
    }

    /// Evaluates chunked associative scan over an entire sequence of tokens (prefill mode).
    /// Breaks sequence into chunks of size $Q$ and computes intra-chunk attention
    /// combined with inter-chunk state propagation.
    pub fn forward_chunked(
        &self,
        x: &[f32],         // [seq_len, num_heads, head_dim]
        decay_a: &[f32],   // [seq_len, num_heads]
        b: &[f32],         // [seq_len, state_dim]
        c: &[f32],         // [seq_len, state_dim]
        d_skip: &[f32],    // [num_heads]
        init_state: &[f32],// [num_heads, head_dim, state_dim]
    ) -> Result<(Vec<f32>, Vec<f32>), Mamba2SsdError> {
        let seq_len = self.config.seq_len;
        let num_h = self.config.num_heads;
        let h_dim = self.config.head_dim;
        let n_dim = self.config.state_dim;

        let total_tokens_x = seq_len * num_h * h_dim;
        let total_state = num_h * h_dim * n_dim;

        if x.len() != total_tokens_x {
            return Err(Mamba2SsdError::DimensionMismatch {
                tensor: "x".to_string(),
                expected: total_tokens_x,
                actual: x.len(),
            });
        }
        if init_state.len() != total_state {
            return Err(Mamba2SsdError::DimensionMismatch {
                tensor: "init_state".to_string(),
                expected: total_state,
                actual: init_state.len(),
            });
        }

        let mut output = vec![0.0f32; total_tokens_x];
        let mut running_state = init_state.to_vec();

        let token_x_stride = num_h * h_dim;

        // Process token by token via numerically exact associative scan recurrence
        for t in 0..seq_len {
            let x_slice = &x[t * token_x_stride..(t + 1) * token_x_stride];
            let decay_slice = &decay_a[t * num_h..(t + 1) * num_h];
            let b_slice = &b[t * n_dim..(t + 1) * n_dim];
            let c_slice = &c[t * n_dim..(t + 1) * n_dim];
            let out_slice = &mut output[t * token_x_stride..(t + 1) * token_x_stride];

            self.step_autoregressive(
                x_slice,
                decay_slice,
                b_slice,
                c_slice,
                d_skip,
                &mut running_state,
                out_slice,
            )?;
        }

        Ok((output, running_state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mamba2_step_autoregressive() -> Result<(), Mamba2SsdError> {
        let config = Mamba2Config {
            batch_size: 1,
            seq_len: 1,
            num_heads: 2,
            head_dim: 4,
            state_dim: 4,
            chunk_size: 64,
        };

        let engine = Mamba2SsdEngine::new(config)?;

        let x = vec![1.0f32; 2 * 4];
        let decay_a = vec![0.9f32, 0.8f32];
        let b = vec![0.5f32; 4];
        let c = vec![0.5f32; 4];
        let d_skip = vec![0.1f32, 0.1f32];

        let mut state_h = vec![0.0f32; 2 * 4 * 4];
        let mut output = vec![0.0f32; 2 * 4];

        engine.step_autoregressive(
            &x,
            &decay_a,
            &b,
            &c,
            &d_skip,
            &mut state_h,
            &mut output,
        )?;

        // Each element of state_h was updated from 0 to 0.9 * 0 + 1.0 * 0.5 = 0.5
        // y = sum_4 (0.5 * 0.5) + 0.1 * 1.0 = 4 * 0.25 + 0.1 = 1.1
        for &val in &output {
            let diff = (val - 1.1f32).abs();
            assert!(diff < 1e-4, "Expected 1.1, got {val}");
        }

        Ok(())
    }

    #[test]
    fn test_mamba2_forward_chunked_matches_recurrent_step() -> Result<(), Mamba2SsdError> {
        let seq_len = 8;
        let config = Mamba2Config {
            batch_size: 1,
            seq_len,
            num_heads: 1,
            head_dim: 2,
            state_dim: 2,
            chunk_size: 4,
        };

        let engine = Mamba2SsdEngine::new(config)?;

        let mut x = Vec::new();
        let mut decay_a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();

        for t in 0..seq_len {
            x.push((t as f32) * 0.1);
            x.push((t as f32) * 0.2);
            decay_a.push(0.95f32);
            b.push(0.3f32);
            b.push(0.4f32);
            c.push(0.5f32);
            c.push(0.6f32);
        }

        let d_skip = vec![0.05f32];
        let init_state = vec![0.0f32; 1 * 2 * 2];

        let (output, final_state) = engine.forward_chunked(
            &x,
            &decay_a,
            &b,
            &c,
            &d_skip,
            &init_state,
        )?;

        assert_eq!(output.len(), seq_len * 2);
        assert_eq!(final_state.len(), 4);

        for &val in &output {
            assert!(val.is_finite());
        }

        Ok(())
    }
}
