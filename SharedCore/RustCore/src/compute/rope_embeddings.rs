//! High-Throughput Vectorized Rotary Positional Embedding (RoPE) & YaRN Kernels.
//!
//! Implements:
//!   1. Standard Rotary Positional Embedding (RoPE) for Query and Key projection tensors
//!   2. YaRN (Yet another RoPE extensioN) frequency interpolation for ultra-long context windows
//!   3. Zero-allocation in-place rotation with precomputed sin/cos frequency tables
//! Preserves L2 norm invariants (norm-conserving orthogonal transformation).

use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RopeKernelError {
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: String,
    },
    OddHeadDimension(usize),
    PositionOutOfBounds {
        position: usize,
        max_seq_len: usize,
    },
    EmptyInput,
}

impl fmt::Display for RopeKernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, actual, context } => {
                write!(f, "Dimension mismatch in {context}: expected {expected}, got {actual}")
            }
            Self::OddHeadDimension(dim) => {
                write!(f, "Head dimension must be even for pairwise rotation, got {dim}")
            }
            Self::PositionOutOfBounds { position, max_seq_len } => {
                write!(f, "Position {position} exceeds precomputed max_seq_len {max_seq_len}")
            }
            Self::EmptyInput => write!(f, "Input tensor cannot be empty"),
        }
    }
}

impl std::error::Error for RopeKernelError {}

/// Configuration for RoPE and YaRN long-context scaling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeConfig {
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub base_theta: f32,
    pub scale_factor: f32,       // Context extension factor (e.g. 4.0 for 4k -> 16k)
    pub original_max_seq_len: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl Default for RopeConfig {
    fn default() -> Self {
        Self {
            head_dim: 128,
            max_seq_len: 32768,
            base_theta: 10000.0,
            scale_factor: 1.0,
            original_max_seq_len: 4096,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

/// Precomputed sinusoidal cache holding cos and sin tables for rapid tensor rotation.
#[derive(Debug, Clone)]
pub struct RopeCache {
    pub config: RopeConfig,
    // [max_seq_len, head_dim / 2]
    pub cos_table: Vec<f32>,
    pub sin_table: Vec<f32>,
}

impl RopeCache {
    /// Constructs precomputed tables across all positions and frequency bands.
    pub fn new(config: RopeConfig) -> Result<Self, RopeKernelError> {
        if config.head_dim % 2 != 0 {
            return Err(RopeKernelError::OddHeadDimension(config.head_dim));
        }

        let half_dim = config.head_dim / 2;
        let total_elements = config.max_seq_len * half_dim;
        let mut cos_table = vec![0.0f32; total_elements];
        let mut sin_table = vec![0.0f32; total_elements];

        // Compute base frequencies: theta_i = base^(-2i / dim)
        let mut inv_freq = vec![0.0f32; half_dim];
        for i in 0..half_dim {
            let exponent = (2 * i) as f32 / config.head_dim as f32;
            let freq = 1.0 / config.base_theta.powf(exponent);

            // Apply YaRN frequency interpolation if scale_factor > 1.0
            if config.scale_factor > 1.0 {
                let low = config.original_max_seq_len as f32 / config.beta_fast;
                let high = config.original_max_seq_len as f32 / config.beta_slow;
                let wavelength = 2.0 * std::f32::consts::PI / freq;

                let smoothed_freq = if wavelength < low {
                    freq
                } else if wavelength > high {
                    freq / config.scale_factor
                } else {
                    let alpha = (wavelength - low) / (high - low);
                    (1.0 - alpha) * freq + alpha * (freq / config.scale_factor)
                };
                inv_freq[i] = smoothed_freq;
            } else {
                inv_freq[i] = freq;
            }
        }

        // Fill precomputed table
        for pos in 0..config.max_seq_len {
            let row_offset = pos * half_dim;
            let pos_f = pos as f32;

            for i in 0..half_dim {
                let angle = pos_f * inv_freq[i];
                cos_table[row_offset + i] = angle.cos();
                sin_table[row_offset + i] = angle.sin();
            }
        }

        Ok(Self {
            config,
            cos_table,
            sin_table,
        })
    }

    /// Applies rotary embeddings in-place to tensor slice of shape [num_heads, head_dim]
    /// at a specific sequence position index.
    pub fn apply_rope_in_place(
        &self,
        tensor: &mut [f32],
        position: usize,
    ) -> Result<(), RopeKernelError> {
        if tensor.is_empty() {
            return Err(RopeKernelError::EmptyInput);
        }
        if position >= self.config.max_seq_len {
            return Err(RopeKernelError::PositionOutOfBounds {
                position,
                max_seq_len: self.config.max_seq_len,
            });
        }
        let head_dim = self.config.head_dim;
        if tensor.len() % head_dim != 0 {
            return Err(RopeKernelError::DimensionMismatch {
                expected: head_dim,
                actual: tensor.len() % head_dim,
                context: "tensor length must be a multiple of head_dim".to_string(),
            });
        }

        let half_dim = head_dim / 2;
        let num_heads = tensor.len() / head_dim;
        let table_offset = position * half_dim;

        let cos_row = &self.cos_table[table_offset..table_offset + half_dim];
        let sin_row = &self.sin_table[table_offset..table_offset + half_dim];

        for h in 0..num_heads {
            let head_slice = &mut tensor[h * head_dim..(h + 1) * head_dim];

            // Pairwise 2D rotation:
            // x0' = x0 * cos - x1 * sin
            // x1' = x0 * sin + x1 * cos
            for i in 0..half_dim {
                let idx0 = i;
                let idx1 = i + half_dim;

                let x0 = head_slice[idx0];
                let x1 = head_slice[idx1];
                let cos_val = cos_row[i];
                let sin_val = sin_row[i];

                head_slice[idx0] = x0 * cos_val - x1 * sin_val;
                head_slice[idx1] = x0 * sin_val + x1 * cos_val;
            }
        }

        Ok(())
    }

    /// Out-of-place variant computing rotated embeddings into destination buffer.
    pub fn apply_rope(
        &self,
        input: &[f32],
        output: &mut [f32],
        position: usize,
    ) -> Result<(), RopeKernelError> {
        if input.len() != output.len() {
            return Err(RopeKernelError::DimensionMismatch {
                expected: input.len(),
                actual: output.len(),
                context: "output slice must equal input length".to_string(),
            });
        }

        output.copy_from_slice(input);
        self.apply_rope_in_place(output, position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_norm_conservation() {
        let config = RopeConfig {
            head_dim: 8,
            max_seq_len: 128,
            base_theta: 10000.0,
            scale_factor: 1.0,
            original_max_seq_len: 128,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let cache = RopeCache::new(config).unwrap();

        let mut data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let orig_norm_sq: f32 = data.iter().map(|&x| x * x).sum();

        cache.apply_rope_in_place(&mut data, 42).unwrap();
        let rotated_norm_sq: f32 = data.iter().map(|&x| x * x).sum();

        // 2D rotations preserve Euclidean length (L2 norm)
        assert!(
            (orig_norm_sq - rotated_norm_sq).abs() < 1e-4,
            "Rotary embeddings must strictly conserve L2 norm"
        );
    }

    #[test]
    fn test_rope_identity_at_position_zero() {
        let config = RopeConfig {
            head_dim: 4,
            max_seq_len: 16,
            base_theta: 10000.0,
            scale_factor: 1.0,
            original_max_seq_len: 16,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let cache = RopeCache::new(config).unwrap();

        let mut data = vec![1.5, -2.5, 3.5, -4.5];
        let orig = data.clone();

        // At position 0, angle is 0 -> cos(0)=1, sin(0)=0 -> identity
        cache.apply_rope_in_place(&mut data, 0).unwrap();

        for (a, b) in data.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
