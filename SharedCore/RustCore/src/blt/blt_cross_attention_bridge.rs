//! Bi-directional multi-head cross-attention bridge for BLT (Byte Latent Transformer).
//!
//! Provides two-way information flow between local byte-level hidden states ($h_i \in \mathbb{R}^{d_{\text{byte}}}$)
//! and global latent patch representations ($p_j \in \mathbb{R}^{d_{\text{patch}}}$) using scaled dot-product attention.

use crate::blt::blt_entropy_patcher::BltError;
use serde::{Deserialize, Serialize};

/// Configuration for bi-directional BLT cross-attention bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossAttentionConfig {
    /// Number of attention heads (e.g. 4, 8).
    pub num_heads: usize,
    /// Byte hidden state dimension $d_{\text{byte}}$ (e.g. 256).
    pub d_byte: usize,
    /// Latent patch hidden state dimension $d_{\text{patch}}$ (e.g. 512).
    pub d_patch: usize,
    /// Per-head dimension $d_{\text{head}}$ (typically $d_{\text{patch}} / \text{num\_heads}$).
    pub d_head: usize,
    /// Receptive field context radius in bytes around each patch boundary (e.g. 16).
    pub context_radius: usize,
}

impl Default for CrossAttentionConfig {
    fn default() -> Self {
        Self {
            num_heads: 4,
            d_byte: 256,
            d_patch: 512,
            d_head: 128,
            context_radius: 16,
        }
    }
}

/// Linear projection weights and biases for attention transformations.
#[derive(Debug, Clone)]
struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    weight: Vec<f32>, // [out_dim, in_dim]
    bias: Vec<f32>,   // [out_dim]
}

impl LinearLayer {
    fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let total = in_dim.saturating_mul(out_dim);
        let mut weight = Vec::with_capacity(total);
        let mut state = seed;
        let scale = (2.0 / (in_dim + out_dim) as f32).sqrt();

        for _ in 0..total {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let val = ((state as f64 / u64::MAX as f64) * 2.0 - 1.0) as f32 * scale;
            weight.push(val);
        }

        let bias = vec![0.0_f32; out_dim];
        Self {
            in_dim,
            out_dim,
            weight,
            bias,
        }
    }

    fn forward(&self, input: &[f32], output: &mut [f32]) {
        for (row, b) in self.bias.iter().enumerate() {
            let row_offset = row * self.in_dim;
            let mut sum = *b;
            if let Some(w_slice) = self.weight.get(row_offset..(row_offset + self.in_dim)) {
                for (&x, &w) in input.iter().zip(w_slice.iter()) {
                    sum += x * w;
                }
            }
            if let Some(out_slot) = output.get_mut(row) {
                *out_slot = sum;
            }
        }
    }
}

/// Bi-directional cross-attention bridge between raw bytes and latent patches.
#[derive(Debug, Clone)]
pub struct BltCrossAttentionBridge {
    config: CrossAttentionConfig,
    // Byte-to-Patch projections (Queries = Patch, Keys/Values = Bytes)
    b2p_q: LinearLayer, // in: d_patch, out: num_heads * d_head
    b2p_k: LinearLayer, // in: d_byte,  out: num_heads * d_head
    b2p_v: LinearLayer, // in: d_byte,  out: num_heads * d_head
    b2p_out: LinearLayer, // in: num_heads * d_head, out: d_patch

    // Patch-to-Byte projections (Queries = Bytes, Keys/Values = Patches)
    p2b_q: LinearLayer, // in: d_byte,  out: num_heads * d_head
    p2b_k: LinearLayer, // in: d_patch, out: num_heads * d_head
    p2b_v: LinearLayer, // in: d_patch, out: num_heads * d_head
    p2b_out: LinearLayer, // in: num_heads * d_head, out: d_byte
}

impl BltCrossAttentionBridge {
    /// Creates and initializes the bidirectional cross-attention bridge.
    pub fn new(config: CrossAttentionConfig) -> Result<Self, BltError> {
        if config.num_heads == 0 {
            return Err(BltError::InvalidConfig("num_heads must be > 0".to_string()));
        }
        if config.d_byte == 0 || config.d_patch == 0 || config.d_head == 0 {
            return Err(BltError::InvalidConfig("Dimensions must be > 0".to_string()));
        }

        let proj_dim = config.num_heads * config.d_head;

        Ok(Self {
            b2p_q: LinearLayer::new(config.d_patch, proj_dim, 0x1111222233334444),
            b2p_k: LinearLayer::new(config.d_byte, proj_dim, 0x5555666677778888),
            b2p_v: LinearLayer::new(config.d_byte, proj_dim, 0x9999AAAABBBBCCCC),
            b2p_out: LinearLayer::new(proj_dim, config.d_patch, 0xDDDDEEEEFFFF0000),

            p2b_q: LinearLayer::new(config.d_byte, proj_dim, 0x0123456789ABCDEF),
            p2b_k: LinearLayer::new(config.d_patch, proj_dim, 0xFEDCBA9876543210),
            p2b_v: LinearLayer::new(config.d_patch, proj_dim, 0xA1B2C3D4E5F60718),
            p2b_out: LinearLayer::new(proj_dim, config.d_byte, 0x1807F6E5D4C3B2A1),
            config,
        })
    }

    /// Down-Projection (Byte-to-Patch): Pools local byte states into latent global patch states.
    ///
    /// - `patch_states`: Flat slice of shape `[num_patches, d_patch]`
    /// - `byte_states`: Flat slice of shape `[num_bytes, d_byte]`
    /// - `patch_bounds`: Slice of `(start_byte_idx, end_byte_idx)` pairs defining the byte span of each patch.
    pub fn forward_byte_to_patch(
        &self,
        patch_states: &[f32],
        byte_states: &[f32],
        patch_bounds: &[(usize, usize)],
    ) -> Result<Vec<f32>, BltError> {
        let num_patches = patch_bounds.len();
        if num_patches == 0 {
            return Err(BltError::EmptyInput);
        }
        let expected_patch_len = num_patches * self.config.d_patch;
        if patch_states.len() != expected_patch_len {
            return Err(BltError::DimensionMismatch {
                context: "forward_byte_to_patch patch_states".to_string(),
                expected: expected_patch_len,
                actual: patch_states.len(),
            });
        }

        let num_bytes = byte_states.len() / self.config.d_byte;
        let proj_dim = self.config.num_heads * self.config.d_head;
        let scale = 1.0 / (self.config.d_head as f32).sqrt();

        // Project all bytes to Keys and Values
        let mut k_bytes = vec![0.0_f32; num_bytes * proj_dim];
        let mut v_bytes = vec![0.0_f32; num_bytes * proj_dim];

        for i in 0..num_bytes {
            let b_start = i * self.config.d_byte;
            let b_slice = byte_states.get(b_start..(b_start + self.config.d_byte)).unwrap_or(&[]);
            let proj_start = i * proj_dim;
            if let Some(k_dest) = k_bytes.get_mut(proj_start..(proj_start + proj_dim)) {
                self.b2p_k.forward(b_slice, k_dest);
            }
            if let Some(v_dest) = v_bytes.get_mut(proj_start..(proj_start + proj_dim)) {
                self.b2p_v.forward(b_slice, v_dest);
            }
        }

        let mut output_patches = vec![0.0_f32; expected_patch_len];
        let mut q_buf = vec![0.0_f32; proj_dim];
        let mut attn_out_buf = vec![0.0_f32; proj_dim];
        let mut proj_out_buf = vec![0.0_f32; self.config.d_patch];

        for (p_idx, &(p_start, p_end)) in patch_bounds.iter().enumerate() {
            let patch_offset = p_idx * self.config.d_patch;
            let patch_slice = patch_states
                .get(patch_offset..(patch_offset + self.config.d_patch))
                .unwrap_or(&[]);

            // Project query
            self.b2p_q.forward(patch_slice, &mut q_buf);

            // Receptive field window with context radius
            let win_start = p_start.saturating_sub(self.config.context_radius);
            let win_end = (p_end + self.config.context_radius).min(num_bytes);
            let win_len = win_end.saturating_sub(win_start);

            if win_len == 0 {
                // Passthrough residual
                if let Some(out_slice) = output_patches.get_mut(patch_offset..(patch_offset + self.config.d_patch)) {
                    out_slice.copy_from_slice(patch_slice);
                }
                continue;
            }

            // Multi-head attention across the window
            attn_out_buf.fill(0.0);

            for h in 0..self.config.num_heads {
                let h_offset = h * self.config.d_head;
                let q_head = &q_buf[h_offset..(h_offset + self.config.d_head)];

                // Compute scores
                let mut scores = Vec::with_capacity(win_len);
                let mut max_score = f32::NEG_INFINITY;

                for byte_idx in win_start..win_end {
                    let k_offset = byte_idx * proj_dim + h_offset;
                    let k_head = &k_bytes[k_offset..(k_offset + self.config.d_head)];
                    let mut dot = 0.0_f32;
                    for (&q, &k) in q_head.iter().zip(k_head.iter()) {
                        dot += q * k;
                    }
                    let s = dot * scale;
                    if s > max_score {
                        max_score = s;
                    }
                    scores.push(s);
                }

                // Stable softmax
                let mut exp_sum = 0.0_f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_score).exp();
                    exp_sum += *s;
                }
                let inv_sum = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };

                // Value aggregation
                for (w_i, byte_idx) in (win_start..win_end).enumerate() {
                    let weight = scores.get(w_i).copied().unwrap_or(0.0) * inv_sum;
                    let v_offset = byte_idx * proj_dim + h_offset;
                    let v_head = &v_bytes[v_offset..(v_offset + self.config.d_head)];
                    for (out_slot, &v) in attn_out_buf[h_offset..(h_offset + self.config.d_head)]
                        .iter_mut()
                        .zip(v_head.iter())
                    {
                        *out_slot += weight * v;
                    }
                }
            }

            // Output projection
            self.b2p_out.forward(&attn_out_buf, &mut proj_out_buf);

            // Residual connection + LayerNorm
            if let Some(out_slice) = output_patches.get_mut(patch_offset..(patch_offset + self.config.d_patch)) {
                for (dest, (&res, &proj)) in out_slice.iter_mut().zip(patch_slice.iter().zip(proj_out_buf.iter())) {
                    *dest = res + proj;
                }
                Self::layer_norm(out_slice);
            }
        }

        Ok(output_patches)
    }

    /// Up-Projection (Patch-to-Byte): Distributes global latent patch context back to byte hidden states.
    ///
    /// - `byte_states`: Flat slice of shape `[num_bytes, d_byte]`
    /// - `patch_states`: Flat slice of shape `[num_patches, d_patch]`
    /// - `patch_bounds`: Slice of `(start_byte_idx, end_byte_idx)` pairs.
    pub fn forward_patch_to_byte(
        &self,
        byte_states: &[f32],
        patch_states: &[f32],
        patch_bounds: &[(usize, usize)],
    ) -> Result<Vec<f32>, BltError> {
        let num_bytes = byte_states.len() / self.config.d_byte;
        let num_patches = patch_bounds.len();
        if num_bytes == 0 || num_patches == 0 {
            return Err(BltError::EmptyInput);
        }

        let proj_dim = self.config.num_heads * self.config.d_head;
        let scale = 1.0 / (self.config.d_head as f32).sqrt();

        // Project patches to Keys and Values
        let mut k_patches = vec![0.0_f32; num_patches * proj_dim];
        let mut v_patches = vec![0.0_f32; num_patches * proj_dim];

        for p in 0..num_patches {
            let p_start = p * self.config.d_patch;
            let p_slice = patch_states.get(p_start..(p_start + self.config.d_patch)).unwrap_or(&[]);
            let proj_start = p * proj_dim;
            if let Some(k_dest) = k_patches.get_mut(proj_start..(proj_start + proj_dim)) {
                self.p2b_k.forward(p_slice, k_dest);
            }
            if let Some(v_dest) = v_patches.get_mut(proj_start..(proj_start + proj_dim)) {
                self.p2b_v.forward(p_slice, v_dest);
            }
        }

        let mut output_bytes = vec![0.0_f32; num_bytes * self.config.d_byte];
        let mut q_buf = vec![0.0_f32; proj_dim];
        let mut attn_out_buf = vec![0.0_f32; proj_dim];
        let mut proj_out_buf = vec![0.0_f32; self.config.d_byte];

        for b_idx in 0..num_bytes {
            let b_offset = b_idx * self.config.d_byte;
            let b_slice = byte_states.get(b_offset..(b_offset + self.config.d_byte)).unwrap_or(&[]);

            self.p2b_q.forward(b_slice, &mut q_buf);
            attn_out_buf.fill(0.0);

            for h in 0..self.config.num_heads {
                let h_offset = h * self.config.d_head;
                let q_head = &q_buf[h_offset..(h_offset + self.config.d_head)];

                let mut scores = Vec::with_capacity(num_patches);
                let mut max_score = f32::NEG_INFINITY;

                for p_idx in 0..num_patches {
                    let k_offset = p_idx * proj_dim + h_offset;
                    let k_head = &k_patches[k_offset..(k_offset + self.config.d_head)];
                    let mut dot = 0.0_f32;
                    for (&q, &k) in q_head.iter().zip(k_head.iter()) {
                        dot += q * k;
                    }
                    let s = dot * scale;
                    if s > max_score {
                        max_score = s;
                    }
                    scores.push(s);
                }

                let mut exp_sum = 0.0_f32;
                for s in scores.iter_mut() {
                    *s = (*s - max_score).exp();
                    exp_sum += *s;
                }
                let inv_sum = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };

                for (p_idx, &weight) in scores.iter().enumerate() {
                    let w = weight * inv_sum;
                    let v_offset = p_idx * proj_dim + h_offset;
                    let v_head = &v_patches[v_offset..(v_offset + self.config.d_head)];
                    for (out_slot, &v) in attn_out_buf[h_offset..(h_offset + self.config.d_head)]
                        .iter_mut()
                        .zip(v_head.iter())
                    {
                        *out_slot += w * v;
                    }
                }
            }

            self.p2b_out.forward(&attn_out_buf, &mut proj_out_buf);

            if let Some(out_slice) = output_bytes.get_mut(b_offset..(b_offset + self.config.d_byte)) {
                for (dest, (&res, &proj)) in out_slice.iter_mut().zip(b_slice.iter().zip(proj_out_buf.iter())) {
                    *dest = res + proj;
                }
                Self::layer_norm(out_slice);
            }
        }

        Ok(output_bytes)
    }

    fn layer_norm(vector: &mut [f32]) {
        let n = vector.len() as f32;
        if n == 0.0 {
            return;
        }
        let mean = vector.iter().sum::<f32>() / n;
        let variance = vector.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / n;
        let std_dev = (variance + 1e-5).sqrt();
        for x in vector.iter_mut() {
            *x = (*x - mean) / std_dev;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cross_attention_bridge_roundtrip() {
        let config = CrossAttentionConfig {
            num_heads: 2,
            d_byte: 32,
            d_patch: 64,
            d_head: 32,
            context_radius: 4,
        };
        let bridge = BltCrossAttentionBridge::new(config).expect("Valid bridge");

        let num_bytes = 16;
        let num_patches = 4;
        let patch_bounds = vec![(0, 4), (4, 8), (8, 12), (12, 16)];

        let byte_states = vec![0.5_f32; num_bytes * 32];
        let patch_states = vec![0.2_f32; num_patches * 64];

        // Test Byte-to-Patch
        let updated_patches = bridge
            .forward_byte_to_patch(&patch_states, &byte_states, &patch_bounds)
            .expect("Byte to patch succeeds");
        assert_eq!(updated_patches.len(), num_patches * 64);

        // Test Patch-to-Byte
        let updated_bytes = bridge
            .forward_patch_to_byte(&byte_states, &updated_patches, &patch_bounds)
            .expect("Patch to byte succeeds");
        assert_eq!(updated_bytes.len(), num_bytes * 32);
    }
}
