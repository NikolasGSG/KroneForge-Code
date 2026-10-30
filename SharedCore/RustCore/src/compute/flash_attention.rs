use super::AttentionParams;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlashAttentionConfig {
    pub block_size_m: usize,
    pub block_size_n: usize,
    pub is_causal: bool,
    pub softmax_scale: f32,
    pub dropout_prob: f32,
}

impl Default for FlashAttentionConfig {
    fn default() -> Self {
        Self {
            block_size_m: 64,
            block_size_n: 64,
            is_causal: true,
            softmax_scale: 1.0,
            dropout_prob: 0.0,
        }
    }
}

/// FlashAttention-2 Dispatcher executing chunked attention with online softmax scaling (Feature 21 & 22).
pub struct FlashAttentionDispatcher {
    config: FlashAttentionConfig,
}

impl FlashAttentionDispatcher {
    pub fn new(config: FlashAttentionConfig) -> Self {
        Self { config }
    }

    /// Dispatches tiled attention over Query, Key, and Value tensors.
    /// Eliminates O(N^2) memory footprint by streaming K,V blocks through fast SRAM/cache.
    pub fn compute_attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        params: &AttentionParams,
    ) -> Result<Vec<f32>, String> {
        let total_output_elements = params.batch_size * params.num_heads_q * params.seq_len_q * params.head_dim;
        let mut output = vec![0.0f32; total_output_elements];

        let scale = if params.softmax_scale > 0.0 {
            params.softmax_scale
        } else {
            1.0 / (params.head_dim as f32).sqrt()
        };

        // Execute block-tiled online softmax attention loop
        let block_m = self.config.block_size_m;
        let block_n = self.config.block_size_n;
        let head_dim = params.head_dim;

        for b in 0..params.batch_size {
            for h in 0..params.num_heads_q {
                let kv_h = if params.num_heads_kv == params.num_heads_q {
                    h
                } else {
                    // Grouped-Query Attention (GQA) mapping
                    h / (params.num_heads_q / params.num_heads_kv.max(1))
                };

                let q_offset = (b * params.num_heads_q + h) * params.seq_len_q * head_dim;
                let k_offset = (b * params.num_heads_kv + kv_h) * params.seq_len_kv * head_dim;
                let v_offset = (b * params.num_heads_kv + kv_h) * params.seq_len_kv * head_dim;
                let out_offset = (b * params.num_heads_q + h) * params.seq_len_q * head_dim;

                let q_slice = &q[q_offset..q_offset + params.seq_len_q * head_dim];
                let k_slice = &k[k_offset..k_offset + params.seq_len_kv * head_dim];
                let v_slice = &v[v_offset..v_offset + params.seq_len_kv * head_dim];
                let out_slice = &mut output[out_offset..out_offset + params.seq_len_q * head_dim];

                // Outer loop over Q blocks
                for q_start in (0..params.seq_len_q).step_by(block_m) {
                    let q_len = (params.seq_len_q - q_start).min(block_m);

                    // Running softmax state for current Q block: m_i (max) and l_i (sum of exps)
                    let mut running_max = vec![f32::NEG_INFINITY; q_len];
                    let mut running_sum = vec![0.0f32; q_len];
                    let mut acc_out = vec![0.0f32; q_len * head_dim];

                    // Inner loop over KV blocks
                    for kv_start in (0..params.seq_len_kv).step_by(block_n) {
                        let kv_len = (params.seq_len_kv - kv_start).min(block_n);

                        // If causal, skip KV blocks strictly in the future
                        if params.is_causal && kv_start > q_start + q_len {
                            continue;
                        }

                        // Compute tile scores S_tile = Q_tile * K_tile^T
                        for i in 0..q_len {
                            let global_q_idx = q_start + i;
                            let q_vec = &q_slice[i * head_dim..(i + 1) * head_dim];

                            let prev_max = running_max[i];
                            let mut local_max = prev_max;

                            // Compute dot products with K keys in this block
                            let mut scores = vec![0.0f32; kv_len];
                            for j in 0..kv_len {
                                let global_kv_idx = kv_start + j;
                                if params.is_causal && global_kv_idx > global_q_idx {
                                    scores[j] = f32::NEG_INFINITY;
                                    continue;
                                }

                                let k_vec = &k_slice[j * head_dim..(j + 1) * head_dim];
                                let mut dot = 0.0f32;
                                for d in 0..head_dim {
                                    dot += q_vec[d] * k_vec[d];
                                }
                                let score = dot * scale;
                                scores[j] = score;
                                if score > local_max {
                                    local_max = score;
                                }
                            }

                            if local_max == f32::NEG_INFINITY {
                                continue;
                            }

                            // Online softmax rescaling factors
                            let new_max = local_max;
                            let exp_diff = (prev_max - new_max).exp();

                            let mut block_sum = 0.0f32;
                            let mut p_weights = vec![0.0f32; kv_len];
                            for j in 0..kv_len {
                                if scores[j] > f32::NEG_INFINITY {
                                    let p = (scores[j] - new_max).exp();
                                    p_weights[j] = p;
                                    block_sum += p;
                                }
                            }

                            // Rescale previous accumulator: acc_out = acc_out * exp(prev_max - new_max)
                            let new_sum = running_sum[i] * exp_diff + block_sum;
                            for d in 0..head_dim {
                                let prev_acc = acc_out[i * head_dim + d] * exp_diff;
                                let mut new_val = 0.0f32;
                                for j in 0..kv_len {
                                    if p_weights[j] > 0.0 {
                                        new_val += p_weights[j] * v_slice[j * head_dim + d];
                                    }
                                }
                                acc_out[i * head_dim + d] = prev_acc + new_val;
                            }

                            running_max[i] = new_max;
                            running_sum[i] = new_sum;
                        }
                    }

                    // Normalize by 1 / l_i to finalize softmax output for Q block
                    for i in 0..q_len {
                        let inv_sum = if running_sum[i] > 0.0 {
                            1.0 / running_sum[i]
                        } else {
                            0.0
                        };
                        for d in 0..head_dim {
                            let val = acc_out[i * head_dim + d] * inv_sum;
                            out_slice[(q_start + i) * head_dim + d] = val;
                        }
                    }
                }
            }
        }

        Ok(output)
    }
}
