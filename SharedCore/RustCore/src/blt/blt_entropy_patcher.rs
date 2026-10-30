//! Local byte-level Shannon entropy estimator and dynamic patcher for BLT (Byte Latent Transformer).
//!
//! Replaces subword/BPE tokenization by segmenting raw byte streams into variable-length
//! latent patches wherever conditional next-byte Shannon entropy $H(b_i \mid b_{<i}) > \tau_H$.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

/// Errors arising during Byte Latent Transformer operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum BltError {
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Input buffer is empty")]
    EmptyInput,

    #[error("Dimension mismatch: expected {expected}, got {actual} for '{context}'")]
    DimensionMismatch {
        context: String,
        expected: usize,
        actual: usize,
    },

    #[error("Buffer bounds exceeded: index {index} out of range [0, {len})")]
    BoundsExceeded {
        index: usize,
        len: usize,
    },
}

/// Configuration parameters for entropy-based dynamic byte patching.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BltEntropyPatcherConfig {
    /// Conditional entropy threshold $\tau_H$ in bits (typically 2.0 to 4.5).
    pub threshold_tau: f32,
    /// Minimum allowed patch size in bytes (e.g., 2).
    pub min_patch_size: usize,
    /// Maximum allowed patch size in bytes (e.g., 32 or 64).
    pub max_patch_size: usize,
    /// Context window length for conditional n-gram probability modeling (e.g., 3 or 4).
    pub context_order: usize,
    /// Additive smoothing constant (Laplace / Lidstone) for n-gram distributions.
    pub smoothing_alpha: f32,
}

impl Default for BltEntropyPatcherConfig {
    fn default() -> Self {
        Self {
            threshold_tau: 2.25,
            min_patch_size: 2,
            max_patch_size: 32,
            context_order: 3,
            smoothing_alpha: 0.05,
        }
    }
}

/// A variable-length latent byte patch produced by entropy segmentation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BytePatch {
    pub patch_id: usize,
    pub start_byte_idx: usize,
    pub length: usize,
    pub bytes: Vec<u8>,
    pub avg_entropy: f32,
    pub boundary_entropy: f32,
}

/// Local byte-level Shannon entropy estimator and dynamic segmenter.
#[derive(Debug, Clone)]
pub struct BltEntropyPatcher {
    config: BltEntropyPatcherConfig,
    /// Pre-populated n-gram conditional frequency transitions: (context_bytes) -> (byte_counts, total_context_count)
    ngram_transitions: HashMap<Vec<u8>, (HashMap<u8, u32>, u32)>,
    /// Global unigram distribution fallback: byte -> count
    unigram_counts: [u32; 256],
    total_unigram_count: u64,
}

impl BltEntropyPatcher {
    /// Constructs a new `BltEntropyPatcher` validating configuration bounds.
    pub fn new(config: BltEntropyPatcherConfig) -> Result<Self, BltError> {
        if config.min_patch_size == 0 {
            return Err(BltError::InvalidConfig("min_patch_size must be >= 1".to_string()));
        }
        if config.max_patch_size < config.min_patch_size {
            return Err(BltError::InvalidConfig(
                "max_patch_size must be >= min_patch_size".to_string(),
            ));
        }
        if config.threshold_tau <= 0.0 {
            return Err(BltError::InvalidConfig(
                "threshold_tau must be strictly positive".to_string(),
            ));
        }
        if config.smoothing_alpha <= 0.0 {
            return Err(BltError::InvalidConfig(
                "smoothing_alpha must be strictly positive".to_string(),
            ));
        }

        // Initialize uniform unigram counts
        let mut patcher = Self {
            config,
            ngram_transitions: HashMap::new(),
            unigram_counts: [1; 256],
            total_unigram_count: 256,
        };

        // Bootstrap basic language/code patterns for reasonable baseline entropy
        patcher.bootstrap_priors();
        Ok(patcher)
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &BltEntropyPatcherConfig {
        &self.config
    }

    /// Seeds prior distribution to ensure realistic non-trivial entropy estimations.
    fn bootstrap_priors(&mut self) {
        let sample_corpus = b"The quick brown fox jumps over the lazy dog. \
                              fn main() { let x = 42; println!(\"{}\", x); } \
                              SELECT * FROM users WHERE status = 'active'; \
                              {\"key\": \"value\", \"count\": [1, 2, 3]}";
        self.learn_distribution(sample_corpus);
    }

    /// Updates internal n-gram transition counts from training or background corpus.
    pub fn learn_distribution(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }

        for &b in data {
            let idx = b as usize;
            if let Some(cnt) = self.unigram_counts.get_mut(idx) {
                *cnt = cnt.saturating_add(1);
                self.total_unigram_count = self.total_unigram_count.saturating_add(1);
            }
        }

        let order = self.config.context_order;
        if data.len() <= order {
            return;
        }

        for i in 0..(data.len() - order) {
            if let Some(ctx_slice) = data.get(i..(i + order)) {
                let next_byte = match data.get(i + order) {
                    Some(&b) => b,
                    None => break,
                };

                let entry = self
                    .ngram_transitions
                    .entry(ctx_slice.to_vec())
                    .or_insert_with(|| (HashMap::new(), 0));

                let byte_cnt = entry.0.entry(next_byte).or_insert(0);
                *byte_cnt = byte_cnt.saturating_add(1);
                entry.1 = entry.1.saturating_add(1);
            }
        }
    }

    /// Estimates conditional Shannon entropy $H(b_i \mid b_{i-k..i-1})$ in bits.
    pub fn estimate_conditional_entropy(&self, context: &[u8]) -> f32 {
        let order = self.config.context_order;
        let effective_ctx = if context.len() >= order {
            let start = context.len() - order;
            match context.get(start..) {
                Some(s) => s,
                None => context,
            }
        } else {
            context
        };

        let alpha = self.config.smoothing_alpha as f64;
        let vocab_size = 256.0_f64;

        if let Some((counts, total)) = self.ngram_transitions.get(effective_ctx) {
            let denom = (*total as f64) + alpha * vocab_size;
            let mut entropy = 0.0_f64;

            for b in 0..=255u8 {
                let cnt = counts.get(&b).copied().unwrap_or(0) as f64;
                let prob = (cnt + alpha) / denom;
                if prob > 0.0 {
                    entropy -= prob * prob.log2();
                }
            }

            crate::proof_assert!(entropy >= 0.0, "Entropy cannot be negative");
            entropy as f32
        } else {
            // Fall back to smoothed unigram distribution
            let denom = (self.total_unigram_count as f64) + alpha * vocab_size;
            let mut entropy = 0.0_f64;

            for &cnt in &self.unigram_counts {
                let prob = ((cnt as f64) + alpha) / denom;
                if prob > 0.0 {
                    entropy -= prob * prob.log2();
                }
            }

            crate::proof_assert!(entropy >= 0.0, "Entropy cannot be negative");
            entropy as f32
        }
    }

    /// Segments raw byte slice into discrete `BytePatch`es using dynamic entropy spikes.
    pub fn segment(&self, raw_bytes: &[u8]) -> Result<Vec<BytePatch>, BltError> {
        if raw_bytes.is_empty() {
            return Err(BltError::EmptyInput);
        }

        let mut patches = Vec::new();
        let mut patch_id = 0;
        let mut current_patch_start = 0;
        let mut accumulated_entropy = 0.0_f32;
        let total_bytes = raw_bytes.len();

        for i in 0..total_bytes {
            let current_patch_len = i - current_patch_start + 1;

            // Extract context preceding byte i
            let ctx_start = i.saturating_sub(self.config.context_order);
            let ctx = raw_bytes.get(ctx_start..i).unwrap_or(&[]);
            let h_i = self.estimate_conditional_entropy(ctx);
            accumulated_entropy += h_i;

            let is_last_byte = i + 1 == total_bytes;
            let hit_entropy_spike = h_i > self.config.threshold_tau
                && current_patch_len >= self.config.min_patch_size;
            let hit_max_size = current_patch_len >= self.config.max_patch_size;

            if is_last_byte || hit_entropy_spike || hit_max_size {
                let patch_bytes = raw_bytes
                    .get(current_patch_start..=i)
                    .ok_or(BltError::BoundsExceeded {
                        index: i,
                        len: total_bytes,
                    })?
                    .to_vec();

                let avg_h = accumulated_entropy / (current_patch_len as f32);

                patches.push(BytePatch {
                    patch_id,
                    start_byte_idx: current_patch_start,
                    length: current_patch_len,
                    bytes: patch_bytes,
                    avg_entropy: avg_h,
                    boundary_entropy: h_i,
                });

                patch_id = patch_id.saturating_add(1);
                current_patch_start = i + 1;
                accumulated_entropy = 0.0;
            }
        }

        Ok(patches)
    }
}

/// Stateful incremental patcher for streaming byte ingestion.
#[derive(Debug, Clone)]
pub struct BltStreamingPatcher {
    patcher: BltEntropyPatcher,
    buffer: Vec<u8>,
    rolling_context: Vec<u8>,
    patch_counter: usize,
    global_byte_offset: usize,
    accumulated_entropy: f32,
}

impl BltStreamingPatcher {
    /// Creates a new streaming patcher wrapping the entropy segmenter.
    pub fn new(patcher: BltEntropyPatcher) -> Self {
        Self {
            patcher,
            buffer: Vec::new(),
            rolling_context: Vec::new(),
            patch_counter: 0,
            global_byte_offset: 0,
            accumulated_entropy: 0.0,
        }
    }

    /// Feeds a single byte into the streaming engine, emitting a `BytePatch` if a boundary is reached.
    pub fn feed_byte(&mut self, byte: u8) -> Option<BytePatch> {
        let entropy = self
            .patcher
            .estimate_conditional_entropy(&self.rolling_context);
        self.accumulated_entropy += entropy;
        self.buffer.push(byte);

        // Update rolling context
        self.rolling_context.push(byte);
        if self.rolling_context.len() > self.patcher.config().context_order {
            self.rolling_context.remove(0);
        }

        let cur_len = self.buffer.len();
        let hit_spike = entropy > self.patcher.config().threshold_tau
            && cur_len >= self.patcher.config().min_patch_size;
        let hit_max = cur_len >= self.patcher.config().max_patch_size;

        if hit_spike || hit_max {
            let start_idx = self.global_byte_offset;
            let patch_bytes = std::mem::take(&mut self.buffer);
            let avg_h = self.accumulated_entropy / (cur_len as f32);

            let patch = BytePatch {
                patch_id: self.patch_counter,
                start_byte_idx: start_idx,
                length: cur_len,
                bytes: patch_bytes,
                avg_entropy: avg_h,
                boundary_entropy: entropy,
            };

            self.patch_counter = self.patch_counter.saturating_add(1);
            self.global_byte_offset = self.global_byte_offset.saturating_add(cur_len);
            self.accumulated_entropy = 0.0;
            Some(patch)
        } else {
            None
        }
    }

    /// Flushes any remaining bytes in the buffer into a final `BytePatch`.
    pub fn flush(&mut self) -> Option<BytePatch> {
        if self.buffer.is_empty() {
            return None;
        }

        let cur_len = self.buffer.len();
        let start_idx = self.global_byte_offset;
        let patch_bytes = std::mem::take(&mut self.buffer);
        let avg_h = if cur_len > 0 {
            self.accumulated_entropy / (cur_len as f32)
        } else {
            0.0
        };

        let patch = BytePatch {
            patch_id: self.patch_counter,
            start_byte_idx: start_idx,
            length: cur_len,
            bytes: patch_bytes,
            avg_entropy: avg_h,
            boundary_entropy: avg_h,
        };

        self.patch_counter = self.patch_counter.saturating_add(1);
        self.global_byte_offset = self.global_byte_offset.saturating_add(cur_len);
        self.accumulated_entropy = 0.0;
        Some(patch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_patcher_config_validation() {
        let invalid_min = BltEntropyPatcherConfig {
            min_patch_size: 0,
            ..Default::default()
        };
        assert!(BltEntropyPatcher::new(invalid_min).is_err());

        let invalid_max = BltEntropyPatcherConfig {
            min_patch_size: 16,
            max_patch_size: 8,
            ..Default::default()
        };
        assert!(BltEntropyPatcher::new(invalid_max).is_err());

        let valid = BltEntropyPatcherConfig::default();
        assert!(BltEntropyPatcher::new(valid).is_ok());
    }

    #[test]
    fn test_entropy_segmentation_bounds() {
        let config = BltEntropyPatcherConfig {
            threshold_tau: 2.0,
            min_patch_size: 3,
            max_patch_size: 12,
            context_order: 2,
            smoothing_alpha: 0.1,
        };
        let patcher = BltEntropyPatcher::new(config).expect("Valid patcher");
        let sample = b"Rust is a systems programming language that runs blazingly fast.";

        let patches = patcher.segment(sample).expect("Segmentation succeeds");
        assert!(!patches.is_empty());

        let mut reconstructed = Vec::new();
        for p in &patches {
            assert!(p.length >= 1);
            assert!(p.length <= 12);
            assert_eq!(p.length, p.bytes.len());
            reconstructed.extend_from_slice(&p.bytes);
        }
        assert_eq!(reconstructed, sample);
    }

    #[test]
    fn test_streaming_patcher_consistency() {
        let config = BltEntropyPatcherConfig {
            threshold_tau: 1.5,
            min_patch_size: 2,
            max_patch_size: 8,
            context_order: 2,
            smoothing_alpha: 0.05,
        };
        let patcher = BltEntropyPatcher::new(config).expect("Valid patcher");
        let mut stream = BltStreamingPatcher::new(patcher);

        let data = b"const VALUE: u64 = 0xDEADBEEF;";
        let mut streamed_patches = Vec::new();

        for &byte in data {
            if let Some(p) = stream.feed_byte(byte) {
                streamed_patches.push(p);
            }
        }
        if let Some(final_p) = stream.flush() {
            streamed_patches.push(final_p);
        }

        let mut reconstructed = Vec::new();
        for p in &streamed_patches {
            reconstructed.extend_from_slice(&p.bytes);
        }
        assert_eq!(reconstructed, data);
    }

    #[test]
    fn test_empty_input_error() {
        let patcher = BltEntropyPatcher::new(BltEntropyPatcherConfig::default()).expect("Valid");
        assert_eq!(patcher.segment(&[]), Err(BltError::EmptyInput));
    }
}
