//! Rolling polynomial n-gram hash embedding engine for BLT (Byte Latent Transformer).
//!
//! Maps raw byte windows into dense structural representations across multi-scale
//! n-gram orders ($n \in \{3..8\}$) without requiring subword tokenization vocabularies.

use crate::blt::blt_entropy_patcher::{BltError, BytePatch};
use serde::{Deserialize, Serialize};

/// Configuration for rolling polynomial n-gram hash embedding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NgramHashConfig {
    /// Minimum n-gram order (typically 3).
    pub n_min: usize,
    /// Maximum n-gram order (typically 8).
    pub n_max: usize,
    /// Output dense embedding dimension $D_{\text{model}}$ (e.g. 256, 512, 1024).
    pub d_model: usize,
    /// Number of hash buckets for feature hashing (e.g. 4096 or 8192).
    pub num_buckets: usize,
    /// Random seed for hash initialization and projection weights.
    pub seed: u64,
}

impl Default for NgramHashConfig {
    fn default() -> Self {
        Self {
            n_min: 3,
            n_max: 8,
            d_model: 256,
            num_buckets: 4096,
            seed: 0x9E3779B97F4A7C15,
        }
    }
}

/// Rolling polynomial n-gram hash embedder producing dense vectors for raw bytes.
#[derive(Debug, Clone)]
pub struct BltNgramHashEmbedder {
    config: NgramHashConfig,
    /// Coprime polynomial bases per n-gram order: length = (n_max - n_min + 1)
    bases: Vec<u64>,
    /// Large prime moduli per n-gram order
    moduli: Vec<u64>,
    /// Precomputed projection matrix mapping hash buckets to `d_model`: shape = [num_buckets, d_model]
    projection_weights: Vec<f32>,
}

impl BltNgramHashEmbedder {
    /// Prime base generator for rolling polynomial hashes.
    const DEFAULT_BASES: [u64; 6] = [31, 37, 41, 43, 47, 53];
    const DEFAULT_MODULI: [u64; 6] = [
        1_000_000_007,
        1_000_000_009,
        1_000_000_021,
        1_000_000_033,
        1_000_000_087,
        1_000_000_093,
    ];

    /// Constructs and initializes the embedder with pseudo-random dense projection weights.
    pub fn new(config: NgramHashConfig) -> Result<Self, BltError> {
        if config.n_min < 1 {
            return Err(BltError::InvalidConfig("n_min must be >= 1".to_string()));
        }
        if config.n_max < config.n_min {
            return Err(BltError::InvalidConfig(
                "n_max must be >= n_min".to_string(),
            ));
        }
        if config.d_model == 0 {
            return Err(BltError::InvalidConfig("d_model must be > 0".to_string()));
        }
        if config.num_buckets == 0 {
            return Err(BltError::InvalidConfig("num_buckets must be > 0".to_string()));
        }

        let num_orders = config.n_max - config.n_min + 1;
        let mut bases = Vec::with_capacity(num_orders);
        let mut moduli = Vec::with_capacity(num_orders);

        for i in 0..num_orders {
            let base = Self::DEFAULT_BASES.get(i % Self::DEFAULT_BASES.len()).copied().unwrap_or(31);
            let modulus = Self::DEFAULT_MODULI.get(i % Self::DEFAULT_MODULI.len()).copied().unwrap_or(1_000_000_007);
            bases.push(base);
            moduli.push(modulus);
        }

        // Initialize pseudo-random projection weights deterministically using xorshift64
        let total_weights = config.num_buckets.saturating_mul(config.d_model);
        let mut projection_weights = Vec::with_capacity(total_weights);
        let mut state = config.seed;
        let scale = (1.0 / (config.num_buckets as f32).sqrt()).min(0.1);

        for _ in 0..total_weights {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Map u64 to uniform [-1.0, 1.0]
            let val = ((state as f64 / u64::MAX as f64) * 2.0 - 1.0) as f32 * scale;
            projection_weights.push(val);
        }

        Ok(Self {
            config,
            bases,
            moduli,
            projection_weights,
        })
    }

    /// Computes multi-scale polynomial rolling hashes across all window sizes $n \in [n_{\min}, n_{\max}]$.
    pub fn compute_rolling_hashes(&self, bytes: &[u8]) -> Vec<u64> {
        let mut all_hashes = Vec::new();
        let total_len = bytes.len();

        for (idx, n) in (self.config.n_min..=self.config.n_max).enumerate() {
            if total_len < n {
                continue;
            }

            let base = self.bases.get(idx).copied().unwrap_or(31);
            let modulus = self.moduli.get(idx).copied().unwrap_or(1_000_000_007);

            // Calculate base^(n-1) % modulus for rolling removal
            let mut highest_power = 1u64;
            for _ in 0..(n - 1) {
                highest_power = (highest_power * base) % modulus;
            }

            // Compute initial window hash
            let mut current_hash = 0u64;
            for j in 0..n {
                let b = bytes.get(j).copied().unwrap_or(0) as u64;
                current_hash = (current_hash * base + b) % modulus;
            }
            all_hashes.push(current_hash);

            // Roll window across sequence
            for i in 1..=(total_len - n) {
                let prev_b = bytes.get(i - 1).copied().unwrap_or(0) as u64;
                let new_b = bytes.get(i + n - 1).copied().unwrap_or(0) as u64;

                let removed = (prev_b * highest_power) % modulus;
                let shifted = if current_hash >= removed {
                    (current_hash - removed) % modulus
                } else {
                    (current_hash + modulus - removed) % modulus
                };

                current_hash = (shifted * base + new_b) % modulus;
                all_hashes.push(current_hash);
            }
        }

        all_hashes
    }

    /// Embeds a single byte window into a dense representation vector of dimension `d_model`.
    pub fn embed_byte_window(&self, window: &[u8]) -> Result<Vec<f32>, BltError> {
        if window.is_empty() {
            return Err(BltError::EmptyInput);
        }

        let hashes = self.compute_rolling_hashes(window);
        let mut embedding = vec![0.0_f32; self.config.d_model];

        if hashes.is_empty() {
            // Window smaller than n_min: fall back to unigram byte accumulation
            for (pos, &b) in window.iter().enumerate() {
                let bucket = (b as usize).wrapping_add(pos * 31) % self.config.num_buckets;
                self.accumulate_bucket(bucket, 1.0, &mut embedding)?;
            }
        } else {
            // Feature hashing with sign hashing (Murmur64 hash)
            let hash_count = hashes.len() as f32;
            let norm_weight = 1.0 / hash_count.sqrt().max(1.0);

            for &h in &hashes {
                let bucket = (h as usize) % self.config.num_buckets;
                // Sign hash from higher bits
                let sign = if (h >> 32) & 1 == 0 { 1.0_f32 } else { -1.0_f32 };
                self.accumulate_bucket(bucket, sign * norm_weight, &mut embedding)?;
            }
        }

        // Layer Normalization on the embedded representation
        self.apply_layer_norm(&mut embedding);

        Ok(embedding)
    }

    /// Accumulates projection weights for a given bucket into output vector.
    fn accumulate_bucket(
        &self,
        bucket: usize,
        weight: f32,
        output: &mut [f32],
    ) -> Result<(), BltError> {
        let offset = bucket * self.config.d_model;
        let proj_slice = self
            .projection_weights
            .get(offset..(offset + self.config.d_model))
            .ok_or_else(|| BltError::BoundsExceeded {
                index: offset + self.config.d_model,
                len: self.projection_weights.len(),
            })?;

        for (o, &p) in output.iter_mut().zip(proj_slice.iter()) {
            *o += p * weight;
        }

        Ok(())
    }

    /// Applies in-place LayerNorm ($\mu = 0, \sigma^2 = 1$).
    fn apply_layer_norm(&self, vector: &mut [f32]) {
        let n = vector.len() as f32;
        if n == 0.0 {
            return;
        }

        let mean = vector.iter().sum::<f32>() / n;
        let variance = vector
            .iter()
            .map(|&x| (x - mean) * (x - mean))
            .sum::<f32>()
            / n;
        let std_dev = (variance + 1e-8).sqrt();

        for x in vector.iter_mut() {
            *x = (*x - mean) / std_dev;
        }
    }

    /// Embeds a discrete `BytePatch` into a dense patch embedding.
    pub fn embed_patch(&self, patch: &BytePatch) -> Result<Vec<f32>, BltError> {
        self.embed_byte_window(&patch.bytes)
    }

    /// Embeds a sequence of `BytePatch`es into a batch of dense embeddings.
    pub fn embed_patches(&self, patches: &[BytePatch]) -> Result<Vec<Vec<f32>>, BltError> {
        let mut results = Vec::with_capacity(patches.len());
        for p in patches {
            results.push(self.embed_patch(p)?);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ngram_embedder_creation() {
        let config = NgramHashConfig {
            n_min: 3,
            n_max: 6,
            d_model: 128,
            num_buckets: 1024,
            seed: 42,
        };
        let embedder = BltNgramHashEmbedder::new(config).expect("Valid config");
        assert_eq!(embedder.bases.len(), 4);
    }

    #[test]
    fn test_rolling_hash_calculation() {
        let config = NgramHashConfig {
            n_min: 3,
            n_max: 4,
            d_model: 64,
            num_buckets: 512,
            seed: 12345,
        };
        let embedder = BltNgramHashEmbedder::new(config).expect("Valid");
        let bytes = b"HelloWorld123";

        let hashes = embedder.compute_rolling_hashes(bytes);
        assert!(!hashes.is_empty());

        // Verify window counts: for len=13, n=3 has 13-3+1 = 11, n=4 has 13-4+1 = 10, total = 21
        assert_eq!(hashes.len(), 11 + 10);
    }

    #[test]
    fn test_embed_patch_layernorm_properties() {
        let config = NgramHashConfig {
            n_min: 3,
            n_max: 5,
            d_model: 128,
            num_buckets: 1024,
            seed: 999,
        };
        let embedder = BltNgramHashEmbedder::new(config).expect("Valid");

        let patch = BytePatch {
            patch_id: 0,
            start_byte_idx: 0,
            length: 12,
            bytes: b"tensor_flow_".to_vec(),
            avg_entropy: 2.1,
            boundary_entropy: 3.4,
        };

        let embedding = embedder.embed_patch(&patch).expect("Embedding succeeds");
        assert_eq!(embedding.len(), 128);

        // Verify LayerNorm: mean ≈ 0, variance ≈ 1
        let mean = embedding.iter().sum::<f32>() / 128.0;
        let variance = embedding.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / 128.0;

        assert!(mean.abs() < 1e-4, "Mean should be approx 0, got {}", mean);
        assert!((variance - 1.0).abs() < 0.05, "Variance should be approx 1, got {}", variance);
    }
}
