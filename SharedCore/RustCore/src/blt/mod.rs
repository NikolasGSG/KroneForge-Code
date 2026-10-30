//! Byte Latent Transformer (BLT) architecture components.
//!
//! Provides zero-BPE vocabulary byte-level segmentation, polynomial n-gram hash embeddings,
//! and bidirectional cross-attention bridging between local byte representations and latent global patches.

pub mod blt_entropy_patcher;
pub mod blt_ngram_hash_embedder;
pub mod blt_cross_attention_bridge;

pub use blt_entropy_patcher::{BltEntropyPatcher, BltEntropyPatcherConfig, BytePatch, BltError};
pub use blt_ngram_hash_embedder::{BltNgramHashEmbedder, NgramHashConfig};
pub use blt_cross_attention_bridge::{BltCrossAttentionBridge, CrossAttentionConfig};
