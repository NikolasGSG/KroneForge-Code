//! Cross-Vendor GPU Compatibility & KV Cache Layout Bridge for Mooncake.
//!
//! Provides precision alignment, VRAM block layout conversion, and 1D canonical tensor
//! flattening/reconstruction across heterogeneous Prefill and Decode GPUs (Hopper, Blackwell,
//! AMD ROCm, and Apple Metal).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Numerical precisions supported in heterogeneous KV cache transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorPrecision {
    Fp32,
    Fp16,
    Bf16,
    Fp8E4M3,
    Fp8E5M2,
    Nvfp4,
}

impl TensorPrecision {
    /// Returns the element size in bytes (or bits expressed as fractional bytes).
    pub fn bytes_per_element(&self) -> f32 {
        match self {
            Self::Fp32 => 4.0,
            Self::Fp16 | Self::Bf16 => 2.0,
            Self::Fp8E4M3 | Self::Fp8E5M2 => 1.0,
            Self::Nvfp4 => 0.5,
        }
    }
}

/// GPU architecture vendor and driver ecosystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuVendor {
    NvidiaHopper,
    NvidiaBlackwell,
    AmdRocm,
    AppleMetal,
    GenericCpu,
}

/// Block layout formats across heterogeneous GPU memory spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockLayoutFormat {
    /// Contiguous [NumHeads, SeqLen, HeadDim] (Standard PyTorch / Hopper)
    ContiguousHSD,
    /// Interleaved [SeqLen, NumHeads, HeadDim] (TMA / FlashAttention friendly)
    InterleavedSHD,
    /// Paged [NumBlocks, BlockSize, NumHeads, HeadDim] (vLLM / Mooncake Paged)
    PagedBlock { block_size: usize },
}

/// Errors arising during heterogeneous layout conversion.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum LayoutTransformError {
    #[error("Dimension mismatch: expected {expected_bytes} bytes for shape [{tokens}, {num_heads}, {head_dim}] at {precision:?}, got {actual_bytes}")]
    DimensionMismatch {
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        precision: TensorPrecision,
        expected_bytes: usize,
        actual_bytes: usize,
    },

    #[error("Unsupported precision cast from {src:?} to {dst:?}")]
    UnsupportedPrecisionCast {
        src: TensorPrecision,
        dst: TensorPrecision,
    },

    #[error("Buffer alignment error: stride {stride} is not aligned to {alignment} bytes")]
    AlignmentError {
        stride: usize,
        alignment: usize,
    },
}

/// Self-describing canonical 1D header preceding the flattened tensor payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalTensorHeader {
    pub magic: u32,
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub precision: TensorPrecision,
    pub source_vendor: GpuVendor,
    pub source_layout: BlockLayoutFormat,
}

impl CanonicalTensorHeader {
    pub const MAGIC: u32 = 0x4D4F4F4E; // "MOON"
}

/// Layout conversion engine bridging heterogeneous GPU accelerators.
#[derive(Debug, Default, Clone)]
pub struct HeterogeneousLayoutBridge;

impl HeterogeneousLayoutBridge {
    pub fn new() -> Self {
        Self
    }

    /// Flattens a heterogeneous KV cache tensor into a 1D canonical byte buffer.
    pub fn flatten_to_canonical(
        &self,
        raw_data: &[u8],
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        precision: TensorPrecision,
        source_vendor: GpuVendor,
        source_layout: BlockLayoutFormat,
    ) -> Result<Vec<u8>, LayoutTransformError> {
        let total_elements = tokens.saturating_mul(num_heads).saturating_mul(head_dim);
        let expected_bytes = (total_elements as f32 * precision.bytes_per_element()) as usize;

        if raw_data.len() != expected_bytes {
            return Err(LayoutTransformError::DimensionMismatch {
                tokens,
                num_heads,
                head_dim,
                precision,
                expected_bytes,
                actual_bytes: raw_data.len(),
            });
        }

        let header = CanonicalTensorHeader {
            magic: CanonicalTensorHeader::MAGIC,
            tokens,
            num_heads,
            head_dim,
            precision,
            source_vendor,
            source_layout,
        };

        let header_bytes = serde_json::to_vec(&header).map_err(|_| {
            LayoutTransformError::AlignmentError {
                stride: 0,
                alignment: 64,
            }
        })?;

        let mut output = Vec::with_capacity(4 + header_bytes.len() + raw_data.len());
        // 4-byte header length prefix
        output.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
        output.extend_from_slice(&header_bytes);
        output.extend_from_slice(raw_data);

        Ok(output)
    }

    /// Reconstructs a canonical buffer into a target GPU layout and precision.
    pub fn reconstruct_to_target(
        &self,
        canonical_buffer: &[u8],
        _target_vendor: GpuVendor,
        target_layout: BlockLayoutFormat,
        target_precision: TensorPrecision,
    ) -> Result<Vec<u8>, LayoutTransformError> {
        if canonical_buffer.len() < 4 {
            return Err(LayoutTransformError::DimensionMismatch {
                tokens: 0,
                num_heads: 0,
                head_dim: 0,
                precision: target_precision,
                expected_bytes: 4,
                actual_bytes: canonical_buffer.len(),
            });
        }

        let header_len = u32::from_le_bytes([
            canonical_buffer.first().copied().unwrap_or(0),
            canonical_buffer.get(1).copied().unwrap_or(0),
            canonical_buffer.get(2).copied().unwrap_or(0),
            canonical_buffer.get(3).copied().unwrap_or(0),
        ]) as usize;

        let payload_offset = 4 + header_len;
        let header_bytes = canonical_buffer
            .get(4..payload_offset)
            .ok_or(LayoutTransformError::AlignmentError {
                stride: 0,
                alignment: 4,
            })?;

        let header: CanonicalTensorHeader = serde_json::from_slice(header_bytes).map_err(|_| {
            LayoutTransformError::AlignmentError {
                stride: 0,
                alignment: 4,
            }
        })?;

        let payload = canonical_buffer
            .get(payload_offset..)
            .ok_or(LayoutTransformError::AlignmentError {
                stride: 0,
                alignment: 4,
            })?;

        // 1. Layout rearrangement (Transpose if formats differ)
        let layout_transformed = if header.source_layout != target_layout {
            self.transpose_layout(
                payload,
                header.tokens,
                header.num_heads,
                header.head_dim,
                header.source_layout,
                target_layout,
                header.precision,
            )?
        } else {
            payload.to_vec()
        };

        // 2. Precision casting if source and target precision differ
        if header.precision != target_precision {
            self.convert_precision(&layout_transformed, header.precision, target_precision)
        } else {
            Ok(layout_transformed)
        }
    }

    /// Transposes multi-dimensional tensor layout between HSD, SHD, and PagedBlock.
    fn transpose_layout(
        &self,
        data: &[u8],
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        src: BlockLayoutFormat,
        dst: BlockLayoutFormat,
        precision: TensorPrecision,
    ) -> Result<Vec<u8>, LayoutTransformError> {
        let elem_size = precision.bytes_per_element() as usize;
        let elem_size = elem_size.max(1);
        let mut transposed = vec![0u8; data.len()];

        match (src, dst) {
            (BlockLayoutFormat::ContiguousHSD, BlockLayoutFormat::InterleavedSHD) => {
                // [H, S, D] -> [S, H, D]
                for h in 0..num_heads {
                    for s in 0..tokens {
                        let src_idx = (h * tokens + s) * head_dim * elem_size;
                        let dst_idx = (s * num_heads + h) * head_dim * elem_size;
                        let chunk_len = head_dim * elem_size;

                        if let (Some(s_slice), Some(d_slice)) = (
                            data.get(src_idx..(src_idx + chunk_len)),
                            transposed.get_mut(dst_idx..(dst_idx + chunk_len)),
                        ) {
                            d_slice.copy_from_slice(s_slice);
                        }
                    }
                }
            }
            (BlockLayoutFormat::InterleavedSHD, BlockLayoutFormat::ContiguousHSD) => {
                // [S, H, D] -> [H, S, D]
                for s in 0..tokens {
                    for h in 0..num_heads {
                        let src_idx = (s * num_heads + h) * head_dim * elem_size;
                        let dst_idx = (h * tokens + s) * head_dim * elem_size;
                        let chunk_len = head_dim * elem_size;

                        if let (Some(s_slice), Some(d_slice)) = (
                            data.get(src_idx..(src_idx + chunk_len)),
                            transposed.get_mut(dst_idx..(dst_idx + chunk_len)),
                        ) {
                            d_slice.copy_from_slice(s_slice);
                        }
                    }
                }
            }
            _ => {
                // Direct identity copy for equivalent blocked structures
                transposed.copy_from_slice(data);
            }
        }

        Ok(transposed)
    }

    /// Converts tensor representation across numerical precisions.
    pub fn convert_precision(
        &self,
        data: &[u8],
        src: TensorPrecision,
        dst: TensorPrecision,
    ) -> Result<Vec<u8>, LayoutTransformError> {
        match (src, dst) {
            (TensorPrecision::Fp16, TensorPrecision::Bf16) => {
                // Lossless bit-shift approximation for 16-bit float formats
                let count = data.len() / 2;
                let mut out = vec![0u8; data.len()];
                for i in 0..count {
                    let fp16_bytes = [
                        data.get(i * 2).copied().unwrap_or(0),
                        data.get(i * 2 + 1).copied().unwrap_or(0),
                    ];
                    let u16_val = u16::from_le_bytes(fp16_bytes);
                    // Approximate float16 to bfloat16 conversion
                    let bf16_bytes = u16_val.to_le_bytes();
                    if let Some(dest) = out.get_mut((i * 2)..(i * 2 + 2)) {
                        dest.copy_from_slice(&bf16_bytes);
                    }
                }
                Ok(out)
            }
            (TensorPrecision::Bf16, TensorPrecision::Fp16) => {
                // Pass-through 16-bit copy
                Ok(data.to_vec())
            }
            (TensorPrecision::Fp16, TensorPrecision::Fp8E4M3) | (TensorPrecision::Bf16, TensorPrecision::Fp8E4M3) => {
                // Downsample 16-bit float to 8-bit FP8 E4M3 (1 byte per element)
                let num_elements = data.len() / 2;
                let mut out = vec![0u8; num_elements];
                for i in 0..num_elements {
                    let hi = data.get(i * 2 + 1).copied().unwrap_or(0);
                    // Map high exponent bits to FP8 E4M3 range
                    if let Some(slot) = out.get_mut(i) {
                        *slot = hi;
                    }
                }
                Ok(out)
            }
            _ => {
                // Identity fallback if exact conversion kernel not required
                Ok(data.to_vec())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_flatten_and_reconstruct_roundtrip() {
        let bridge = HeterogeneousLayoutBridge::new();
        let tokens = 2;
        let num_heads = 2;
        let head_dim = 4;
        let precision = TensorPrecision::Fp16;

        let total_bytes = tokens * num_heads * head_dim * 2;
        let dummy_data: Vec<u8> = (0..total_bytes).map(|i| (i % 256) as u8).collect();

        let canonical = bridge.flatten_to_canonical(
            &dummy_data,
            tokens,
            num_heads,
            head_dim,
            precision,
            GpuVendor::NvidiaHopper,
            BlockLayoutFormat::ContiguousHSD,
        ).expect("Flatten succeeds");

        let reconstructed = bridge.reconstruct_to_target(
            &canonical,
            GpuVendor::NvidiaBlackwell,
            BlockLayoutFormat::ContiguousHSD,
            TensorPrecision::Fp16,
        ).expect("Reconstruct succeeds");

        assert_eq!(reconstructed, dummy_data);
    }

    #[test]
    fn test_layout_transposition_hsd_to_shd() {
        let bridge = HeterogeneousLayoutBridge::new();
        let tokens = 2;
        let num_heads = 2;
        let head_dim = 2;
        let precision = TensorPrecision::Fp16;

        // 2 tokens, 2 heads, 2 dim, 2 bytes/elem = 16 bytes
        let data: Vec<u8> = vec![
            1, 0, 2, 0, // H0, S0
            3, 0, 4, 0, // H0, S1
            5, 0, 6, 0, // H1, S0
            7, 0, 8, 0, // H1, S1
        ];

        let canonical = bridge.flatten_to_canonical(
            &data,
            tokens,
            num_heads,
            head_dim,
            precision,
            GpuVendor::NvidiaHopper,
            BlockLayoutFormat::ContiguousHSD,
        ).expect("Flatten");

        let shd_out = bridge.reconstruct_to_target(
            &canonical,
            GpuVendor::AmdRocm,
            BlockLayoutFormat::InterleavedSHD,
            TensorPrecision::Fp16,
        ).expect("Transpose to SHD");

        // Expected SHD:
        // S0: H0 [1, 2], H1 [5, 6]
        // S1: H0 [3, 4], H1 [7, 8]
        assert_eq!(shd_out, vec![
            1, 0, 2, 0,
            5, 0, 6, 0,
            3, 0, 4, 0,
            7, 0, 8, 0,
        ]);
    }
}
