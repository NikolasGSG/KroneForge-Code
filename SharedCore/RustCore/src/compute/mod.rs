pub mod flash_attention;
pub mod cuda_stream_pool;
pub mod quantized_gemm;
pub mod bf16_conversions;
pub mod layer_norm;
pub mod rope_embeddings;
pub mod swiglu_activations;
pub mod flash_attention_v3;
pub mod fa3_fp8_incoherent;
pub mod nvfp4_tensor_core;
pub mod tma_stream_scheduler;
pub mod mamba2_ssd_kernel;
pub mod associative_scan;
pub mod punica_bgmv;
pub mod slora_tensor_pool;

use serde::{Deserialize, Serialize};

pub use flash_attention::{FlashAttentionDispatcher, FlashAttentionConfig};
pub use cuda_stream_pool::{CudaStreamPool, StreamHandle};
pub use quantized_gemm::*;
pub use bf16_conversions::*;
pub use layer_norm::*;
pub use rope_embeddings::*;
pub use swiglu_activations::*;
pub use flash_attention_v3::{
    FlashAttentionV3Config, FlashAttentionV3Dispatcher, FlashAttentionV3Error,
    BufferStagingMode,
};
pub use fa3_fp8_incoherent::{
    Fa3Fp8Error, Fp8E4M3, IncoherentRotator, fast_walsh_hadamard_transform_inplace,
    quantize_to_fp8_e4m3, dequantize_from_fp8_e4m3,
};
pub use nvfp4_tensor_core::{
    Nvfp4Error, Nvfp4Tensor, float_to_fp4_e2m1, fp4_e2m1_to_float,
    MICRO_BLOCK_SIZE, FP4_MAX_VALUE,
};
pub use tma_stream_scheduler::{
    TmaAsyncBarrier, TmaPipelineScheduler, TmaSchedulerError, TmaStageStatus,
    TmaStageToken,
};
pub use mamba2_ssd_kernel::{
    Mamba2Config, Mamba2SsdEngine, Mamba2SsdError, MAMBA2_CHUNK_SIZE,
};
pub use associative_scan::{
    LinearRecurrenceTuple, ScanError, associative_scan_parallel,
    associative_scan_sequential,
};
pub use punica_bgmv::{
    LoraAdapterDescriptor, PunicaBgmvDispatcher, PunicaBgmvError,
};
pub use slora_tensor_pool::{
    PoolAdapterEntry, SloraPoolError, SloraTensorPool,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeBackendType {
    Cpu,
    Cuda,
    Metal,
    Rocm,
    Vulkan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorDataType {
    Fp32,
    Fp16,
    Bf16,
    Fp8,
    Int8,
    Int4,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorDescriptor {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub data_type: TensorDataType,
    pub element_count: usize,
}

impl TensorDescriptor {
    pub fn new(shape: Vec<usize>, data_type: TensorDataType) -> Self {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        let element_count = shape.iter().product();
        Self {
            shape,
            strides,
            data_type,
            element_count,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionParams {
    pub batch_size: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub head_dim: usize,
    pub seq_len_q: usize,
    pub seq_len_kv: usize,
    pub is_causal: bool,
    pub softmax_scale: f32,
}

/// Detects the highest-performing compute backend available on the host machine.
pub fn detect_preferred_backend() -> ComputeBackendType {
    #[cfg(feature = "cuda")]
    {
        return ComputeBackendType::Cuda;
    }

    #[cfg(feature = "metal")]
    {
        return ComputeBackendType::Metal;
    }

    #[cfg(feature = "rocm")]
    {
        return ComputeBackendType::Rocm;
    }

    #[cfg(target_os = "macos")]
    {
        if std::env::consts::ARCH == "aarch64" {
            return ComputeBackendType::Metal;
        }
    }

    ComputeBackendType::Cpu
}
