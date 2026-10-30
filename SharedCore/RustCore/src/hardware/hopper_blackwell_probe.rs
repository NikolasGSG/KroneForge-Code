//! Hopper and Blackwell GPU Architecture Probe for KroneForge v3.0.
//!
//! Provides deep hardware inspection for NVIDIA Hopper (SM 90 / 90a: H100, H200, GH200)
//! and NVIDIA Blackwell (SM 100 / 101: B100, B200, GB200, RTX 50-series) accelerators.
//! Inspects hardware features including Tensor Memory Accelerator (TMA),
//! Warpgroup GEMM (WGMMA), FP8 E4M3/E5M2 Tensor Cores, and Blackwell 5th-generation
//! NVFP4 micro-block tensor arithmetic.

use serde::{Deserialize, Serialize};
use std::process::Command;
use thiserror::Error;

/// Errors arising during Hopper/Blackwell hardware probing.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum HopperBlackwellProbeError {
    #[error("No compatible NVIDIA accelerator detected on host")]
    NoNvidiaGpuFound,

    #[error("Failed to parse compute capability string '{0}': invalid major.minor format")]
    InvalidComputeCapabilityFormat(String),

    #[error("Failed to execute probe command: {0}")]
    ExecutionFailure(String),

    #[error("Subsystem query returned invalid or truncated data")]
    TruncatedQueryData,
}

/// GPU architecture generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuArchGeneration {
    PreHopper,
    Hopper,
    Blackwell,
    Unknown,
}

/// Compute capability represented as major and minor versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ComputeCapability {
    pub major: u32,
    pub minor: u32,
}

impl ComputeCapability {
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    pub fn parse(s: &str) -> Result<Self, HopperBlackwellProbeError> {
        let trimmed = s.trim();
        let parts: Vec<&str> = trimmed.split('.').collect();
        if parts.len() != 2 {
            return Err(HopperBlackwellProbeError::InvalidComputeCapabilityFormat(
                trimmed.to_string(),
            ));
        }

        let major = parts[0]
            .parse::<u32>()
            .map_err(|_| HopperBlackwellProbeError::InvalidComputeCapabilityFormat(trimmed.to_string()))?;

        // Minor might contain suffix like "0a" (e.g. 9.0a)
        let minor_digits: String = parts[1].chars().take_while(|c| c.is_ascii_digit()).collect();
        let minor = minor_digits
            .parse::<u32>()
            .map_err(|_| HopperBlackwellProbeError::InvalidComputeCapabilityFormat(trimmed.to_string()))?;

        Ok(Self { major, minor })
    }

    pub const fn is_hopper_or_later(&self) -> bool {
        self.major >= 9
    }

    pub const fn is_blackwell_or_later(&self) -> bool {
        self.major >= 10
    }
}

/// Kernel recommendation based on hardware capability profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttentionKernelRecommendation {
    FlashAttention3Nvfp4,
    FlashAttention3Fp8,
    FlashAttention3Bf16,
    FlashAttention2Standard,
    CpuSimdFallback,
}

/// Comprehensive hardware capability descriptor for Hopper and Blackwell GPUs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HopperBlackwellCapabilities {
    pub device_name: String,
    pub arch: GpuArchGeneration,
    pub compute_capability: ComputeCapability,
    pub has_tma: bool,
    pub has_wgmma: bool,
    pub has_fp8_gemm: bool,
    pub has_nvfp4: bool,
    pub has_distributed_shared_memory: bool,
    pub has_threadblock_clusters: bool,
    pub max_shared_memory_per_sm_kb: usize,
    pub tensor_core_gen: u32,
    pub recommended_attention_kernel: AttentionKernelRecommendation,
}

/// Probes Hopper and Blackwell capabilities based on explicit compute capability and device name.
pub fn probe_from_compute_capability(
    cc: ComputeCapability,
    device_name: &str,
) -> HopperBlackwellCapabilities {
    let lower_name = device_name.to_ascii_lowercase();

    let (arch, has_tma, has_wgmma, has_fp8, has_nvfp4, has_dsmem, has_clusters, sm_mem_kb, tc_gen, rec) =
        if cc.major >= 10 || lower_name.contains("b100") || lower_name.contains("b200")
            || lower_name.contains("gb200") || lower_name.contains("blackwell")
            || lower_name.contains("rtx 50")
        {
            (
                GpuArchGeneration::Blackwell,
                true,
                true,
                true,
                true,
                true,
                true,
                256,
                5,
                AttentionKernelRecommendation::FlashAttention3Nvfp4,
            )
        } else if cc.major == 9 || lower_name.contains("h100") || lower_name.contains("h200")
            || lower_name.contains("gh200") || lower_name.contains("hopper")
        {
            (
                GpuArchGeneration::Hopper,
                true,
                true,
                true,
                false,
                true,
                true,
                228,
                4,
                AttentionKernelRecommendation::FlashAttention3Fp8,
            )
        } else if cc.major == 8 && cc.minor == 9 || lower_name.contains("4090") || lower_name.contains("4080") || lower_name.contains("l40") {
            (
                GpuArchGeneration::PreHopper,
                false,
                false,
                true,
                false,
                false,
                false,
                100,
                4,
                AttentionKernelRecommendation::FlashAttention3Bf16,
            )
        } else if cc.major >= 8 {
            (
                GpuArchGeneration::PreHopper,
                false,
                false,
                false,
                false,
                false,
                false,
                164,
                3,
                AttentionKernelRecommendation::FlashAttention2Standard,
            )
        } else {
            (
                GpuArchGeneration::PreHopper,
                false,
                false,
                false,
                false,
                false,
                false,
                64,
                if cc.major >= 7 { 2 } else { 0 },
                AttentionKernelRecommendation::CpuSimdFallback,
            )
        };

    HopperBlackwellCapabilities {
        device_name: device_name.to_string(),
        arch,
        compute_capability: cc,
        has_tma,
        has_wgmma,
        has_fp8_gemm: has_fp8,
        has_nvfp4,
        has_distributed_shared_memory: has_dsmem,
        has_threadblock_clusters: has_clusters,
        max_shared_memory_per_sm_kb: sm_mem_kb,
        tensor_core_gen: tc_gen,
        recommended_attention_kernel: rec,
    }
}

/// Executes a native hardware probe querying `nvidia-smi` or fallback system information.
pub fn probe_hopper_blackwell() -> Result<HopperBlackwellCapabilities, HopperBlackwellProbeError> {
    // 1. Attempt nvidia-smi query for GPU name and driver info
    let output_res = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output();

    if let Ok(output) = output_res {
        if output.status.success() {
            let stdout_str = String::from_utf8_lossy(&output.stdout);
            let first_line = stdout_str.lines().next().unwrap_or("").trim();
            if !first_line.is_empty() {
                let parts: Vec<&str> = first_line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 2 {
                    let name = parts[0];
                    let cc_str = parts[1];
                    let cc = ComputeCapability::parse(cc_str)?;
                    return Ok(probe_from_compute_capability(cc, name));
                } else if !parts.is_empty() {
                    let name = parts[0];
                    // Infer compute capability from well-known Hopper / Blackwell names
                    let cc = if name.contains("B200") || name.contains("B100") || name.contains("GB200") {
                        ComputeCapability::new(10, 0)
                    } else if name.contains("H100") || name.contains("H200") || name.contains("GH200") {
                        ComputeCapability::new(9, 0)
                    } else if name.contains("RTX 50") {
                        ComputeCapability::new(10, 0)
                    } else if name.contains("RTX 40") {
                        ComputeCapability::new(8, 9)
                    } else {
                        ComputeCapability::new(8, 0)
                    };
                    return Ok(probe_from_compute_capability(cc, name));
                }
            }
        }
    }

    // 2. Fallback check for simulated test environments or CPU fallback
    let fallback_cc = ComputeCapability::new(0, 0);
    Ok(probe_from_compute_capability(fallback_cc, "CPU Emulation (No NVIDIA GPU)"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_capability_parsing() {
        let cc = ComputeCapability::parse("9.0").unwrap_or_else(|_| ComputeCapability::new(0, 0));
        assert_eq!(cc.major, 9);
        assert_eq!(cc.minor, 0);
        assert!(cc.is_hopper_or_later());
        assert!(!cc.is_blackwell_or_later());

        let cc_b = ComputeCapability::parse("10.0").unwrap_or_else(|_| ComputeCapability::new(0, 0));
        assert_eq!(cc_b.major, 10);
        assert_eq!(cc_b.minor, 0);
        assert!(cc_b.is_hopper_or_later());
        assert!(cc_b.is_blackwell_or_later());
    }

    #[test]
    fn test_hopper_feature_flags() {
        let cc = ComputeCapability::new(9, 0);
        let caps = probe_from_compute_capability(cc, "NVIDIA H100 80GB HBM3");
        assert_eq!(caps.arch, GpuArchGeneration::Hopper);
        assert!(caps.has_tma);
        assert!(caps.has_wgmma);
        assert!(caps.has_fp8_gemm);
        assert!(!caps.has_nvfp4);
        assert_eq!(caps.tensor_core_gen, 4);
        assert_eq!(
            caps.recommended_attention_kernel,
            AttentionKernelRecommendation::FlashAttention3Fp8
        );
    }

    #[test]
    fn test_blackwell_feature_flags() {
        let cc = ComputeCapability::new(10, 0);
        let caps = probe_from_compute_capability(cc, "NVIDIA B200 SXM 192GB");
        assert_eq!(caps.arch, GpuArchGeneration::Blackwell);
        assert!(caps.has_tma);
        assert!(caps.has_wgmma);
        assert!(caps.has_fp8_gemm);
        assert!(caps.has_nvfp4);
        assert_eq!(caps.tensor_core_gen, 5);
        assert_eq!(
            caps.recommended_attention_kernel,
            AttentionKernelRecommendation::FlashAttention3Nvfp4
        );
    }

    #[test]
    fn test_ampere_feature_flags() {
        let cc = ComputeCapability::new(8, 0);
        let caps = probe_from_compute_capability(cc, "NVIDIA A100-SXM4-80GB");
        assert_eq!(caps.arch, GpuArchGeneration::PreHopper);
        assert!(!caps.has_tma);
        assert!(!caps.has_wgmma);
        assert!(!caps.has_nvfp4);
        assert_eq!(
            caps.recommended_attention_kernel,
            AttentionKernelRecommendation::FlashAttention2Standard
        );
    }
}
