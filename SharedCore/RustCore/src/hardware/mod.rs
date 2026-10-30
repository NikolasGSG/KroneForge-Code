pub mod gpu_detect;
pub mod numa;
pub mod hopper_blackwell_probe;

pub use numa::{NumaNode, NumaTopology};
pub use hopper_blackwell_probe::{
    ComputeCapability, GpuArchGeneration, HopperBlackwellCapabilities,
    HopperBlackwellProbeError, AttentionKernelRecommendation,
    probe_from_compute_capability, probe_hopper_blackwell,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::process::Command;
use sysinfo::System;

pub use gpu_detect::{GpuDevice, GpuVendor};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuVectorExtensions {
    pub has_avx: bool,
    pub has_avx2: bool,
    pub has_avx512_f: bool,
    pub has_avx512_vnni: bool,
    pub has_neon: bool,
    pub has_amx: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryProfile {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub total_swap_bytes: u64,
    pub used_swap_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub cpu_brand: String,
    pub cpu_cores_physical: usize,
    pub cpu_cores_logical: usize,
    pub cpu_frequency_mhz: u64,
    pub cpu_vector: CpuVectorExtensions,
    pub memory: MemoryProfile,
    pub gpus: Vec<GpuDevice>,
    pub recommended_quantization: String,
    pub compute_power_score: f64,
}

/// Probes the CPU for vector and SIMD execution capabilities (AVX2, AVX-512 VNNI, NEON, AMX).
pub fn detect_cpu_vector_extensions() -> CpuVectorExtensions {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let cpuid = raw_cpuid::CpuId::new();
        let feature_info = cpuid.get_feature_info();
        let extended_features = cpuid.get_extended_feature_info();

        let has_avx = feature_info.as_ref().map_or(false, |f| f.has_avx());
        let has_avx2 = extended_features.as_ref().map_or(false, |f| f.has_avx2());
        let has_avx512_f = extended_features.as_ref().map_or(false, |f| f.has_avx512f());
        let has_avx512_vnni = extended_features.as_ref().map_or(false, |f| f.has_avx512vnni());
        let has_amx = extended_features.as_ref().map_or(false, |f| f.has_amx_tile());

        CpuVectorExtensions {
            has_avx,
            has_avx2,
            has_avx512_f,
            has_avx512_vnni,
            has_neon: false,
            has_amx,
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        CpuVectorExtensions {
            has_avx: false,
            has_avx2: false,
            has_avx512_f: false,
            has_avx512_vnni: false,
            has_neon: true,
            has_amx: false,
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        CpuVectorExtensions {
            has_avx: false,
            has_avx2: false,
            has_avx512_f: false,
            has_avx512_vnni: false,
            has_neon: false,
            has_amx: false,
        }
    }
}

/// Performs a comprehensive system hardware probe combining CPU, RAM, and GPU telemetry.
pub fn probe_system() -> HardwareProfile {
    let mut sys = System::new_all();
    sys.refresh_all();

    let cpu_cores_physical = System::physical_core_count().unwrap_or(4);
    let cpu_cores_logical = sys.cpus().len().max(1);
    let cpu_brand = sys.cpus().first().map(|c| c.brand().to_string()).unwrap_or_else(|| "Unknown CPU".to_string());
    let cpu_frequency_mhz = sys.cpus().first().map(|c| c.frequency()).unwrap_or(2400);

    let total_ram_bytes = sys.total_memory();
    let available_ram_bytes = sys.available_memory();
    let total_swap_bytes = sys.total_swap();
    let used_swap_bytes = sys.used_swap();

    let memory = MemoryProfile {
        total_ram_bytes,
        available_ram_bytes,
        total_swap_bytes,
        used_swap_bytes,
    };

    let cpu_vector = detect_cpu_vector_extensions();
    let gpus = gpu_detect::detect_gpus();

    // Calculate Compute Power Index (CPI)
    let ram_gb = total_ram_bytes as f64 / 1_073_741_824.0;
    let mut cpu_score = (cpu_cores_logical as f64) * 10.0;
    if cpu_vector.has_avx2 {
        cpu_score *= 1.5;
    }
    if cpu_vector.has_avx512_vnni {
        cpu_score *= 1.8;
    }

    let memory_score = ram_gb * 5.0;
    let total_vram_gb: f64 = gpus.iter().map(|g| g.total_vram_bytes as f64 / 1_073_741_824.0).sum();
    let gpu_score = total_vram_gb * 50.0;
    let compute_power_score = (cpu_score + memory_score + gpu_score).round();

    let recommended_quantization = if compute_power_score > 2000.0 && total_vram_gb >= 24.0 {
        "Q8_0".to_string()
    } else if compute_power_score > 1000.0 && (total_vram_gb >= 12.0 || ram_gb >= 32.0) {
        "Q6_K".to_string()
    } else if compute_power_score > 500.0 && (total_vram_gb >= 6.0 || ram_gb >= 16.0) {
        "Q4_K_M".to_string()
    } else {
        "Q2_K".to_string()
    };

    HardwareProfile {
        cpu_brand,
        cpu_cores_physical,
        cpu_cores_logical,
        cpu_frequency_mhz,
        cpu_vector,
        memory,
        gpus,
        recommended_quantization,
        compute_power_score,
    }
}

/// Backwards-compatible Tauri IPC scan endpoint.
pub fn scan() -> Result<Value, String> {
    let profile = probe_system();
    let cores = profile.cpu_cores_logical as f64;
    let ram_gb = profile.memory.total_ram_bytes as f64 / 1_073_741_824.0;

    Ok(serde_json::json!({
        "score": profile.compute_power_score as u32,
        "quantization": profile.recommended_quantization,
        "cores": cores as u32,
        "ram_gb": ram_gb as u32,
        "cpu_brand": profile.cpu_brand,
        "avx512_vnni": profile.cpu_vector.has_avx512_vnni,
        "gpu_count": profile.gpus.len(),
        "gpus": profile.gpus
    }))
}

/// Elevates kernel pagefile parameters and tunes process priority for local neural models.
pub fn overdrive(pagefile_gb: Option<u32>) -> Result<Value, String> {
    let raw_gb = pagefile_gb.unwrap_or(16);
    let safe_gb = raw_gb.clamp(1, 256);

    #[cfg(target_os = "windows")]
    {
        let ps_command = format!(
            "Set-ItemProperty -Path 'HKLM:\\System\\CurrentControlSet\\Control\\Session Manager\\Memory Management' -Name 'PagingFiles' -Value 'C:\\pagefile.sys {0} {0}'; \
             Get-Process -Name 'python' -ErrorAction SilentlyContinue | ForEach-Object {{ $_.PriorityClass = 'High' }}",
            safe_gb * 1024
        );

        let output = Command::new("powershell")
            .args([
                "-Command",
                "Start-Process",
                "powershell",
                "-ArgumentList",
                &format!("\"-NoProfile -ExecutionPolicy Bypass -Command {}\"", ps_command),
                "-Verb",
                "RunAs",
                "-Wait",
            ])
            .output()
            .map_err(|e| format!("Failed to invoke elevated PowerShell: {}", e))?;

        if !output.status.success() {
            return Err("Failed to elevate privileges or execute hardware overdrive.".to_string());
        }
    }

    Ok(serde_json::json!({
        "status": "System Optimized",
        "pagefile_gb": safe_gb
    }))
}
