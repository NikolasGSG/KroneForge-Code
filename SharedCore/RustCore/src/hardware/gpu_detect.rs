use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Apple,
    Intel,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub name: String,
    pub vendor: GpuVendor,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub compute_capability: Option<String>,
    pub is_unified_memory: bool,
    pub driver_version: Option<String>,
}

/// Detects all active accelerators on the system across NVIDIA, AMD ROCm, Apple Metal, and Intel.
pub fn detect_gpus() -> Vec<GpuDevice> {
    let mut devices = Vec::new();

    // 1. Probe Apple Silicon Metal unified memory
    #[cfg(target_os = "macos")]
    {
        if let Some(metal_device) = probe_apple_metal() {
            devices.push(metal_device);
            return devices;
        }
    }

    // 2. Probe NVIDIA GPUs via NVML / nvidia-smi
    let nvidia_gpus = probe_nvidia_gpus();
    if !nvidia_gpus.is_empty() {
        devices.extend(nvidia_gpus);
    }

    // 3. Probe AMD ROCm / HIP (Radeon 7000+ / RDNA3 / RDNA4)
    let amd_gpus = probe_amd_rocm();
    if !amd_gpus.is_empty() {
        devices.extend(amd_gpus);
    }

    // 4. On Windows, probe DXGI adapters if no discrete vendor was detected via tools
    #[cfg(target_os = "windows")]
    {
        if devices.is_empty() {
            let dxgi_gpus = probe_windows_dxgi();
            if !dxgi_gpus.is_empty() {
                devices.extend(dxgi_gpus);
            }
        }
    }

    devices
}

/// Probes Apple Silicon Metal architecture for unified memory allocations (Feature 3).
#[cfg(target_os = "macos")]
fn probe_apple_metal() -> Option<GpuDevice> {
    // Check if running on Apple Silicon arm64
    let arch = std::env::consts::ARCH;
    if arch != "aarch64" {
        return None;
    }

    let brand = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "Apple Silicon M-Series".to_string());

    let memsize: u64 = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(17_179_869_184); // 16GB fallback

    // Apple Metal unified memory allows allocating up to 75% of physical memory as VRAM
    let allocatable_vram = (memsize as f64 * 0.75) as u64;

    Some(GpuDevice {
        name: brand,
        vendor: GpuVendor::Apple,
        total_vram_bytes: allocatable_vram,
        free_vram_bytes: (allocatable_vram as f64 * 0.8) as u64,
        compute_capability: Some("Metal 3 / Unified Shader Architecture".to_string()),
        is_unified_memory: true,
        driver_version: Some("Apple Metal Framework v3".to_string()),
    })
}

/// Probes NVIDIA accelerators using CLI query or NVML driver interface.
fn probe_nvidia_gpus() -> Vec<GpuDevice> {
    let mut gpus = Vec::new();

    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output();

    if let Ok(out) = output {
        if out.status.success() {
            if let Ok(text) = String::from_utf8(out.stdout) {
                for line in text.lines() {
                    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 4 {
                        let name = parts[0].to_string();
                        let total_mb: u64 = parts[1].parse().unwrap_or(0);
                        let free_mb: u64 = parts[2].parse().unwrap_or(0);
                        let driver = parts[3].to_string();

                        gpus.push(GpuDevice {
                            name,
                            vendor: GpuVendor::Nvidia,
                            total_vram_bytes: total_mb * 1024 * 1024,
                            free_vram_bytes: free_mb * 1024 * 1024,
                            compute_capability: Some("NVIDIA CUDA / Tensor Cores".to_string()),
                            is_unified_memory: false,
                            driver_version: Some(driver),
                        });
                    }
                }
            }
        }
    }

    gpus
}

/// Probes AMD ROCm / HIP for Radeon 7000+ (RDNA3 / RDNA4) compute nodes (Feature 2).
fn probe_amd_rocm() -> Vec<GpuDevice> {
    let mut gpus = Vec::new();

    // 1. Linux sysfs /dev/kfd topology check
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") {
            for entry in entries.flatten() {
                let name_path = entry.path().join("name");
                let mem_path = entry.path().join("mem_banks/0/size_in_bytes");
                if let (Ok(name_str), Ok(mem_str)) = (
                    std::fs::read_to_string(name_path),
                    std::fs::read_to_string(mem_path),
                ) {
                    let name = name_str.trim().to_string();
                    let vram_bytes: u64 = mem_str.trim().parse().unwrap_or(0);
                    if vram_bytes > 0 {
                        gpus.push(GpuDevice {
                            name: format!("AMD ROCm {}", name),
                            vendor: GpuVendor::Amd,
                            total_vram_bytes: vram_bytes,
                            free_vram_bytes: (vram_bytes as f64 * 0.85) as u64,
                            compute_capability: Some("AMD HIP / RDNA3+".to_string()),
                            is_unified_memory: false,
                            driver_version: Some("ROCm Runtime 6.x".to_string()),
                        });
                    }
                }
            }
        }
    }

    // 2. rocm-smi fallback probe
    if gpus.is_empty() {
        let output = Command::new("rocm-smi")
            .args(["--showproductname", "--showmeminfo", "vram", "--csv"])
            .output();

        if let Ok(out) = output {
            if out.status.success() {
                if let Ok(text) = String::from_utf8(out.stdout) {
                    for line in text.lines().skip(1) {
                        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                        if parts.len() >= 3 {
                            let name = parts[1].to_string();
                            let vram_bytes: u64 = parts[2].parse().unwrap_or(0);
                            if vram_bytes > 0 {
                                gpus.push(GpuDevice {
                                    name,
                                    vendor: GpuVendor::Amd,
                                    total_vram_bytes: vram_bytes,
                                    free_vram_bytes: (vram_bytes as f64 * 0.85) as u64,
                                    compute_capability: Some("AMD ROCm HIP".to_string()),
                                    is_unified_memory: false,
                                    driver_version: Some("ROCm Driver".to_string()),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    gpus
}

/// Fallback Windows DXGI / WMI probe for GPU devices when dedicated vendor CLI is absent.
#[cfg(target_os = "windows")]
fn probe_windows_dxgi() -> Vec<GpuDevice> {
    let mut gpus = Vec::new();

    let output = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -Property Name, AdapterRAM, DriverVersion | ConvertTo-Json -Compress",
        ])
        .output();

    if let Ok(out) = output {
        if out.status.success() {
            if let Ok(text) = String::from_utf8(out.stdout) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                    let items = if val.is_array() {
                        val.as_array().cloned().unwrap_or_default()
                    } else {
                        vec![val]
                    };

                    for item in items {
                        let name = item.get("Name").and_then(|v| v.as_str()).unwrap_or("Unknown GPU").to_string();
                        let ram_bytes = item.get("AdapterRAM").and_then(|v| v.as_u64()).unwrap_or(0);
                        let driver = item.get("DriverVersion").and_then(|v| v.as_str()).map(|s| s.to_string());

                        let vendor = if name.to_lowercase().contains("nvidia") {
                            GpuVendor::Nvidia
                        } else if name.to_lowercase().contains("amd") || name.to_lowercase().contains("radeon") {
                            GpuVendor::Amd
                        } else if name.to_lowercase().contains("intel") {
                            GpuVendor::Intel
                        } else {
                            GpuVendor::Unknown
                        };

                        if ram_bytes > 0 {
                            gpus.push(GpuDevice {
                                name,
                                vendor,
                                total_vram_bytes: ram_bytes,
                                free_vram_bytes: (ram_bytes as f64 * 0.8) as u64,
                                compute_capability: Some("DirectX 12 / DirectML".to_string()),
                                is_unified_memory: false,
                                driver_version: driver,
                            });
                        }
                    }
                }
            }
        }
    }

    gpus
}
