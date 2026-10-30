import platform
import os
import sys
import ctypes
import json
import logging
import mmap
import struct
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

logger = logging.getLogger("HardwareInspector")

try:
    import psutil
except ImportError:
    psutil = None

@dataclass
class ComputePowerIndex:
    score: float
    cpu_score: float
    gpu_score: float
    memory_score: float
    total_ram_gb: float
    recommended_quantization: str
    can_offload_gpu: bool
    physical_cores: int
    has_avx512_vnni: bool
    overdrive_required: bool
    overdrive_warning: str

class HardwareInspector:
    """
    KroneForge v2.0 Native Hardware Inspector.
    Reads low-latency telemetry from RustCore shared memory ring buffers
    and probes native CPU/GPU hardware flags (AVX-512 VNNI, Metal, ROCm, CUDA)
    using zero-overhead direct APIs rather than raw shell subprocesses.
    """

    def __init__(self):
        self.os_type = platform.system()
        self.shm_telemetry_file = os.path.join(
            os.environ.get("TEMP", os.environ.get("TMP", "/tmp")),
            "krone_shm_telemetry.bin"
        )

    def _read_rustcore_shm(self) -> Optional[Dict[str, Any]]:
        """Attempts to read cached telemetry published by RustCore via shared memory."""
        if not os.path.exists(self.shm_telemetry_file):
            return None
        try:
            with open(self.shm_telemetry_file, "r+b") as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    if len(mm) < 64:
                        return None
                    magic, version, capacity = struct.unpack("<III", mm[:12])
                    if magic == 0x4B524F4E: # "KRON"
                        # Payload starts after 64-byte header
                        json_len = struct.unpack("<I", mm[12:16])[0]
                        if 0 < json_len < (len(mm) - 64):
                            raw_json = mm[64:64 + json_len].decode("utf-8")
                            return json.loads(raw_json)
        except Exception as e:
            logger.debug(f"Failed to read RustCore shm buffer: {e}")
        return None

    def _probe_cpu_vector_extensions(self) -> Dict[str, bool]:
        """Probes CPU SIMD & vector acceleration capabilities natively via ctypes."""
        flags = {
            "has_avx2": False,
            "has_avx512_f": False,
            "has_avx512_vnni": False,
            "has_neon": False,
            "has_amx": False
        }

        # ARM64 detection
        if platform.machine().lower() in ("arm64", "aarch64"):
            flags["has_neon"] = True
            return flags

        # Windows x86/x64 via kernel32 IsProcessorFeaturePresent
        if self.os_type == "Windows":
            try:
                kernel32 = ctypes.windll.kernel32
                # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
                # PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
                flags["has_avx2"] = bool(kernel32.IsProcessorFeaturePresent(40))
                flags["has_avx512_f"] = bool(kernel32.IsProcessorFeaturePresent(41))
            except Exception:
                pass

        # Native CPUID instruction probe via ctypes executable memory buffer
        try:
            # 64-bit machine code for cpuid:
            # push rbx; mov eax, ecx; mov ecx, edx; cpuid; mov [r8], eax; mov [r8+4], ebx; mov [r8+8], ecx; mov [r8+12], edx; pop rbx; ret
            if sys.maxsize > 2**32:
                if self.os_type == "Windows":
                    code = b"\x53\x89\xc8\x89\xd1\x0f\xa2\x41\x89\x00\x41\x89\x58\x04\x41\x89\x48\x08\x41\x89\x50\x0c\x5b\xc3"
                    size = len(code)
                    kernel32 = ctypes.windll.kernel32
                    kernel32.VirtualAlloc.restype = ctypes.c_void_p
                    kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
                    # MEM_COMMIT = 0x1000, PAGE_EXECUTE_READWRITE = 0x40
                    addr = kernel32.VirtualAlloc(None, size, 0x1000, 0x40)
                    if addr:
                        ctypes.memmove(addr, code, size)
                        proto = ctypes.CFUNCTYPE(None, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32 * 4))
                        func = proto(addr)
                        out_regs = (ctypes.c_uint32 * 4)()

                        # Query Extended Features: EAX=7, ECX=0
                        func(7, 0, ctypes.byref(out_regs))
                        ebx = out_regs[1]
                        ecx = out_regs[2]

                        flags["has_avx2"] = bool(ebx & (1 << 5))
                        flags["has_avx512_f"] = bool(ebx & (1 << 16))
                        # AVX-512 VNNI is bit 11 of ECX for EAX=7, ECX=0
                        flags["has_avx512_vnni"] = bool(ecx & (1 << 11))
                        # AMX Tile is bit 24 of EDX
                        flags["has_amx"] = bool(out_regs[3] & (1 << 24))

                        # Free memory: MEM_RELEASE = 0x8000
                        kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
                        kernel32.VirtualFree(addr, 0, 0x8000)
                        return flags
        except Exception as e:
            logger.debug(f"Direct CPUID probe failed: {e}")

        # Linux /proc/cpuinfo fallback without spawning shells
        if self.os_type == "Linux" and os.path.exists("/proc/cpuinfo"):
            try:
                with open("/proc/cpuinfo", "r") as f:
                    content = f.read().lower()
                    flags["has_avx2"] = "avx2" in content
                    flags["has_avx512_f"] = "avx512f" in content
                    flags["has_avx512_vnni"] = "avx512_vnni" in content or "avx_vnni" in content
            except Exception:
                pass

        return flags

    def _get_ram_info(self) -> Dict[str, Any]:
        """Reads system physical memory and pagefile metrics."""
        if psutil is not None:
            try:
                mem = psutil.virtual_memory()
                swap = psutil.swap_memory()
                return {
                    "total_gb": round(mem.total / (1024**3), 2),
                    "available_gb": round(mem.available / (1024**3), 2),
                    "swap_total_gb": round(swap.total / (1024**3), 2),
                    "swap_free_gb": round(swap.free / (1024**3), 2)
                }
            except Exception as e:
                logger.debug(f"psutil query failed: {e}")

        return {"total_gb": 16.0, "available_gb": 8.0, "swap_total_gb": 16.0, "swap_free_gb": 8.0}

    def _get_gpu_info(self) -> Dict[str, Any]:
        """Probes GPU VRAM and accelerator hardware using native in-process libraries."""
        # Check RustCore shm telemetry first
        shm_data = self._read_rustcore_shm()
        if shm_data and "gpus" in shm_data and shm_data["gpus"]:
            gpu = shm_data["gpus"][0]
            return {
                "name": gpu.get("name", "Discrete Accelerator"),
                "total_vram_gb": round(gpu.get("total_vram_bytes", 0) / (1024**3), 2),
                "cuda_available": gpu.get("vendor") == "Nvidia",
                "gpu_offload_capable": True,
                "gpu_count": len(shm_data["gpus"])
            }

        # 1. PyTorch in-process CUDA probe
        try:
            import torch
            if torch.cuda.is_available():
                count = torch.cuda.device_count()
                total_bytes = sum(torch.cuda.get_device_properties(i).total_memory for i in range(count))
                return {
                    "name": torch.cuda.get_device_name(0),
                    "total_vram_gb": round(total_bytes / (1024**3), 2),
                    "cuda_available": True,
                    "gpu_offload_capable": True,
                    "gpu_count": count
                }
        except Exception:
            pass

        # 2. Native NVML C-library probe (Zero Subprocesses)
        try:
            nvml_lib = None
            if self.os_type == "Windows":
                for path in ("nvml.dll", r"C:\Windows\System32\nvml.dll", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"):
                    try:
                        nvml_lib = ctypes.CDLL(path)
                        break
                    except Exception:
                        continue
            elif self.os_type == "Linux":
                for path in ("libnvidia-ml.so", "libnvidia-ml.so.1"):
                    try:
                        nvml_lib = ctypes.CDLL(path)
                        break
                    except Exception:
                        continue

            if nvml_lib is not None:
                # nvmlInit_v2
                if nvml_lib.nvmlInit_v2() == 0:
                    device_count = ctypes.c_uint()
                    nvml_lib.nvmlDeviceGetCount_v2(ctypes.byref(device_count))
                    if device_count.value > 0:
                        handle = ctypes.c_void_p()
                        nvml_lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle))
                        
                        name_buf = ctypes.create_string_buffer(96)
                        nvml_lib.nvmlDeviceGetName(handle, name_buf, 96)
                        
                        # Memory struct: total, free, used (all u64)
                        class NvmlMemory(ctypes.Structure):
                            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
                        
                        mem = NvmlMemory()
                        nvml_lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))
                        nvml_lib.nvmlShutdown()

                        return {
                            "name": name_buf.value.decode("utf-8", errors="ignore"),
                            "total_vram_gb": round(mem.total / (1024**3), 2),
                            "cuda_available": True,
                            "gpu_offload_capable": True,
                            "gpu_count": device_count.value
                        }
        except Exception as e:
            logger.debug(f"Direct NVML probe failed: {e}")

        # 3. macOS Apple Silicon Metal unified memory probe
        if self.os_type == "Darwin" and platform.machine() == "arm64":
            ram = self._get_ram_info()
            return {
                "name": "Apple Silicon Unified Metal Architecture",
                "total_vram_gb": round(ram["total_gb"] * 0.75, 2),
                "cuda_available": False,
                "gpu_offload_capable": True,
                "gpu_count": 1
            }

        return {
            "name": "None Detected",
            "total_vram_gb": 0.0,
            "cuda_available": False,
            "gpu_offload_capable": False,
            "gpu_count": 0
        }

    def calculate_compute_index(self) -> ComputePowerIndex:
        """Calculates Compute Power Index using direct hardware telemetry."""
        cpu_vectors = self._probe_cpu_vector_extensions()
        ram = self._get_ram_info()
        gpu = self._get_gpu_info()

        logical_cores = os.cpu_count() or 4
        physical_cores = psutil.cpu_count(logical=False) if psutil else max(1, logical_cores // 2)

        # Vector-accelerated CPU score
        cpu_score = logical_cores * 10.0
        if cpu_vectors["has_avx2"]:
            cpu_score *= 1.5
        if cpu_vectors["has_avx512_vnni"]:
            cpu_score *= 1.8

        ram_gb = ram["total_gb"]
        memory_score = ram_gb * 5.0

        vram_gb = gpu["total_vram_gb"]
        gpu_score = vram_gb * 50.0

        total_score = cpu_score + memory_score + gpu_score
        can_offload_gpu = gpu["gpu_offload_capable"] and vram_gb >= 4.0

        if total_score > 2000 and vram_gb >= 24.0:
            quantization = "Q8_0"
        elif total_score > 1000 and (vram_gb >= 12.0 or ram_gb >= 32.0):
            quantization = "Q6_K"
        elif total_score > 500 and (vram_gb >= 6.0 or ram_gb >= 16.0):
            quantization = "Q4_K_M"
        else:
            quantization = "Q2_K"

        overdrive_required = ram_gb < 16.0 and not can_offload_gpu
        warning_msg = "WARNING: System RAM is below 16GB. Hardware Overdrive recommended for local models." if overdrive_required else ""

        return ComputePowerIndex(
            score=round(total_score, 2),
            cpu_score=round(cpu_score, 2),
            gpu_score=round(gpu_score, 2),
            memory_score=round(memory_score, 2),
            total_ram_gb=ram_gb,
            recommended_quantization=quantization,
            can_offload_gpu=can_offload_gpu,
            physical_cores=physical_cores,
            has_avx512_vnni=cpu_vectors["has_avx512_vnni"],
            overdrive_required=overdrive_required,
            overdrive_warning=warning_msg
        )

if __name__ == "__main__":
    inspector = HardwareInspector()
    cpi = inspector.calculate_compute_index()
    print("=== KroneForge v2.0 Native Hardware Telemetry ===")
    print(f"Compute Power Index: {cpi.score}")
    print(f"AVX-512 VNNI Vector Acceleration: {cpi.has_avx512_vnni}")
    print(f"Optimal Quantization Matrix: {cpi.recommended_quantization}")
    print(f"GPU Hardware Offload: {cpi.can_offload_gpu}")
