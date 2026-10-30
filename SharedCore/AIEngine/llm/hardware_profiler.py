"""
Hardware Profiler for KroneForge Tri-Model Slot Architecture.
Detects GPU VRAM, Unified Memory, CPU cores, and system RAM,
and computes optimal memory slices for Slots 1, 2, and 3.
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("krone.llm.hardware_profiler")


@dataclass
class HardwareProfile:
    os_name: str
    cpu_cores: int
    system_ram_gb: float
    gpu_name: str
    vram_gb: float
    unified_memory: bool
    recommended_slot1_vram: float
    recommended_slot2_vram: float
    recommended_slot3_vram: float
    hardware_tier: str  # "edge_8gb", "mid_16gb", "high_24gb", "workstation_128gb", "cpu_only"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HardwareProfiler:
    """
    Analyzes host compute capabilities across Windows, Linux, and macOS.
    Determines memory allocations for concurrent Tri-Model slots.
    """

    @classmethod
    def get_gpu_vram_gb(cls) -> Tuple[str, float]:
        """Detects primary GPU model and total dedicated VRAM in gigabytes."""
        # Method 1: nvidia-smi
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = res.stdout.strip().split("\n")[0].split(",")
                if len(parts) >= 2:
                    name = parts[0].strip()
                    vram_mb = float(parts[1].strip())
                    return name, round(vram_mb / 1024.0, 2)
        except Exception:
            pass

        # Method 2: Windows PowerShell CIM
        if platform.system() == "Windows":
            try:
                cmd = "(Get-CimInstance Win32_VideoController | Select-Object -First 1 Name, AdapterRAM) | ConvertTo-Json"
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                if res.returncode == 0 and res.stdout.strip():
                    import json
                    data = json.loads(res.stdout.strip())
                    name = data.get("Name", "Unknown GPU")
                    bytes_ram = float(data.get("AdapterRAM", 0))
                    vram_gb = bytes_ram / (1024.0 ** 3)
                    return name, round(vram_gb, 2)
            except Exception:
                pass

        return "Standard Display Adapter / Integrated", 0.0

    @classmethod
    def get_system_ram_gb(cls) -> float:
        """Determines total host physical RAM."""
        try:
            import psutil
            return round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
        except ImportError:
            pass

        if platform.system() == "Windows":
            try:
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if res.returncode == 0 and res.stdout.strip():
                    total_bytes = float(res.stdout.strip())
                    return round(total_bytes / (1024.0 ** 3), 2)
            except Exception:
                pass

        return 16.0  # safe baseline fallback

    @classmethod
    def profile(cls) -> HardwareProfile:
        os_name = f"{platform.system()} {platform.release()}"
        cpu_cores = os.cpu_count() or 4
        sys_ram = cls.get_system_ram_gb()
        gpu_name, vram = cls.get_gpu_vram_gb()
        is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
        unified = is_apple_silicon

        # Total usable AI memory budget
        effective_vram = sys_ram * 0.75 if unified else vram

        if effective_vram >= 48.0:
            tier = "workstation_128gb"
            s1, s2, s3 = 4.0, 24.0, effective_vram - 28.0
        elif effective_vram >= 18.0:
            tier = "high_24gb"
            s1, s2, s3 = 3.0, 16.0, max(0.0, effective_vram - 19.0)
        elif effective_vram >= 12.0:
            tier = "mid_16gb"
            s1, s2, s3 = 2.0, 10.0, 0.0
        elif effective_vram >= 4.0:
            tier = "edge_8gb"
            s1, s2, s3 = 2.0, max(0.0, effective_vram - 2.0), 0.0
        else:
            tier = "cpu_only"
            s1, s2, s3 = 1.5, 0.0, 0.0

        return HardwareProfile(
            os_name=os_name,
            cpu_cores=cpu_cores,
            system_ram_gb=sys_ram,
            gpu_name=gpu_name,
            vram_gb=vram,
            unified_memory=unified,
            recommended_slot1_vram=round(s1, 1),
            recommended_slot2_vram=round(s2, 1),
            recommended_slot3_vram=round(s3, 1),
            hardware_tier=tier,
        )
