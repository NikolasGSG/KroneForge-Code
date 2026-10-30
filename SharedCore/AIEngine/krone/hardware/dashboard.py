import os
import time
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("HardwareDashboard")

try:
    import psutil
except ImportError:
    psutil = None
    logger.warning("psutil is not installed. System dashboard telemetry will be degraded.")

try:
    from krone.hardware import gputil as GPUtil
    _HAS_GPUTIL = True
except Exception:
    GPUtil = None
    _HAS_GPUTIL = False

class HardwareMonitor:
    """
    Comprehensive system monitor for the Hardware Resource Dashboard.
    Provides real-time telemetry for CPU, RAM, Disk, GPU, and Network
    with primed CPU counters, cached inspectors, and multi-platform fallbacks.
    """
    def __init__(self):
        self.nvml_available = False
        self._inspector_fallback = None

        if _HAS_GPUTIL and GPUtil is not None:
            try:
                gpus = GPUtil.getGPUs()
                self.nvml_available = bool(gpus)
                if self.nvml_available:
                    logger.info("Successfully initialized GPUtil for GPU monitoring.")
                else:
                    logger.debug("No NVIDIA GPUs found via GPUtil.")
            except Exception as e:
                self.nvml_available = False
                logger.debug(f"GPUtil probe failed: {e}")

        # Prime CPU percent measurement to avoid initial 0.0 readings
        if psutil is not None:
            try:
                psutil.cpu_percent(interval=0.05)
            except Exception:
                pass

        # Network IO baseline tracking
        self._last_net_io = None
        self._last_time = time.time()
        if psutil is not None and hasattr(psutil, "net_io_counters"):
            try:
                self._last_net_io = psutil.net_io_counters()
            except Exception:
                pass

    def _get_inspector(self):
        if self._inspector_fallback is None:
            try:
                from krone.hardware.inspector import HardwareInspector
                self._inspector_fallback = HardwareInspector()
            except Exception:
                self._inspector_fallback = None
        return self._inspector_fallback

    def get_cpu_stats(self) -> Dict[str, Any]:
        if psutil is None:
            return {"percent": [0.0], "freq": [], "cores": os.cpu_count() or 4, "threads": os.cpu_count() or 4}

        try:
            freq_data = psutil.cpu_freq(percpu=True)
            return {
                "percent": psutil.cpu_percent(interval=None, percpu=True),
                "freq": [freq._asdict() for freq in freq_data] if freq_data else [],
                "cores": psutil.cpu_count(logical=False) or 4,
                "threads": psutil.cpu_count(logical=True) or 4
            }
        except Exception as e:
            logger.error(f"Error fetching CPU stats: {e}")
            return {"status": "error", "message": str(e)}

    def get_memory_stats(self) -> Dict[str, Any]:
        if psutil is None:
            return {
                "virtual": {"total": 8589934592, "available": 4294967296, "percent": 50.0, "used": 4294967296, "free": 4294967296},
                "swap": {"total": 0, "used": 0, "free": 0, "percent": 0.0}
            }

        try:
            mem = psutil.virtual_memory()
            swap = psutil.swap_memory()
            return {
                "virtual": {
                    "total": mem.total,
                    "available": getattr(mem, 'available', 0),
                    "percent": mem.percent,
                    "used": mem.used,
                    "free": getattr(mem, 'free', 0)
                },
                "swap": {
                    "total": swap.total,
                    "used": swap.used,
                    "free": swap.free,
                    "percent": swap.percent
                }
            }
        except Exception as e:
            logger.error(f"Error fetching memory stats: {e}")
            return {"status": "error", "message": str(e)}

    def get_gpu_stats(self) -> Dict[str, Any]:
        gpus_data: List[Dict[str, Any]] = []

        if self.nvml_available and GPUtil is not None:
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    for gpu in gpus:
                        gpus_data.append({
                            "id": gpu.id,
                            "name": gpu.name,
                            "memory": {
                                "total": int(gpu.memoryTotal * 1024 * 1024),
                                "used": int(gpu.memoryUsed * 1024 * 1024),
                                "free": int(gpu.memoryFree * 1024 * 1024),
                                "percent": round(gpu.memoryUtil * 100, 2)
                            },
                            "utilization": {
                                "gpu": round(gpu.load * 100, 2),
                                "memory": round(gpu.memoryUtil * 100, 2)
                            },
                            "temperature": gpu.temperature
                        })
                    return {"status": "available", "devices": gpus_data}
            except Exception as e:
                logger.debug(f"GPUtil query error: {e}")

        # Fallback to cached inspector for Apple Silicon (Metal) and AMD ROCm
        inspector = self._get_inspector()
        if inspector:
            try:
                gpu_info = inspector._get_gpu_info()
                if gpu_info.get("gpu_offload_capable") and gpu_info.get("name") != "None Detected":
                    vram_bytes = gpu_info.get("total_vram_gb", 0.0) * (1024**3)
                    return {
                        "status": "available",
                        "devices": [{
                            "id": 0,
                            "name": gpu_info.get("name"),
                            "memory": {
                                "total": int(vram_bytes),
                                "used": 0,
                                "free": int(vram_bytes),
                                "percent": 0.0
                            },
                            "utilization": {
                                "gpu": 0.0,
                                "memory": 0.0
                            },
                            "temperature": 0.0
                        }]
                    }
            except Exception as e:
                logger.debug(f"Inspector fallback error: {e}")

        return {"status": "unavailable", "reason": "No supported GPU device detected"}

    def get_disk_stats(self) -> List[Dict[str, Any]]:
        if psutil is None:
            return []

        try:
            partitions = psutil.disk_partitions()
        except Exception as e:
            logger.error(f"Error fetching disk partitions: {e}")
            return []

        disks: List[Dict[str, Any]] = []
        for p in partitions:
            if not p.fstype or 'cdrom' in p.opts:
                continue
            try:
                usage = psutil.disk_usage(p.mountpoint)
                disks.append({
                    "device": p.device,
                    "mountpoint": p.mountpoint,
                    "fstype": p.fstype,
                    "total": usage.total,
                    "used": usage.used,
                    "free": usage.free,
                    "percent": usage.percent
                })
            except (PermissionError, FileNotFoundError):
                continue
            except Exception as e:
                logger.debug(f"Skipping disk {p.mountpoint}: {e}")
                continue
        return disks

    def get_network_stats(self) -> Dict[str, Any]:
        """Calculates instantaneous network throughput in bytes/second."""
        now = time.time()
        elapsed = max(now - self._last_time, 0.001)
        self._last_time = now

        bytes_sent_per_sec = 0.0
        bytes_recv_per_sec = 0.0

        if psutil is not None and hasattr(psutil, "net_io_counters"):
            try:
                current_net_io = psutil.net_io_counters()
                if self._last_net_io:
                    bytes_sent_per_sec = max(0.0, (current_net_io.bytes_sent - self._last_net_io.bytes_sent) / elapsed)
                    bytes_recv_per_sec = max(0.0, (current_net_io.bytes_recv - self._last_net_io.bytes_recv) / elapsed)
                self._last_net_io = current_net_io
            except Exception as e:
                logger.debug(f"Network throughput calculation error: {e}")

        return {
            "bytes_sent_sec": round(bytes_sent_per_sec, 2),
            "bytes_recv_sec": round(bytes_recv_per_sec, 2)
        }

    def get_full_telemetry(self) -> Dict[str, Any]:
        return {
            "timestamp": time.time(),
            "cpu": self.get_cpu_stats(),
            "memory": self.get_memory_stats(),
            "gpu": self.get_gpu_stats(),
            "disk": self.get_disk_stats(),
            "network": self.get_network_stats()
        }

# Global singleton instance
monitor_instance = HardwareMonitor()
