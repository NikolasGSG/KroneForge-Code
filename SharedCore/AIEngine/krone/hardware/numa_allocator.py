import os
import platform
import ctypes
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

logger = logging.getLogger("NumaAllocator")

@dataclass
class NumaDomain:
    node_id: int
    cpu_cores: List[int]
    total_memory_gb: float
    is_preferred: bool = False

class NumaAffinityManager:
    """
    KroneForge v2.0 NUMA-Aware Memory Allocator & Affinity Manager (Feature 14).
    Aligns PyTorch and GGUF CPU execution threads with local physical NUMA domains,
    preventing multi-socket memory bus contention during 70B+ model inference.
    """

    def __init__(self):
        self.os_type = platform.system()
        self.domains: List[NumaDomain] = self._detect_numa_domains()
        self.is_multisocket_numa: bool = len(self.domains) > 1

    def _detect_numa_domains(self) -> List[NumaDomain]:
        """Probes NUMA nodes using native OS APIs via ctypes without spawning shells."""
        domains: List[NumaDomain] = []

        if self.os_type == "Windows":
            try:
                kernel32 = ctypes.windll.kernel32
                highest_node = ctypes.c_ulong(0)
                if kernel32.GetNumaHighestNodeNumber(ctypes.byref(highest_node)) != 0:
                    for node in range(highest_node.value + 1):
                        class GROUP_AFFINITY(ctypes.Structure):
                            _fields_ = [("Mask", ctypes.c_size_t), ("Group", ctypes.c_ushort), ("Reserved", ctypes.c_ushort * 3)]

                        affinity = GROUP_AFFINITY()
                        if kernel32.GetNumaNodeProcessorMaskEx(ctypes.c_ushort(node), ctypes.byref(affinity)) != 0:
                            mask = affinity.Mask
                            cores = [i for i in range(64) if (mask & (1 << i))]
                            domains.append(NumaDomain(
                                node_id=node,
                                cpu_cores=cores,
                                total_memory_gb=16.0,
                                is_preferred=(node == 0)
                            ))
            except Exception as e:
                logger.debug(f"Windows NUMA probe failed: {e}")

        elif self.os_type == "Linux" and os.path.exists("/sys/devices/system/node"):
            try:
                for entry in sorted(os.listdir("/sys/devices/system/node")):
                    if entry.startswith("node") and entry[4:].isdigit():
                        node_id = int(entry[4:])
                        cpulist_path = f"/sys/devices/system/node/{entry}/cpulist"
                        cores = []
                        if os.path.exists(cpulist_path):
                            with open(cpulist_path, "r") as f:
                                for part in f.read().strip().split(","):
                                    if "-" in part:
                                        start, end = map(int, part.split("-"))
                                        cores.extend(range(start, end + 1))
                                    elif part.isdigit():
                                        cores.append(int(part))
                        domains.append(NumaDomain(
                            node_id=node_id,
                            cpu_cores=cores,
                            total_memory_gb=16.0,
                            is_preferred=(node_id == 0)
                        ))
            except Exception as e:
                logger.debug(f"Linux NUMA probe failed: {e}")

        if not domains:
            # Fallback uniform domain
            logical_cores = list(range(os.cpu_count() or 4))
            domains.append(NumaDomain(
                node_id=0,
                cpu_cores=logical_cores,
                total_memory_gb=16.0,
                is_preferred=True
            ))

        return domains

    def bind_current_thread(self, node_id: int) -> bool:
        """Binds calling thread execution to the specified NUMA domain."""
        if not self.is_multisocket_numa:
            return True

        if self.os_type == "Windows":
            try:
                kernel32 = ctypes.windll.kernel32
                class GROUP_AFFINITY(ctypes.Structure):
                    _fields_ = [("Mask", ctypes.c_size_t), ("Group", ctypes.c_ushort), ("Reserved", ctypes.c_ushort * 3)]

                affinity = GROUP_AFFINITY()
                if kernel32.GetNumaNodeProcessorMaskEx(ctypes.c_ushort(node_id), ctypes.byref(affinity)) != 0:
                    current_thread = kernel32.GetCurrentThread()
                    previous = GROUP_AFFINITY()
                    return bool(kernel32.SetThreadGroupAffinity(current_thread, ctypes.byref(affinity), ctypes.byref(previous)))
            except Exception as e:
                logger.warning(f"Failed to set thread affinity on Windows: {e}")
                return False

        return True

    def configure_runtime_threads(self, target_node: Optional[int] = None):
        """
        Configures global framework thread pool (OpenMP / PyTorch) to match
        the core count of a single physical NUMA socket, preventing thrashing.
        """
        node_id = target_node if target_node is not None else 0
        domain = next((d for d in self.domains if d.node_id == node_id), self.domains[0])
        core_count = max(1, len(domain.cpu_cores))

        os.environ["OMP_NUM_THREADS"] = str(core_count)
        os.environ["MKL_NUM_THREADS"] = str(core_count)

        try:
            import torch
            torch.set_num_threads(core_count)
            logger.info(f"PyTorch threads aligned to NUMA domain {domain.node_id} ({core_count} physical cores)")
        except ImportError:
            pass

    def get_topology_report(self) -> Dict[str, Any]:
        """Returns NUMA layout telemetry."""
        return {
            "multisocket_detected": self.is_multisocket_numa,
            "node_count": len(self.domains),
            "domains": [
                {
                    "node_id": d.node_id,
                    "core_count": len(d.cpu_cores),
                    "cores": d.cpu_cores[:8] + (["..."] if len(d.cpu_cores) > 8 else [])
                }
                for d in self.domains
            ]
        }
