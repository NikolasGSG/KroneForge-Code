# GPUtil - GPU Utilization Monitor (Hardened KroneForge Edition)
# Upgraded for Python 3.11+, zero division safeguards, subprocess timeouts,
# and modern Windows 10/11 DCH nvidia-smi executable discovery.

import os
import sys
import math
import shutil
import random
import time
import platform
import logging
from subprocess import Popen, PIPE, TimeoutExpired
from typing import List, Optional

logger = logging.getLogger("GPUtil")
__version__ = '1.4.1-krone'

class GPU:
    def __init__(self, ID, uuid, load, memoryTotal, memoryUsed, memoryFree, driver, gpu_name, serial, display_mode, display_active, temp_gpu):
        self.id = ID
        self.uuid = uuid
        self.load = load
        
        # Zero division safeguard
        if memoryTotal and not math.isnan(memoryTotal) and float(memoryTotal) > 0:
            self.memoryUtil = float(memoryUsed) / float(memoryTotal)
        else:
            self.memoryUtil = 0.0

        self.memoryTotal = memoryTotal
        self.memoryUsed = memoryUsed
        self.memoryFree = memoryFree
        self.driver = driver
        self.name = gpu_name
        self.serial = serial
        self.display_mode = display_mode
        self.display_active = display_active
        self.temperature = temp_gpu

def safeFloatCast(strNumber):
    try:
        return float(strNumber)
    except (ValueError, TypeError):
        return float('nan')

def _find_nvidia_smi() -> Optional[str]:
    """Discovers nvidia-smi across Windows, Linux, and custom driver paths."""
    # 1. Standard PATH lookup
    discovered = shutil.which("nvidia-smi")
    if discovered:
        return discovered

    # 2. Modern Windows DCH & Legacy driver paths
    if platform.system() == "Windows":
        candidates = [
            os.path.join(os.environ.get("SystemRoot", "C:\\Windows"), "System32", "nvidia-smi.exe"),
            os.path.join(os.environ.get("ProgramFiles", "C:\\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
            os.path.join(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")
        ]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate

    return None

def getGPUs() -> List[GPU]:
    """Queries NVIDIA GPUs via nvidia-smi with process timeouts and error telemetry."""
    # Fast-fail for Apple Silicon / Darwin which does not utilize nvidia-smi
    if platform.system() == "Darwin":
        return []

    nvidia_smi = _find_nvidia_smi()
    if not nvidia_smi:
        logger.debug("nvidia-smi executable could not be located on this host.")
        return []

    query_cmd = [
        nvidia_smi,
        "--query-gpu=index,uuid,utilization.gpu,memory.total,memory.used,memory.free,driver_version,name,gpu_serial,display_active,display_mode,temperature.gpu",
        "--format=csv,noheader,nounits"
    ]

    try:
        p = Popen(query_cmd, stdout=PIPE, stderr=PIPE)
        stdout, stderr = p.communicate(timeout=10)
        if p.returncode != 0:
            logger.debug(f"nvidia-smi returned non-zero code {p.returncode}: {stderr.decode('utf-8', errors='replace')}")
            return []
    except TimeoutExpired:
        logger.error("nvidia-smi execution timed out after 10 seconds. Terminating process.")
        p.kill()
        return []
    except (OSError, Exception) as e:
        logger.debug(f"Subprocess error querying nvidia-smi: {e}")
        return []

    output = stdout.decode('UTF-8', errors='replace').strip()
    if not output:
        return []

    lines = output.splitlines()
    gpus: List[GPU] = []

    for line in lines:
        vals = [v.strip() for v in line.split(',')]
        if len(vals) < 12:
            continue

        try:
            deviceIds = int(vals[0])
            uuid = vals[1]
            gpuUtil = safeFloatCast(vals[2]) / 100.0 if not math.isnan(safeFloatCast(vals[2])) else 0.0
            memTotal = safeFloatCast(vals[3])
            memUsed = safeFloatCast(vals[4])
            memFree = safeFloatCast(vals[5])
            driver = vals[6]
            gpu_name = vals[7]
            serial = vals[8]
            display_active = vals[9]
            display_mode = vals[10]
            temp_gpu = safeFloatCast(vals[11])

            gpus.append(GPU(deviceIds, uuid, gpuUtil, memTotal, memUsed, memFree, driver, gpu_name, serial, display_mode, display_active, temp_gpu))
        except Exception as e:
            logger.debug(f"Failed to parse line '{line}': {e}")
            continue

    return gpus

def getAvailability(GPUs, maxLoad=0.5, maxMemory=0.5, memoryFree=0, includeNan=False, excludeID=[], excludeUUID=[]):
    """Calculates boolean availability masks for detected GPUs."""
    availability = []
    for gpu in GPUs:
        is_free_mem = gpu.memoryFree >= memoryFree
        is_load_ok = (gpu.load < maxLoad) or (includeNan and math.isnan(gpu.load))
        is_mem_ok = (gpu.memoryUtil < maxMemory) or (includeNan and math.isnan(gpu.memoryUtil))
        is_not_excluded = (gpu.id not in excludeID) and (gpu.uuid not in excludeUUID)

        availability.append(1 if (is_free_mem and is_load_ok and is_mem_ok and is_not_excluded) else 0)
    return availability

def getAvailable(order='first', limit=1, maxLoad=0.5, maxMemory=0.5, memoryFree=0, includeNan=False, excludeID=[], excludeUUID=[]):
    """Filters and orders available GPU IDs according to selection strategy."""
    gpus = getGPUs()
    availability = getAvailability(gpus, maxLoad=maxLoad, maxMemory=maxMemory, memoryFree=memoryFree, includeNan=includeNan, excludeID=excludeID, excludeUUID=excludeUUID)
    available_gpus = [gpus[idx] for idx, val in enumerate(availability) if val == 1]

    if order == 'first':
        available_gpus.sort(key=lambda x: float('inf') if math.isnan(x.id) else x.id, reverse=False)
    elif order == 'last':
        available_gpus.sort(key=lambda x: float('-inf') if math.isnan(x.id) else x.id, reverse=True)
    elif order == 'random':
        random.shuffle(available_gpus)
    elif order == 'load':
        available_gpus.sort(key=lambda x: float('inf') if math.isnan(x.load) else x.load, reverse=False)
    elif order == 'memory':
        available_gpus.sort(key=lambda x: float('inf') if math.isnan(x.memoryUtil) else x.memoryUtil, reverse=False)

    selected = available_gpus[:min(limit, len(available_gpus))]
    return [gpu.id for gpu in selected]

def showUtilization():
    """Prints tabular GPU utilization telemetry for debugging."""
    gpus = getGPUs()
    if not gpus:
        print("No NVIDIA GPUs detected.")
        return

    print("ID | Name                           | Load | Mem Util | Mem Total | Temp")
    print("---|--------------------------------|------|----------|-----------|-----")
    for gpu in gpus:
        print(f"{gpu.id:2d} | {gpu.name:30s} | {gpu.load*100:3.0f}% | {gpu.memoryUtil*100:7.1f}% | {gpu.memoryTotal:7.0f}MB | {gpu.temperature:3.0f}C")
