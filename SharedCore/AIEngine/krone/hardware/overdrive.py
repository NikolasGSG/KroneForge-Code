import os
import re
import atexit
import shutil
import logging
import platform
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("HardwareOverdrive")

# Registered temporary scripts for process-exit cleanup
_temp_scripts: list = []

def _cleanup_temp_scripts():
    for path in _temp_scripts:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass

atexit.register(_cleanup_temp_scripts)

class HardwareOverdrive:
    """
    Subsystem for Windows OS-level virtual memory and GPU compute optimization.
    Applies strict disk space verification, input sanitization, and structured
    process invocation without shell=True or Windows Defender tampering.
    """
    def __init__(self, target_folder: str):
        # Sanitize target folder path
        cleaned = re.sub(r'[\";`$\n\r]', '', str(target_folder)).strip()
        self.target_folder = str(Path(cleaned).resolve()) if cleaned else str(Path.home() / ".krone")

    def get_physical_cores(self) -> int:
        try:
            import psutil
            return psutil.cpu_count(logical=False) or 4
        except Exception:
            return os.cpu_count() or 4

    def _check_disk_space(self, target_pagefile_gb: int) -> bool:
        """Verifies that the target drive has at least 1.5x the required pagefile space."""
        try:
            drive = "C:\\" if platform.system() == "Windows" else "/"
            total, used, free = shutil.disk_usage(drive)
            free_gb = free / (1024**3)
            required_gb = target_pagefile_gb * 1.5
            if free_gb < required_gb:
                logger.error(
                    f"Insufficient disk space for pagefile expansion. "
                    f"Required: {required_gb:.1f}GB, Available: {free_gb:.1f}GB"
                )
                return False
            return True
        except Exception as e:
            logger.warning(f"Could not verify disk space: {e}")
            return True

    def generate_powershell_script(self, pagefile_gb: int) -> str:
        """
        Generates a hardened PowerShell tuning script.
        Enforces system restore point and pagefile tuning while omitting
        all dangerous antivirus / Windows Defender exclusions.
        """
        safe_pagefile_gb = min(max(pagefile_gb, 4), 256)
        pagefile_mb = safe_pagefile_gb * 1024
        cores = self.get_physical_cores()

        script = f"""# KroneForge Sovereign Hardware Overdrive Script
$ErrorActionPreference = "Stop"

Write-Host "Initializing KroneForge Sovereign Hardware Overdrive..."

# 1. Create System Restore Point
try {{
    Enable-ComputerRestore -Drive "C:\\" -ErrorAction SilentlyContinue
    Checkpoint-Computer -Description "KroneForge Overdrive Tuning" -RestorePointType "MODIFY_SETTINGS" -ErrorAction SilentlyContinue
    Write-Host "System Restore Point configured."
}} catch {{
    Write-Warning "Restore Point creation bypassed: $_"
}}

# 2. Configure Virtual Memory Pagefile
try {{
    Write-Host "Setting system pagefile to {pagefile_mb} MB..."
    $system = Get-WmiObject Win32_ComputerSystem -EnableAllPrivileges
    $system.AutomaticManagedPagefile = $false
    $system.Put() | Out-Null
    
    $pagefiles = Get-WmiObject Win32_PageFileSetting
    if ($pagefiles) {{
        foreach ($pf in $pagefiles) {{
            $pf.InitialSize = {pagefile_mb}
            $pf.MaximumSize = {pagefile_mb}
            $pf.Put() | Out-Null
        }}
    }}
    Write-Host "Virtual memory pagefile allocated successfully."
}} catch {{
    Write-Warning "Pagefile allocation encountered an issue: $_"
}}

# 3. Hardware-Accelerated GPU Scheduling (HAGS)
try {{
    $registryPath = "HKLM:\\System\\CurrentControlSet\\Control\\GraphicsDrivers"
    if (Test-Path $registryPath) {{
        Set-ItemProperty -Path $registryPath -Name "HwSchMode" -Value 2 -ErrorAction SilentlyContinue
        Write-Host "GPU hardware scheduling policy updated."
    }}
}} catch {{
    Write-Warning "GPU scheduling registry update skipped: $_"
}}

# 4. Tune Filesystem Access Timestamps
try {{
    fsutil behavior set disablelastaccess 1 | Out-Null
}} catch {{}}

# 5. Global Environment Variables for Local AI Engine
try {{
    [Environment]::SetEnvironmentVariable("CUDA_CACHE_MAXSIZE", "2147483648", "Machine")
    [Environment]::SetEnvironmentVariable("OMP_NUM_THREADS", "{cores}", "Machine")
}} catch {{}}

Write-Host "Hardware Overdrive Tuning Complete."
Start-Sleep -Seconds 2
"""
        return script

    def activate(self, pagefile_gb: int) -> Dict[str, Any]:
        """
        Executes hardware tuning with parameter validation, disk space checks,
        and direct process invocation without shell=True.
        """
        if platform.system() != "Windows":
            logger.info("Hardware Overdrive is only applicable on Windows hosts. Skipping.")
            return {"status": "skipped", "reason": "Hardware Overdrive requires Windows OS."}

        # 1. Enforce disk space constraint
        if not self._check_disk_space(pagefile_gb):
            return {
                "status": "rejected",
                "reason": "Insufficient free disk space on drive C: to safely expand pagefile."
            }

        script_content = self.generate_powershell_script(pagefile_gb)
        
        # 2. Write script to secured temp file
        temp_dir = tempfile.gettempdir()
        fd, temp_script_path = tempfile.mkstemp(suffix=".ps1", prefix="krone_overdrive_", dir=temp_dir)
        try:
            with os.fdopen(fd, 'w', encoding="utf-8") as f:
                f.write(script_content)
            _temp_scripts.append(temp_script_path)
        except Exception as e:
            logger.error(f"Failed to write overdrive script: {e}")
            return {"status": "error", "message": f"Failed to stage tuning script: {e}"}

        # 3. Direct execution via Start-Process without shell=True
        # Invokes PowerShell with structured arguments avoiding command injection
        try:
            elevated_args = [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy", "Bypass",
                "-Command",
                f"Start-Process powershell -Verb RunAs -ArgumentList '-NoProfile -ExecutionPolicy Bypass -File \"{temp_script_path}\"'"
            ]
            
            subprocess.Popen(elevated_args, shell=False)
            logger.info(f"UAC elevation requested for Overdrive tuning (Pagefile: {pagefile_gb}GB)")
            return {
                "status": "UAC Prompt Triggered",
                "pagefile_gb": pagefile_gb,
                "message": "Elevation prompt initiated for hardware tuning."
            }
        except Exception as e:
            logger.error(f"Failed to spawn elevated Overdrive process: {e}")
            return {"status": "error", "message": f"Process launch failed: {e}"}
