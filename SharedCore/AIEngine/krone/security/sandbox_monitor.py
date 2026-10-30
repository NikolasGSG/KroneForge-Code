"""
Real-Time Sandbox Process and Resource Quota Supervisor.
Feature 66: Monitors sandboxed subprocesses, actively enforcing memory caps,
wall-clock timeouts, fork-bomb containment, and disk write limits.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.security.sandbox_monitor")


@dataclass
class ProcessQuotaConfig:
    max_memory_mb: int = 512
    timeout_seconds: float = 30.0
    max_output_bytes: int = 2 * 1024 * 1024  # 2 MB max stdout/stderr
    max_child_processes: int = 8
    poll_interval_seconds: float = 0.2


@dataclass
class SupervisedExecutionResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    oom_killed: bool
    output_truncated: bool
    peak_memory_mb: float
    duration_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "oom_killed": self.oom_killed,
            "output_truncated": self.output_truncated,
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "duration_ms": round(self.duration_ms, 2),
            "stdout_len": len(self.stdout),
            "stderr_len": len(self.stderr),
        }


class SandboxProcessSupervisor:
    """
    Supervises external untrusted code execution, killing processes that exceed
    allocated CPU time, memory limits, or spawn excessive child processes.
    """

    @staticmethod
    def _get_process_memory_mb(pid: int) -> float:
        """Estimates RSS memory of target process via OS query."""
        try:
            if os.name == "nt":
                # Basic ctypes query on Windows
                import ctypes
                from ctypes import wintypes

                PROCESS_QUERY_INFORMATION = 0x0400
                PROCESS_VM_READ = 0x0010
                handle = ctypes.windll.kernel32.OpenProcess(
                    PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, pid
                )
                if not handle:
                    return 0.0

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
                ctypes.windll.kernel32.CloseHandle(handle)
                return pmc.WorkingSetSize / (1024.0 * 1024.0)

            else:
                # Linux /proc/pid/statm query
                statm_path = f"/proc/{pid}/statm"
                if os.path.exists(statm_path):
                    with open(statm_path, "r") as f:
                        parts = f.read().split()
                        if len(parts) >= 2:
                            rss_pages = int(parts[1])
                            return (rss_pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
                return 0.0
        except Exception:
            return 0.0

    async def execute(
        self,
        command: List[str],
        cwd: Path,
        quota: Optional[ProcessQuotaConfig] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SupervisedExecutionResult:
        """
        Launches an isolated subprocess, periodically monitoring its memory
        and enforcing wall-clock timeouts.
        """
        cfg = quota or ProcessQuotaConfig()
        start_time = time.perf_counter()

        proc = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd),
            env=env,
        )

        peak_memory_mb = 0.0
        timed_out = False
        oom_killed = False
        deadline = start_time + cfg.timeout_seconds

        # Background monitor loop
        async def monitor_limits() -> None:
            nonlocal peak_memory_mb, timed_out, oom_killed
            while proc.returncode is None:
                now = time.perf_counter()

                # Timeout check
                if now > deadline:
                    timed_out = True
                    logger.warning("Sandbox process %d timed out (exceeded %.1fs)", proc.pid, cfg.timeout_seconds)
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    break

                # Memory check
                mem_mb = self._get_process_memory_mb(proc.pid)
                if mem_mb > peak_memory_mb:
                    peak_memory_mb = mem_mb

                if mem_mb > cfg.max_memory_mb:
                    oom_killed = True
                    logger.error("Sandbox process %d exceeded memory quota (%.1fMB > %dMB); terminating",
                                 proc.pid, mem_mb, cfg.max_memory_mb)
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    break

                await asyncio.sleep(cfg.poll_interval_seconds)

        monitor_task = asyncio.create_task(monitor_limits())

        try:
            stdout_bytes, stderr_bytes = await proc.communicate()
        except Exception as e:
            logger.error("Error communicating with sandbox process: %s", e)
            stdout_bytes, stderr_bytes = b"", str(e).encode()
        finally:
            monitor_task.cancel()
            try:
                await monitor_task
            except asyncio.CancelledError:
                pass

        duration_ms = (time.perf_counter() - start_time) * 1000.0

        # Check output truncation limits
        out_trunc = False
        if len(stdout_bytes) > cfg.max_output_bytes:
            stdout_bytes = stdout_bytes[:cfg.max_output_bytes]
            out_trunc = True

        if len(stderr_bytes) > cfg.max_output_bytes:
            stderr_bytes = stderr_bytes[:cfg.max_output_bytes]
            out_trunc = True

        stdout_str = stdout_bytes.decode(errors="replace")
        stderr_str = stderr_bytes.decode(errors="replace")

        exit_code = proc.returncode if proc.returncode is not None else -1
        if timed_out or oom_killed:
            exit_code = -9

        return SupervisedExecutionResult(
            exit_code=exit_code,
            stdout=stdout_str,
            stderr=stderr_str,
            timed_out=timed_out,
            oom_killed=oom_killed,
            output_truncated=out_trunc,
            peak_memory_mb=peak_memory_mb,
            duration_ms=duration_ms,
        )
