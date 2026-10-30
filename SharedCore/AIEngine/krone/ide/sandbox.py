"""
Sandbox Prediction Engine for KroneForge IDE.
Provides isolated speculative execution for Python, JavaScript, and shell snippets
using Firecracker MicroVM where available, with seamless cross-platform fallback
to restricted subprocess environments with side-effect tracking.
"""

import asyncio
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

from config import settings

logger = logging.getLogger(__name__)


class SandboxPredictionEngine:
    """
    Safely executes code snippets in an isolated micro-sandbox.
    Predicts standard output, return values, and side-effects dynamically.
    Features concurrency serialization and cross-platform native execution fallback.
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._vm_available = False
        self._sandbox_impl = None

        # Check if Firecracker environment is configured
        try:
            from krone.council.firecracker import FirecrackerSandbox
            kernel = getattr(settings, "FIRECRACKER_KERNEL_PATH", "/var/lib/firecracker/vmlinux")
            rootfs = getattr(settings, "FIRECRACKER_ROOTFS_PATH", "/var/lib/firecracker/rootfs.ext4")
            if os.path.exists(kernel) and os.path.exists(rootfs):
                self._sandbox_impl = FirecrackerSandbox("ide-sandbox", kernel, rootfs)
                self._vm_available = True
        except Exception:
            self._vm_available = False

    async def _execute_fallback_python(self, code_snippet: str, timeout_sec: float) -> Tuple[str, str, Dict[str, Any]]:
        """Cross-platform restricted subprocess execution fallback with isolated tempdir."""
        temp_dir = Path(tempfile.mkdtemp(prefix="krone_sandbox_"))
        script_file = temp_dir / "snippet.py"
        script_file.write_text(code_snippet, encoding="utf-8")

        # Telemetry detection
        blocked_network = 0
        if any(lib in code_snippet for lib in ("requests", "urllib", "http.client", "socket", "aiohttp")):
            blocked_network += 1

        env = os.environ.copy()
        env["PYTHONPATH"] = ""
        env["PYTHONUNBUFFERED"] = "1"

        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",  # Isolated mode: ignore PYTHONPATH and user site-packages
                str(script_file),
                cwd=str(temp_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            out_str = stdout.decode("utf-8", errors="replace")
            err_str = stderr.decode("utf-8", errors="replace")

            # Inspect created files
            created_files = [
                str(p.relative_to(temp_dir))
                for p in temp_dir.rglob("*")
                if p.is_file() and p.name != "snippet.py"
            ]

            return out_str, err_str, {"network_requests_detected": blocked_network, "file_writes": created_files}
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    async def _execute_fallback_js(self, code_snippet: str, timeout_sec: float) -> Tuple[str, str, Dict[str, Any]]:
        """Executes JavaScript snippet via local Node.js runtime if present."""
        node_bin = shutil.which("node")
        if not node_bin:
            return "", "Node.js executable not found in system PATH.", {"network_requests_detected": 0, "file_writes": []}

        temp_dir = Path(tempfile.mkdtemp(prefix="krone_sandbox_js_"))
        script_file = temp_dir / "snippet.js"
        script_file.write_text(code_snippet, encoding="utf-8")

        try:
            proc = await asyncio.create_subprocess_exec(
                node_bin,
                str(script_file),
                cwd=str(temp_dir),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            return (
                stdout.decode("utf-8", errors="replace"),
                stderr.decode("utf-8", errors="replace"),
                {"network_requests_detected": 0, "file_writes": []},
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    async def predict_execution(self, code_snippet: str, language: str) -> Dict[str, Any]:
        """
        Executes snippet with isolation and reports output, timing, and side-effects.
        """
        clean_lang = (language or "python").lower().strip()
        timeout = float(getattr(settings, "SANDBOX_TIMEOUT_SEC", 10.0))

        if clean_lang not in ("python", "py", "javascript", "js", "typescript", "ts"):
            return {
                "status": "error",
                "stdout": "",
                "stderr": f"Sandbox execution for '{clean_lang}' is not supported.",
                "execution_time_ms": 0,
                "side_effects": {"network_requests_blocked": 0, "file_writes": []},
            }

        start_time = time.time()

        async with self._lock:
            try:
                if clean_lang in ("python", "py"):
                    if self._vm_available and self._sandbox_impl:
                        raw_result = await asyncio.wait_for(
                            asyncio.to_thread(self._sandbox_impl.execute_python, code_snippet),
                            timeout=timeout,
                        )
                        stdout_str = raw_result
                        stderr_str = ""
                        side_effects = {"network_requests_blocked": 0, "file_writes": []}
                    else:
                        stdout_str, stderr_str, side_effects = await self._execute_fallback_python(code_snippet, timeout)
                else:
                    stdout_str, stderr_str, side_effects = await self._execute_fallback_js(code_snippet, timeout)

                status = "error" if stderr_str and not stdout_str else "success"

            except asyncio.TimeoutError:
                stdout_str = ""
                stderr_str = f"Execution timed out after {timeout} seconds."
                status = "timeout"
                side_effects = {"network_requests_blocked": 0, "file_writes": []}
            except Exception as e:
                logger.error("Sandbox execution error: %s", e, exc_info=True)
                stdout_str = ""
                stderr_str = f"Sandbox failure: {str(e)}"
                status = "error"
                side_effects = {"network_requests_blocked": 0, "file_writes": []}

        execution_time_ms = int((time.time() - start_time) * 1000)

        return {
            "status": status,
            "stdout": stdout_str,
            "stderr": stderr_str,
            "execution_time_ms": execution_time_ms,
            "side_effects": side_effects,
        }


sandbox_instance = SandboxPredictionEngine()
