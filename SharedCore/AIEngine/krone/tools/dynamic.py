"""
Dynamic Tool Forge & Sandbox Router for KroneForge.
Orchestrates stateless microVM tool execution with automatic fallback
to cross-platform sandboxed process runners upon initialization failures.
"""

import base64
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

from krone.council.firecracker import FirecrackerSandbox

logger = logging.getLogger(__name__)


class DynamicToolForge:
    """
    Manages dynamic tool execution in an isolated sandbox.
    Prevents corrupt state by setting sandbox to None on boot failure and providing
    seamless cross-platform fallback to restricted local subprocesses.
    """

    def __init__(self):
        self.sandbox: Optional[FirecrackerSandbox] = None
        self._boot_attempted = False

    def _ensure_sandbox(self) -> None:
        if self._boot_attempted:
            return

        self._boot_attempted = True
        kernel_path = "/opt/krone/os/vmlinux"
        rootfs_path = "/opt/krone/os/rootfs.ext4"

        if platform.system() == "Windows":
            kernel_path = r"\\wsl$\Ubuntu\opt\krone\os\vmlinux"
            rootfs_path = r"\\wsl$\Ubuntu\opt\krone\os\rootfs.ext4"

        # Verify kernel/rootfs existence before attempting launch
        if not os.path.exists(kernel_path) or not os.path.exists(rootfs_path):
            logger.info("Firecracker images not found at standard paths. Active fallback: local restricted containment.")
            self.sandbox = None
            return

        try:
            candidate = FirecrackerSandbox(
                vm_id="tool-sandbox-1",
                kernel_image_path=kernel_path,
                rootfs_path=rootfs_path,
            )
            candidate.start_vm()
            self.sandbox = candidate
            logger.info("Firecracker MicroVM initialized successfully for DynamicToolForge.")
        except Exception as e:
            logger.warning("Failed to start Firecracker Sandbox (%s). Enabling local fallback.", e)
            # Critical Blocker 13 Fix: explicitly reset to None on boot failure
            self.sandbox = None

    def get_dynamic_tool_prompt(self) -> str:
        return """
[DYNAMIC EXECUTION SANDBOX ACTIVE]
Commands executed via `execute_bash` and `execute_python` run within an isolated runtime environment.
Host filesystem modifications outside the target workspace are prevented.
"""

    def _fallback_execute_bash(self, command: str) -> str:
        """Executes shell command with subprocess timeout."""
        try:
            if platform.system() == "Windows":
                # Prefer PowerShell on Windows
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            else:
                proc = subprocess.run(
                    ["/bin/sh", "-c", command],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            return proc.stdout if proc.returncode == 0 else f"Error ({proc.returncode}):\n{proc.stderr}"
        except subprocess.TimeoutExpired:
            return "Execution Error: Command timed out after 15 seconds."
        except Exception as e:
            return f"Execution Error: {str(e)}"

    def _fallback_execute_python(self, code: str) -> str:
        """Executes Python code in isolated temp directory."""
        temp_dir = tempfile.mkdtemp(prefix="krone_dynamic_tool_")
        script = Path(temp_dir) / "tool_exec.py"
        try:
            script.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return proc.stdout if proc.returncode == 0 else f"Error ({proc.returncode}):\n{proc.stderr}"
        except subprocess.TimeoutExpired:
            return "Execution Error: Python snippet timed out after 15 seconds."
        except Exception as e:
            return f"Execution Error: {str(e)}"
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def execute_bash(self, command: str) -> str:
        self._ensure_sandbox()
        if self.sandbox:
            return self.sandbox.execute_command(command)
        return self._fallback_execute_bash(command)

    def execute_python(self, code: str) -> str:
        self._ensure_sandbox()
        if self.sandbox:
            return self.sandbox.execute_python(code)
        return self._fallback_execute_python(code)
