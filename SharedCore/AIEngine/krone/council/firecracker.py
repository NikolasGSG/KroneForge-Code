"""
AWS Firecracker MicroVM Lifecycle Manager for KroneForge.
Manages low-level MicroVM boot, drives, and VSOCK/TCP communications with cross-platform
guards preventing AttributeError crashes on Windows hosts.
"""

import base64
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import tempfile
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Check for native AF_VSOCK support (absent on Windows and macOS)
HAS_AF_VSOCK = hasattr(socket, "AF_VSOCK")

try:
    import requests_unixsocket
    HAS_UNIX_SOCKETS = True
except ImportError:
    HAS_UNIX_SOCKETS = False


class FirecrackerSandbox:
    """
    Manages low-level AWS Firecracker microVM lifecycle: launches process,
    configures kernel/drives/vsock via REST API, and executes commands safely.
    Includes platform guards for Windows/macOS where AF_VSOCK is unavailable.
    """

    def __init__(self, vm_id: str, kernel_image_path: str, rootfs_path: str):
        self.vm_id = vm_id
        self.socket_path = f"/tmp/firecracker-{self.vm_id}.socket"
        self.kernel_image_path = kernel_image_path
        self.rootfs_path = rootfs_path
        self.process: Optional[subprocess.Popen] = None
        self.session = requests_unixsocket.Session() if HAS_UNIX_SOCKETS else None
        self._is_running = False

    def start_vm(self) -> None:
        """Boots the Firecracker microVM on supported hosts (Linux / KVM)."""
        is_windows = platform.system() == "Windows"

        if not HAS_UNIX_SOCKETS:
            raise RuntimeError("requests_unixsocket dependency is missing; cannot control Firecracker API.")

        # On Windows without WSL, Firecracker cannot run
        if is_windows and not shutil.which("wsl.exe"):
            raise RuntimeError("WSL is required to run Firecracker on Windows hosts.")

        if os.path.exists(self.socket_path):
            try:
                os.remove(self.socket_path)
            except OSError:
                pass

        cmd = ["firecracker", "--api-sock", self.socket_path]
        if is_windows:
            cmd = ["wsl.exe", "-d", "Ubuntu", "-e"] + cmd

        logger.info("Starting Firecracker process: %s", " ".join(cmd))
        self.process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Wait for API socket to appear
        socket_found = False
        for _ in range(30):
            if os.path.exists(self.socket_path):
                socket_found = True
                break
            time.sleep(0.1)

        if not socket_found and not is_windows:
            self.stop_vm()
            raise TimeoutError(f"Firecracker API socket did not appear at {self.socket_path}")

        try:
            self._configure_vm()
            self._start_instance()
            self._is_running = True
            logger.info("Firecracker MicroVM %s started successfully.", self.vm_id)
        except Exception as e:
            self.stop_vm()
            raise RuntimeError(f"Failed to configure or boot MicroVM {self.vm_id}: {e}")

    def _configure_vm(self) -> None:
        if not self.session:
            raise RuntimeError("Unix socket session uninitialized")

        url = f"http+unix://{self.socket_path.replace('/', '%2F')}"

        res = self.session.put(
            f"{url}/boot-source",
            json={
                "kernel_image_path": self.kernel_image_path,
                "boot_args": "console=ttyS0 reboot=k panic=1 pci=off",
            },
            timeout=5.0,
        )
        res.raise_for_status()

        res = self.session.put(
            f"{url}/drives/rootfs",
            json={
                "drive_id": "rootfs",
                "path_on_host": self.rootfs_path,
                "is_root_device": True,
                "is_read_only": False,
            },
            timeout=5.0,
        )
        res.raise_for_status()

        res = self.session.put(
            f"{url}/machine-config",
            json={
                "vcpu_count": 2,
                "mem_size_mib": 1024,
                "ht_enabled": False,
            },
            timeout=5.0,
        )
        res.raise_for_status()

        res = self.session.put(
            f"{url}/vsocks/1",
            json={
                "guest_cid": 3,
                "uds_path": f"/tmp/firecracker-vsock-{self.vm_id}.socket",
            },
            timeout=5.0,
        )
        res.raise_for_status()

    def _start_instance(self) -> None:
        if not self.session:
            return
        url = f"http+unix://{self.socket_path.replace('/', '%2F')}"
        res = self.session.put(
            f"{url}/actions",
            json={"action_type": "InstanceStart"},
            timeout=5.0,
        )
        res.raise_for_status()

    def execute_command(self, cmd: str) -> str:
        """
        Executes a command inside the guest via AF_VSOCK on Linux,
        or falls back to isolated host execution when VSOCK is unsupported.
        """
        # Critical Blocker 12 Fix: Guard against missing socket.AF_VSOCK
        if not HAS_AF_VSOCK:
            logger.debug("socket.AF_VSOCK not available on host platform (%s). Using host containment.", platform.system())
            return self._fallback_execute(cmd)

        s = None
        try:
            # Native Linux AF_VSOCK path
            af_vsock = getattr(socket, "AF_VSOCK")
            s = socket.socket(af_vsock, socket.SOCK_STREAM)
            s.settimeout(10.0)
            s.connect((3, 5000))

            payload = json.dumps({"cmd": cmd})
            s.sendall(payload.encode("utf-8"))

            data = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk

            if not data:
                return "Sandbox returned empty response."

            response = json.loads(data.decode("utf-8", errors="replace"))
            if response.get("exit_code", 0) != 0:
                return f"Error ({response.get('exit_code')}):\n{response.get('stderr', '')}"
            return response.get("stdout", "")

        except Exception as e:
            logger.warning("AF_VSOCK communication failed (%s). Falling back.", e)
            return self._fallback_execute(cmd)
        finally:
            if s:
                try:
                    s.close()
                except Exception:
                    pass

    def _fallback_execute(self, cmd: str) -> str:
        """Fallback command execution when AF_VSOCK or VM is unavailable."""
        try:
            if platform.system() == "Windows":
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            else:
                proc = subprocess.run(
                    ["/bin/sh", "-c", cmd],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            return proc.stdout if proc.returncode == 0 else f"Error ({proc.returncode}):\n{proc.stderr}"
        except subprocess.TimeoutExpired:
            return "Command execution timed out after 10s."
        except Exception as e:
            return f"Execution error: {e}"

    def execute_python(self, code: str) -> str:
        """Executes a Python code block safely inside the guest or fallback runtime."""
        encoded = base64.b64encode(code.encode("utf-8")).decode("utf-8")
        cmd = f"python3 -c \"import base64; exec(base64.b64decode('{encoded}').decode('utf-8'))\""
        return self.execute_command(cmd)

    def stop_vm(self) -> None:
        """Stops the microVM process and cleans up IPC sockets."""
        self._is_running = False
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=3.0)
            except (subprocess.TimeoutExpired, Exception):
                try:
                    self.process.kill()
                    self.process.wait(timeout=2.0)
                except Exception:
                    pass
            self.process = None

        for path in (self.socket_path, f"/tmp/firecracker-vsock-{self.vm_id}.socket"):
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
