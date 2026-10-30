"""
Clean Room Sandbox for KroneForge Code Verification.
Supports multi-language verification (Python, JavaScript, Rust) routing to Firecracker MicroVM
where available, with hardened isolated subprocess containment fallback.
"""

import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)


class CleanRoomSandbox:
    """
    Executes Python, JavaScript, or Rust code in an isolated environment.
    Allows the Critic agent to test-execute generated code before approval.
    """

    def __init__(self):
        self.firecracker_sandbox = None
        try:
            from krone.council.firecracker import FirecrackerSandbox
            kernel = "/opt/krone/os/vmlinux"
            rootfs = "/opt/krone/os/rootfs.ext4"
            if os.path.exists(kernel) and os.path.exists(rootfs):
                self.firecracker_sandbox = FirecrackerSandbox("clean-room", kernel, rootfs)
        except Exception:
            self.firecracker_sandbox = None

    def execute_python(self, code: str) -> str:
        """
        Executes Python securely. Routes to Firecracker if configured,
        otherwise executes in an isolated local temporary subprocess with timeouts.
        """
        if self.firecracker_sandbox:
            logger.info("[Clean Room] Routing execution to Firecracker microVM...")
            try:
                return self.firecracker_sandbox.execute_python(code)
            except Exception as e:
                logger.warning("[Clean Room] Firecracker run failed (%s). Falling back to local containment.", e)

        # Isolated local subprocess execution
        temp_dir = tempfile.mkdtemp(prefix="clean_room_py_")
        script_path = Path(temp_dir) / "run.py"
        try:
            script_path.write_text(code, encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONPATH"] = ""
            env["PYTHONUNBUFFERED"] = "1"

            result = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=6.0,
                env=env,
            )
            out = result.stdout
            if result.stderr:
                out += f"\nSTDERR:\n{result.stderr}"
            return out if out else "(No output emitted)"
        except subprocess.TimeoutExpired:
            return "ERROR: Execution timed out after 6.0s (Possible infinite loop or hang)."
        except Exception as e:
            return f"ERROR: Execution failed: {str(e)}"
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def execute_javascript(self, code: str) -> str:
        """Executes JavaScript using Deno (with zero permissions) or Node.js fallback."""
        runner = "deno" if shutil.which("deno") else "node" if shutil.which("node") else None
        if not runner:
            return "ERROR: Neither Deno nor Node.js found on system PATH."

        temp_dir = tempfile.mkdtemp(prefix="clean_room_js_")
        script_path = Path(temp_dir) / "run.js"
        try:
            script_path.write_text(code, encoding="utf-8")
            args = ["deno", "run", "--allow-none", str(script_path)] if runner == "deno" else ["node", str(script_path)]

            result = subprocess.run(
                args,
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=6.0,
            )
            out = result.stdout
            if result.stderr:
                out += f"\nSTDERR:\n{result.stderr}"
            return out if out else "(No output emitted)"
        except subprocess.TimeoutExpired:
            return "ERROR: Execution timed out."
        except Exception as e:
            return f"ERROR: Execution failed: {str(e)}"
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def execute_rust(self, code: str) -> str:
        """Compiles and executes Rust code within a temporary directory."""
        if not shutil.which("rustc"):
            return "ERROR: Rust compiler (rustc) not found on system PATH."

        temp_dir = tempfile.mkdtemp(prefix="clean_room_rs_")
        rs_path = Path(temp_dir) / "main.rs"
        exe_path = Path(temp_dir) / ("main.exe" if os.name == "nt" else "main")

        try:
            rs_path.write_text(code, encoding="utf-8")

            # Compile step
            compile_res = subprocess.run(
                ["rustc", str(rs_path), "-o", str(exe_path)],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=10.0,
            )
            if compile_res.returncode != 0:
                return f"COMPILER ERROR:\n{compile_res.stderr}"

            # Execute step
            exec_res = subprocess.run(
                [str(exe_path)],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                timeout=6.0,
            )
            out = exec_res.stdout
            if exec_res.stderr:
                out += f"\nSTDERR:\n{exec_res.stderr}"
            return out if out else "(No output emitted)"
        except subprocess.TimeoutExpired:
            return "ERROR: Execution timed out."
        except Exception as e:
            return f"ERROR: Execution failed: {str(e)}"
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
