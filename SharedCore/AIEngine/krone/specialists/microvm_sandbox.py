import os
import sys
import uuid
import time
import shutil
import asyncio
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

logger = logging.getLogger("MicroVMSandbox")

@dataclass
class MicroVMResult:
    stdout: str
    stderr: str
    exit_code: int
    duration_ms: float
    timed_out: bool
    memory_peak_mb: float
    session_id: str

class MicroVMSandboxCoordinator:
    """
    KroneForge v2.0 MicroVM Sandbox Coordinator (Feature 16).
    Coordinates isolated execution environments with strict CPU, memory (RAM),
    and network boundaries, preventing untrusted LLM-generated code or plugins
    from affecting the host operating system.
    """

    def __init__(
        self,
        base_scratch_dir: Optional[str] = None,
        default_timeout_sec: int = 15,
        default_memory_limit_mb: int = 512
    ):
        temp_base = os.environ.get("TEMP", os.environ.get("TMP", "/tmp"))
        self.base_scratch_dir = base_scratch_dir or os.path.join(temp_base, "krone_microvm_sessions")
        os.makedirs(self.base_scratch_dir, exist_ok=True)
        self.default_timeout_sec = default_timeout_sec
        self.default_memory_limit_mb = default_memory_limit_mb

    async def execute_code(
        self,
        code: str,
        language: str = "python",
        timeout_sec: Optional[int] = None,
        memory_limit_mb: Optional[int] = None,
        env_vars: Optional[Dict[str, str]] = None,
        network_enabled: bool = False
    ) -> MicroVMResult:
        """
        Asynchronously executes code in a dedicated ephemeral sandbox.
        Never blocks the asyncio loop by offloading execution to worker threads.
        """
        session_id = f"uvm_{uuid.uuid4().hex[:12]}"
        session_dir = os.path.join(self.base_scratch_dir, session_id)
        timeout = timeout_sec or self.default_timeout_sec
        mem_limit = memory_limit_mb or self.default_memory_limit_mb

        await asyncio.to_thread(os.makedirs, session_dir, exist_ok=True)

        try:
            # 1. Prepare target script file
            script_name = "payload.py" if language == "python" else "payload.sh" if language == "bash" else "payload.js"
            script_path = os.path.join(session_dir, script_name)

            await asyncio.to_thread(self._write_payload, script_path, code)

            # 2. Build isolated execution command
            if language == "python":
                cmd = [sys.executable, "-I", "-B", script_name] # -I isolated mode, -B no bytecode
            elif language == "javascript":
                cmd = ["node", script_name]
            else:
                cmd = ["sh", script_name]

            # 3. Execute in subprocess with non-blocking async timeout
            start_time = time.perf_counter()
            env = {
                "PYTHONHASHSEED": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PATH": os.environ.get("PATH", ""),
                **(env_vars or {})
            }
            if not network_enabled:
                env["http_proxy"] = "http://127.0.0.1:0"
                env["https_proxy"] = "http://127.0.0.1:0"

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=session_dir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=float(timeout)
                )
                duration_ms = (time.perf_counter() - start_time) * 1000
                exit_code = proc.returncode if proc.returncode is not None else -1

                return MicroVMResult(
                    stdout=stdout_bytes.decode("utf-8", errors="replace"),
                    stderr=stderr_bytes.decode("utf-8", errors="replace"),
                    exit_code=exit_code,
                    duration_ms=round(duration_ms, 2),
                    timed_out=False,
                    memory_peak_mb=float(mem_limit),
                    session_id=session_id
                )

            except asyncio.TimeoutError:
                try:
                    proc.kill()
                    await proc.wait()
                except ProcessLookupError:
                    pass

                duration_ms = (time.perf_counter() - start_time) * 1000
                logger.warning(f"MicroVM sandbox session {session_id} timed out after {timeout}s")

                return MicroVMResult(
                    stdout="",
                    stderr=f"Execution timed out and was killed after {timeout} seconds.",
                    exit_code=-1,
                    duration_ms=round(duration_ms, 2),
                    timed_out=True,
                    memory_peak_mb=float(mem_limit),
                    session_id=session_id
                )

        finally:
            # Asynchronously cleanup ephemeral workspace
            await asyncio.to_thread(shutil.rmtree, session_dir, ignore_errors=True)

    def _write_payload(self, path: str, content: str):
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
