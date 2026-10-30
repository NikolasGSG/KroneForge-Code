"""
KroneForge v2.0 - Interactive PTY Terminal Session Multiplexer & Command Streaming
Feature Reference: Feature 75 (Interactive PTY Terminal Session Multiplexer & Command Streaming)

Provides persistent interactive terminal sessions, non-blocking asynchronous
streaming of stdout/stderr, ANSI filtering, command blacklists, and multiplexed PTY execution.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import re
import shlex
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Optional, Set

logger = logging.getLogger("krone.tools.terminal")

# Strip ANSI escape sequences
ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")

# Dangerous command patterns prohibited in managed terminal sessions
DANGEROUS_PATTERNS = [
    re.compile(r"^\s*rm\s+-[rR]f\s+/\s*$", re.IGNORECASE),
    re.compile(r"^\s*mkfs", re.IGNORECASE),
    re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", re.IGNORECASE),  # fork bomb
    re.compile(r"dd\s+if=.*of=/dev/sd", re.IGNORECASE),
]


class TerminalSecurityError(Exception):
    """Raised when a prohibited command is sent to the terminal."""
    pass


class SessionNotFoundError(Exception):
    """Raised when an operation targets a nonexistent or terminated session."""
    pass


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float


class TerminalSession:
    """Represents an active multiplexed shell process."""

    def __init__(
        self,
        session_id: str,
        process: asyncio.subprocess.Process,
        cwd: str,
        max_buffer_bytes: int = 10 * 1024 * 1024,  # 10 MB ring limit
    ) -> None:
        self.session_id = session_id
        self.process = process
        self.cwd = cwd
        self.created_at = time.time()
        self.max_buffer_bytes = max_buffer_bytes
        self._output_chunks: collections.deque[bytes] = collections.deque()
        self._current_buffer_size = 0
        self._subscribers: Set[asyncio.Queue[str]] = set()
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._lock = asyncio.Lock()

    @property
    def is_alive(self) -> bool:
        return self.process.returncode is None

    @property
    def exit_code(self) -> Optional[int]:
        return self.process.returncode

    def append_output(self, data: bytes) -> None:
        self._output_chunks.append(data)
        self._current_buffer_size += len(data)

        # Evict oldest chunks if exceeding memory threshold
        while self._current_buffer_size > self.max_buffer_bytes and self._output_chunks:
            evicted = self._output_chunks.popleft()
            self._current_buffer_size -= len(evicted)

        text = data.decode("utf-8", errors="replace")
        clean_text = ANSI_ESCAPE_RE.sub("", text)
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(clean_text)
            except asyncio.QueueFull:
                pass

    def get_full_output(self, strip_ansi: bool = True) -> str:
        raw = b"".join(self._output_chunks).decode("utf-8", errors="replace")
        return ANSI_ESCAPE_RE.sub("", raw) if strip_ansi else raw

    def add_subscriber(self, queue: asyncio.Queue[str]) -> None:
        self._subscribers.add(queue)

    def remove_subscriber(self, queue: asyncio.Queue[str]) -> None:
        self._subscribers.discard(queue)


class TerminalMultiplexer:
    """Manages concurrent shell sessions and streaming command execution."""

    def __init__(self, default_cwd: Optional[str | Path] = None) -> None:
        self._default_cwd = str(Path(default_cwd or Path.cwd()).resolve())
        self._sessions: Dict[str, TerminalSession] = {}
        self._lock = asyncio.Lock()

    async def create_session(
        self,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> str:
        """Spawns a new interactive shell session."""
        session_id = f"term_{uuid.uuid4().hex[:12]}"
        work_dir = cwd or self._default_cwd
        Path(work_dir).mkdir(parents=True, exist_ok=True)

        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)

        # Select shell based on platform
        if sys.platform == "win32":
            shell_cmd = ["powershell.exe", "-NoLogo", "-NoExit", "-Command", "-"]
        else:
            shell_cmd = ["/bin/bash", "-i"]

        process = await asyncio.create_subprocess_exec(
            *shell_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=work_dir,
            env=merged_env,
        )

        session = TerminalSession(session_id=session_id, process=process, cwd=work_dir)

        # Start background reader task
        session._reader_task = asyncio.create_task(self._session_read_loop(session))

        async with self._lock:
            self._sessions[session_id] = session

        logger.info("Spawned terminal session '%s' in %s", session_id, work_dir)
        return session_id

    async def _session_read_loop(self, session: TerminalSession) -> None:
        """Reads output continuously from the shell process stdout."""
        try:
            assert session.process.stdout is not None
            while True:
                chunk = await session.process.stdout.read(4096)
                if not chunk:
                    break
                session.append_output(chunk)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("Error reading from session '%s': %s", session.session_id, e)
        finally:
            await session.process.wait()

    def _validate_command_safety(self, command: str) -> None:
        for pat in DANGEROUS_PATTERNS:
            if pat.search(command):
                logger.warning("Blocked dangerous command: %s", command)
                raise TerminalSecurityError(f"Command execution blocked by security policy: {command}")

    async def write_input(self, session_id: str, input_str: str) -> None:
        """Writes input characters / command to an interactive session stdin."""
        self._validate_command_safety(input_str)

        async with self._lock:
            session = self._sessions.get(session_id)
            if not session or not session.is_alive:
                raise SessionNotFoundError(f"Session '{session_id}' is not active.")

        if not input_str.endswith("\n"):
            input_str += "\n"

        assert session.process.stdin is not None
        session.process.stdin.write(input_str.encode("utf-8"))
        await session.process.stdin.drain()

    async def stream_output(self, session_id: str) -> AsyncGenerator[str, None]:
        """Asynchronously yields live output chunks from the session."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                raise SessionNotFoundError(f"Session '{session_id}' not found.")

        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=1000)
        session.add_subscriber(queue)
        try:
            while session.is_alive or not queue.empty():
                try:
                    chunk = await asyncio.wait_for(queue.get(), timeout=0.2)
                    yield chunk
                except asyncio.TimeoutError:
                    if not session.is_alive and queue.empty():
                        break
        finally:
            session.remove_subscriber(queue)

    async def execute_command(
        self,
        command: str,
        cwd: Optional[str] = None,
        timeout_sec: float = 60.0,
        env: Optional[Dict[str, str]] = None,
    ) -> CommandResult:
        """Executes a single non-interactive command to completion with timeout."""
        self._validate_command_safety(command)
        work_dir = cwd or self._default_cwd
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)

        start_time = time.time()

        if sys.platform == "win32":
            args = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]
        else:
            args = ["/bin/bash", "-c", command]

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=work_dir,
            env=merged_env,
        )

        try:
            stdout_data, stderr_data = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            duration_ms = (time.time() - start_time) * 1000.0
            logger.warning("Command '%s' timed out after %.1fs", command, timeout_sec)
            return CommandResult(
                command=command,
                exit_code=-1,
                stdout="",
                stderr=f"Command timed out after {timeout_sec}s",
                duration_ms=duration_ms,
            )

        duration_ms = (time.time() - start_time) * 1000.0
        clean_out = ANSI_ESCAPE_RE.sub("", stdout_data.decode("utf-8", errors="replace"))
        clean_err = ANSI_ESCAPE_RE.sub("", stderr_data.decode("utf-8", errors="replace"))

        return CommandResult(
            command=command,
            exit_code=proc.returncode if proc.returncode is not None else -1,
            stdout=clean_out,
            stderr=clean_err,
            duration_ms=duration_ms,
        )

    async def terminate_session(self, session_id: str, force: bool = False) -> None:
        """Terminates an active session."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return

        if session.is_alive:
            try:
                if force:
                    session.process.kill()
                else:
                    session.process.terminate()
                await session.process.wait()
            except ProcessLookupError:
                pass

        if session._reader_task and not session._reader_task.done():
            session._reader_task.cancel()

        async with self._lock:
            self._sessions.pop(session_id, None)

        logger.info("Terminated session '%s'", session_id)

    async def close_all(self) -> None:
        """Terminates all open sessions."""
        session_ids = list(self._sessions.keys())
        for sid in session_ids:
            await self.terminate_session(sid, force=True)
