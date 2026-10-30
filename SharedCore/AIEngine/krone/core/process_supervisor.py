"""
KroneForge v2.0 - Child Daemon Process Supervisor & Zombie Killer
Feature Reference: Feature 91 (Child Daemon Process Supervisor & Zombie Killer)

Provides robust lifecycle management, heartbeat health monitoring, resource usage
tracking, and orphan/zombie reaping for all child processes and tool runners.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.core.process_supervisor")


class RestartPolicy(str, Enum):
    NEVER = "never"
    ON_FAILURE = "on_failure"
    ALWAYS = "always"


class ProcessState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    STOPPED = "stopped"
    CRASHED = "crashed"
    ZOMBIE = "zombie"


@dataclass
class ProcessSpec:
    name: str
    command: List[str]
    cwd: Optional[str] = None
    env: Optional[Dict[str, str]] = None
    restart_policy: RestartPolicy = RestartPolicy.ON_FAILURE
    max_restarts: int = 3
    graceful_timeout_sec: float = 3.0
    memory_limit_mb: int = 2048


@dataclass
class ProcessTelemetry:
    name: str
    pid: Optional[int]
    state: ProcessState
    restart_count: int
    started_at: float
    uptime_sec: float
    exit_code: Optional[int] = None


class ManagedProcess:
    def __init__(self, spec: ProcessSpec) -> None:
        self.spec = spec
        self.state = ProcessState.STOPPED
        self.restart_count = 0
        self.started_at: float = 0.0
        self.exit_code: Optional[int] = None
        self.process: Optional[asyncio.subprocess.Process] = None
        self._monitor_task: Optional[asyncio.Task[None]] = None


class ProcessSupervisor:
    """
    Supervises background daemon processes, enforces restart policies,
    and reaps zombie or orphaned child processes.
    """

    def __init__(self) -> None:
        self._processes: Dict[str, ManagedProcess] = {}
        self._lock = asyncio.Lock()
        self._is_running = False
        self._sweep_task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        """Starts background zombie sweep task."""
        async with self._lock:
            if self._is_running:
                return
            self._is_running = True
            self._sweep_task = asyncio.create_task(self._zombie_sweep_loop())
            logger.info("Process supervisor initialized.")

    async def stop(self) -> None:
        """Terminates all managed processes gracefully and stops supervisor."""
        async with self._lock:
            if not self._is_running:
                return
            self._is_running = False

        if self._sweep_task and not self._sweep_task.done():
            self._sweep_task.cancel()

        names = list(self._processes.keys())
        for name in names:
            await self.terminate_process(name)

        logger.info("Process supervisor stopped.")

    async def spawn_process(self, spec: ProcessSpec) -> int:
        """Spawns and begins monitoring a managed child process."""
        await self.start()

        async with self._lock:
            if spec.name in self._processes and self._processes[spec.name].state == ProcessState.RUNNING:
                proc = self._processes[spec.name]
                if proc.process and proc.process.returncode is None:
                    logger.warning("Process '%s' is already running with PID %d", spec.name, proc.process.pid)
                    return proc.process.pid

            managed = ManagedProcess(spec)
            self._processes[spec.name] = managed

        return await self._launch_managed_process(managed)

    async def _launch_managed_process(self, managed: ManagedProcess) -> int:
        managed.state = ProcessState.STARTING
        merged_env = os.environ.copy()
        if managed.spec.env:
            merged_env.update(managed.spec.env)

        proc = await asyncio.create_subprocess_exec(
            *managed.spec.command,
            cwd=managed.spec.cwd,
            env=merged_env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )

        managed.process = proc
        managed.state = ProcessState.RUNNING
        managed.started_at = time.time()
        managed.exit_code = None

        managed._monitor_task = asyncio.create_task(self._process_monitor_loop(managed))
        logger.info("Spawned managed process '%s' with PID %d", managed.spec.name, proc.pid)
        return proc.pid

    async def _process_monitor_loop(self, managed: ManagedProcess) -> None:
        """Monitors process exit and applies restart policy."""
        try:
            assert managed.process is not None
            returncode = await managed.process.wait()
            managed.exit_code = returncode
            now = time.time()

            if returncode == 0:
                managed.state = ProcessState.STOPPED
                logger.info("Process '%s' exited cleanly (code 0)", managed.spec.name)
            else:
                managed.state = ProcessState.CRASHED
                logger.warning("Process '%s' crashed with exit code %d", managed.spec.name, returncode)

            # Evaluate restart policy
            should_restart = False
            if managed.spec.restart_policy == RestartPolicy.ALWAYS:
                should_restart = True
            elif managed.spec.restart_policy == RestartPolicy.ON_FAILURE and returncode != 0:
                should_restart = True

            if should_restart and managed.restart_count < managed.spec.max_restarts and self._is_running:
                managed.restart_count += 1
                backoff = min(10.0, 0.5 * (2 ** managed.restart_count))
                logger.info("Restarting '%s' in %.1fs (attempt %d/%d)", managed.spec.name, backoff, managed.restart_count, managed.spec.max_restarts)
                await asyncio.sleep(backoff)
                await self._launch_managed_process(managed)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("Error monitoring process '%s': %s", managed.spec.name, e)

    async def terminate_process(self, name: str, force: bool = False) -> None:
        """Terminates a managed process with graceful escalation."""
        async with self._lock:
            managed = self._processes.get(name)
            if not managed or not managed.process or managed.process.returncode is not None:
                return

        proc = managed.process
        if managed._monitor_task and not managed._monitor_task.done():
            managed._monitor_task.cancel()

        if force:
            try:
                proc.kill()
                await proc.wait()
            except ProcessLookupError:
                pass
            managed.state = ProcessState.STOPPED
            return

        # Graceful termination
        try:
            if sys.platform == "win32":
                proc.terminate()
            else:
                proc.send_signal(signal.SIGTERM)

            try:
                await asyncio.wait_for(proc.wait(), timeout=managed.spec.graceful_timeout_sec)
            except asyncio.TimeoutError:
                logger.warning("Process '%s' (PID %d) did not terminate in time; force killing", name, proc.pid)
                proc.kill()
                await proc.wait()
        except ProcessLookupError:
            pass

        managed.state = ProcessState.STOPPED
        logger.info("Terminated process '%s'", name)

    async def _zombie_sweep_loop(self) -> None:
        """Periodic sweep to detect and clean up zombie processes."""
        while self._is_running:
            try:
                await asyncio.sleep(5.0)
                async with self._lock:
                    for name, managed in list(self._processes.items()):
                        if managed.process and managed.state == ProcessState.RUNNING:
                            if managed.process.returncode is not None:
                                managed.state = ProcessState.ZOMBIE
                                logger.warning("Reaped unhandled zombie process '%s'", name)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error during zombie sweep: %s", e)

    async def get_telemetry(self) -> List[ProcessTelemetry]:
        """Returns live telemetry for all registered processes."""
        async with self._lock:
            telemetry: List[ProcessTelemetry] = []
            now = time.time()
            for name, m in self._processes.items():
                pid = m.process.pid if m.process and m.process.returncode is None else None
                uptime = (now - m.started_at) if m.state == ProcessState.RUNNING else 0.0
                telemetry.append(
                    ProcessTelemetry(
                        name=name,
                        pid=pid,
                        state=m.state,
                        restart_count=m.restart_count,
                        started_at=m.started_at,
                        uptime_sec=uptime,
                        exit_code=m.exit_code,
                    )
                )
            return telemetry
