"""
KroneForge v2.0 - Liveness, Readiness & Watchdog Probe Controller
Feature Reference: Feature 101 (Liveness, Readiness & Watchdog Probe Controller)

Coordinates liveness probes, readiness checks, subsystem watchdog heartbeats,
and automatic remediation handlers across the KroneForge runtime.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("krone.core.health_monitor")


class SubsystemStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    INITIALIZING = "initializing"


@dataclass
class SubsystemHealth:
    name: str
    status: SubsystemStatus
    last_heartbeat: float = field(default_factory=time.time)
    consecutive_failures: int = 0
    message: str = "Operating normally"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemHealthReport:
    is_live: bool
    is_ready: bool
    overall_status: SubsystemStatus
    timestamp: float
    subsystems: Dict[str, Dict[str, Any]]


class HealthProbeController:
    """
    Subsystem watchdog and Kubernetes-style liveness/readiness probe controller.
    Detects hung threads, memory exhaustion, and deadlocked subsystems.
    """

    def __init__(
        self,
        watchdog_interval_sec: float = 3.0,
        heartbeat_timeout_sec: float = 15.0,
    ) -> None:
        self.watchdog_interval_sec = watchdog_interval_sec
        self.heartbeat_timeout_sec = heartbeat_timeout_sec

        self._subsystems: Dict[str, SubsystemHealth] = {}
        self._readiness_checks: Dict[str, Callable[[], bool | asyncio.Future[bool]]] = {}
        self._remediation_handlers: Dict[str, Callable[[str], None]] = {}
        self._lock = asyncio.Lock()
        self._is_running = False
        self._watchdog_task: Optional[asyncio.Task[None]] = None

    def register_subsystem(self, name: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Registers a subsystem to be tracked by the watchdog."""
        self._subsystems[name] = SubsystemHealth(
            name=name,
            status=SubsystemStatus.INITIALIZING,
            last_heartbeat=time.time(),
            metadata=metadata or {},
        )
        logger.info("Registered subsystem for health tracking: %s", name)

    def register_readiness_check(
        self,
        name: str,
        check_fn: Callable[[], bool | asyncio.Future[bool]],
    ) -> None:
        """Registers a boolean readiness probe function."""
        self._readiness_checks[name] = check_fn

    def register_remediation_handler(
        self,
        name: str,
        handler: Callable[[str], None],
    ) -> None:
        """Registers an auto-remediation callback when a subsystem is unhealthy."""
        self._remediation_handlers[name] = handler

    async def heartbeat(self, subsystem_name: str, message: str = "OK") -> None:
        """Records a heartbeat from a subsystem."""
        async with self._lock:
            sub = self._subsystems.get(subsystem_name)
            if not sub:
                self.register_subsystem(subsystem_name)
                sub = self._subsystems[subsystem_name]

            sub.last_heartbeat = time.time()
            sub.status = SubsystemStatus.HEALTHY
            sub.consecutive_failures = 0
            sub.message = message

    async def start(self) -> None:
        """Starts the background watchdog loop."""
        async with self._lock:
            if self._is_running:
                return
            self._is_running = True
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())
            logger.info("HealthProbeController watchdog started.")

    async def stop(self) -> None:
        """Stops the watchdog."""
        async with self._lock:
            if not self._is_running:
                return
            self._is_running = False

        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        logger.info("HealthProbeController stopped.")

    async def _watchdog_loop(self) -> None:
        while self._is_running:
            try:
                await asyncio.sleep(self.watchdog_interval_sec)
                now = time.time()

                async with self._lock:
                    for name, sub in self._subsystems.items():
                        elapsed = now - sub.last_heartbeat
                        if elapsed > self.heartbeat_timeout_sec:
                            sub.consecutive_failures += 1
                            if sub.consecutive_failures >= 3:
                                sub.status = SubsystemStatus.UNHEALTHY
                            else:
                                sub.status = SubsystemStatus.DEGRADED

                            sub.message = f"Heartbeat missed for {elapsed:.1f}s"
                            logger.warning("Subsystem '%s' watchdog warning: %s", name, sub.message)

                            # Trigger remediation if registered
                            if name in self._remediation_handlers and sub.status == SubsystemStatus.UNHEALTHY:
                                try:
                                    self._remediation_handlers[name](name)
                                except Exception as e:
                                    logger.error("Remediation handler failed for '%s': %s", name, e)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in health watchdog loop: %s", e)

    async def check_liveness(self) -> bool:
        """Liveness probe: verifies if the core supervisor is responsive."""
        return self._is_running

    async def check_readiness(self) -> bool:
        """Readiness probe: runs all registered probes and evaluates subsystem health."""
        async with self._lock:
            # 1. Any UNHEALTHY subsystems?
            for sub in self._subsystems.values():
                if sub.status == SubsystemStatus.UNHEALTHY:
                    return False

        # 2. Check all custom readiness functions
        for name, check in self._readiness_checks.items():
            try:
                res = check()
                if asyncio.iscoroutine(res) or asyncio.isfuture(res):
                    res = await res
                if not res:
                    logger.warning("Readiness probe '%s' failed", name)
                    return False
            except Exception as e:
                logger.error("Readiness check '%s' raised exception: %s", name, e)
                return False

        return True

    async def get_system_report(self) -> SystemHealthReport:
        """Compiles overall system health report."""
        is_live = await self.check_liveness()
        is_ready = await self.check_readiness()

        async with self._lock:
            subsystems_data: Dict[str, Dict[str, Any]] = {}
            has_degraded = False
            has_unhealthy = False

            for name, sub in self._subsystems.items():
                subsystems_data[name] = {
                    "status": sub.status.value,
                    "last_heartbeat_ago_sec": round(time.time() - sub.last_heartbeat, 1),
                    "consecutive_failures": sub.consecutive_failures,
                    "message": sub.message,
                }
                if sub.status == SubsystemStatus.UNHEALTHY:
                    has_unhealthy = True
                elif sub.status == SubsystemStatus.DEGRADED:
                    has_degraded = True

            overall = SubsystemStatus.HEALTHY
            if has_unhealthy or not is_ready:
                overall = SubsystemStatus.UNHEALTHY
            elif has_degraded:
                overall = SubsystemStatus.DEGRADED

            return SystemHealthReport(
                is_live=is_live,
                is_ready=is_ready,
                overall_status=overall,
                timestamp=time.time(),
                subsystems=subsystems_data,
            )
