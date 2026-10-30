"""
KroneForge v2.0 - Multi-Subsystem Drain & Graceful Shutdown Orchestrator
Feature Reference: Feature 111 (Multi-Subsystem Drain & Graceful Shutdown Orchestrator)

Coordinates a 5-phase zero-downtime shutdown sequence:
Phase 1: Ingress drain (reject new requests)
Phase 2: In-flight task drain (wait for active inference and AST patches)
Phase 3: State persistence (flush WAL, vector indices, cost ledgers)
Phase 4: Resource deallocation (close IPC pipes, release GPU/VRAM slabs)
Phase 5: Process cleanup & termination.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Callable, Coroutine, Dict, List, Optional

logger = logging.getLogger("krone.core.graceful_shutdown")


class ShutdownPhase(IntEnum):
    PHASE_1_INGRESS_DRAIN = 1
    PHASE_2_TASK_DRAIN = 2
    PHASE_3_STATE_FLUSH = 3
    PHASE_4_RESOURCE_CLEANUP = 4
    PHASE_5_TERMINATION = 5


@dataclass
class ShutdownHandler:
    name: str
    phase: ShutdownPhase
    callback: Callable[[], Any | Coroutine[Any, Any, Any]]
    timeout_sec: float = 5.0


@dataclass
class ShutdownReport:
    success: bool
    duration_ms: float
    completed_handlers: List[str]
    failed_handlers: List[str]
    timed_out_handlers: List[str]


class GracefulShutdownOrchestrator:
    """
    Coordinates multi-phase graceful shutdown across all KroneForge daemons,
    ensuring zero state loss and clean socket/process unbinding.
    """

    def __init__(self, default_drain_timeout_sec: float = 10.0) -> None:
        self.default_drain_timeout_sec = default_drain_timeout_sec
        self._handlers: Dict[ShutdownPhase, List[ShutdownHandler]] = {
            phase: [] for phase in ShutdownPhase
        }
        self._is_shutting_down = False
        self._lock = asyncio.Lock()
        self._shutdown_event = asyncio.Event()

    @property
    def is_shutting_down(self) -> bool:
        return self._is_shutting_down

    def register_handler(
        self,
        name: str,
        phase: ShutdownPhase,
        callback: Callable[[], Any | Coroutine[Any, Any, Any]],
        timeout_sec: float = 5.0,
    ) -> None:
        """Registers a cleanup callback for a specific shutdown phase."""
        handler = ShutdownHandler(name=name, phase=phase, callback=callback, timeout_sec=timeout_sec)
        self._handlers[phase].append(handler)
        logger.debug("Registered shutdown handler '%s' in Phase %d", name, phase.value)

    def attach_signal_handlers(self) -> None:
        """Attaches SIGINT and SIGTERM handlers to trigger orchestrator."""
        loop = asyncio.get_event_loop()

        def _handle_signal(sig_name: str) -> None:
            logger.info("Received signal %s; initiating graceful shutdown...", sig_name)
            asyncio.create_task(self.execute_shutdown())

        if sys.platform != "win32":
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, lambda s=sig.name: _handle_signal(s))
        else:
            # On Windows, register standard signal fallback
            try:
                signal.signal(signal.SIGINT, lambda s, f: _handle_signal("SIGINT"))
                signal.signal(signal.SIGTERM, lambda s, f: _handle_signal("SIGTERM"))
            except Exception:
                pass

    async def execute_shutdown(self) -> ShutdownReport:
        """Executes the full 5-phase shutdown sequence."""
        async with self._lock:
            if self._is_shutting_down:
                await self._shutdown_event.wait()
                return ShutdownReport(success=True, duration_ms=0.0, completed_handlers=[], failed_handlers=[], timed_out_handlers=[])
            self._is_shutting_down = True

        start_time = time.time()
        completed: List[str] = []
        failed: List[str] = []
        timed_out: List[str] = []

        logger.info("=== BEGINNING KRONEFORGE 5-PHASE GRACEFUL SHUTDOWN ===")

        for phase in (
            ShutdownPhase.PHASE_1_INGRESS_DRAIN,
            ShutdownPhase.PHASE_2_TASK_DRAIN,
            ShutdownPhase.PHASE_3_STATE_FLUSH,
            ShutdownPhase.PHASE_4_RESOURCE_CLEANUP,
            ShutdownPhase.PHASE_5_TERMINATION,
        ):
            handlers = self._handlers[phase]
            logger.info("Executing Shutdown Phase %d (%s) with %d handlers...", phase.value, phase.name, len(handlers))

            for h in handlers:
                try:
                    logger.debug("Invoking handler '%s' (timeout: %.1fs)...", h.name, h.timeout_sec)
                    if asyncio.iscoroutinefunction(h.callback):
                        await asyncio.wait_for(h.callback(), timeout=h.timeout_sec)
                    else:
                        await asyncio.wait_for(asyncio.to_thread(h.callback), timeout=h.timeout_sec)
                    completed.append(h.name)
                except asyncio.TimeoutError:
                    logger.warning("Shutdown handler '%s' timed out after %.1fs", h.name, h.timeout_sec)
                    timed_out.append(h.name)
                except Exception as e:
                    logger.error("Shutdown handler '%s' raised exception: %s", h.name, e)
                    failed.append(h.name)

        duration_ms = (time.time() - start_time) * 1000.0
        success = (len(failed) == 0 and len(timed_out) == 0)

        logger.info(
            "=== SHUTDOWN COMPLETE in %.1fms (Completed: %d, Failed: %d, Timed Out: %d) ===",
            duration_ms,
            len(completed),
            len(failed),
            len(timed_out),
        )

        self._shutdown_event.set()
        return ShutdownReport(
            success=success,
            duration_ms=duration_ms,
            completed_handlers=completed,
            failed_handlers=failed,
            timed_out_handlers=timed_out,
        )
