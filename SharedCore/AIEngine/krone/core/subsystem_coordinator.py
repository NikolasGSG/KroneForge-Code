"""
KroneForge v2.0 - Subsystem Dependency Graph & Startup Lifecycle Coordinator
Feature Reference: Feature 121 (Subsystem Dependency Graph & Startup Lifecycle Coordinator)

Coordinates the topological boot DAG of all KroneForge daemons and subsystems:
Level 0: Hardware telemetry, RingBuffer IPC
Level 1: Storage, WAL, Vector DB, Security
Level 2: Inference engines, Speculative decoding, KV caches
Level 3: Multi-agent swarm, P2P mesh, Deliberation council
Level 4: LSP Bridge, Telemetry streamers, Prometheus endpoints.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set

logger = logging.getLogger("krone.core.subsystem_coordinator")


class BootLevel(IntEnum):
    LEVEL_0_HARDWARE_IPC = 0
    LEVEL_1_STORAGE_SECURITY = 1
    LEVEL_2_INFERENCE_MODELS = 2
    LEVEL_3_SWARM_COUNCIL = 3
    LEVEL_4_INTERFACES_TELEMETRY = 4


class SubsystemState(str, Enum):
    REGISTERED = "registered"
    STARTING = "starting"
    READY = "ready"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class SubsystemNode:
    name: str
    boot_level: BootLevel
    start_fn: Callable[[], Any | Coroutine[Any, Any, Any]]
    stop_fn: Optional[Callable[[], Any | Coroutine[Any, Any, Any]]] = None
    dependencies: List[str] = field(default_factory=list)
    state: SubsystemState = SubsystemState.REGISTERED
    startup_duration_ms: float = 0.0
    error_message: Optional[str] = None


@dataclass
class CoordinatorStartupReport:
    success: bool
    total_subsystems: int
    levels_initialized: int
    duration_ms: float
    failed_subsystems: List[str]


class SubsystemCoordinator:
    """
    Coordinates topological dependency resolution, phased parallel startup,
    and cascading teardown across all KroneForge subsystems.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, SubsystemNode] = {}
        self._lock = asyncio.Lock()
        self._is_started = False

    def register_subsystem(
        self,
        name: str,
        boot_level: BootLevel,
        start_fn: Callable[[], Any | Coroutine[Any, Any, Any]],
        stop_fn: Optional[Callable[[], Any | Coroutine[Any, Any, Any]]] = None,
        dependencies: Optional[List[str]] = None,
    ) -> None:
        """Registers a subsystem in the coordinator DAG."""
        self._nodes[name] = SubsystemNode(
            name=name,
            boot_level=boot_level,
            start_fn=start_fn,
            stop_fn=stop_fn,
            dependencies=dependencies or [],
        )
        logger.debug("Registered subsystem '%s' at Boot Level %d", name, boot_level.value)

    async def start_all(self) -> CoordinatorStartupReport:
        """Starts all subsystems in topological order by boot levels."""
        async with self._lock:
            if self._is_started:
                return CoordinatorStartupReport(success=True, total_subsystems=len(self._nodes), levels_initialized=5, duration_ms=0.0, failed_subsystems=[])
            self._is_started = True

        start_time = time.time()
        failed_subsystems: List[str] = []
        levels = sorted(set(n.boot_level for n in self._nodes.values()))

        logger.info("=== STARTING KRONEFORGE SUBSYSTEM COORDINATOR (Levels 0-4) ===")

        for lvl in levels:
            level_nodes = [n for n in self._nodes.values() if n.boot_level == lvl]
            logger.info("Starting Boot Level %d (%d subsystems)...", lvl.value, len(level_nodes))

            async def _boot_single(node: SubsystemNode) -> bool:
                node_start = time.time()
                node.state = SubsystemState.STARTING

                # Verify all dependencies are READY
                for dep in node.dependencies:
                    dep_node = self._nodes.get(dep)
                    if not dep_node or dep_node.state != SubsystemState.READY:
                        node.state = SubsystemState.FAILED
                        node.error_message = f"Dependency '{dep}' is not READY"
                        logger.error("Subsystem '%s' failed: dependency '%s' not READY", node.name, dep)
                        return False

                try:
                    if asyncio.iscoroutinefunction(node.start_fn):
                        await node.start_fn()
                    else:
                        await asyncio.to_thread(node.start_fn)

                    node.state = SubsystemState.READY
                    node.startup_duration_ms = (time.time() - node_start) * 1000.0
                    logger.info("Subsystem '%s' READY in %.1fms", node.name, node.startup_duration_ms)
                    return True
                except Exception as e:
                    node.state = SubsystemState.FAILED
                    node.error_message = str(e)
                    logger.error("Subsystem '%s' startup crashed: %s", node.name, e)
                    return False

            results = await asyncio.gather(*[_boot_single(n) for n in level_nodes])
            for node, success in zip(level_nodes, results):
                if not success:
                    failed_subsystems.append(node.name)

            if failed_subsystems:
                logger.critical("Boot Level %d experienced fatal failures: %s; initiating emergency teardown", lvl.value, failed_subsystems)
                await self.stop_all()
                break

        duration_ms = (time.time() - start_time) * 1000.0
        overall_success = len(failed_subsystems) == 0

        logger.info("Subsystem startup finished in %.1fms (Success: %s)", duration_ms, overall_success)
        return CoordinatorStartupReport(
            success=overall_success,
            total_subsystems=len(self._nodes),
            levels_initialized=len(levels) if overall_success else 0,
            duration_ms=duration_ms,
            failed_subsystems=failed_subsystems,
        )

    async def stop_all(self) -> None:
        """Tears down all running subsystems in reverse topological order."""
        levels_reverse = sorted(set(n.boot_level for n in self._nodes.values()), reverse=True)

        for lvl in levels_reverse:
            level_nodes = [n for n in self._nodes.values() if n.boot_level == lvl and n.state == SubsystemState.READY]
            for node in level_nodes:
                if node.stop_fn:
                    try:
                        if asyncio.iscoroutinefunction(node.stop_fn):
                            await node.stop_fn()
                        else:
                            await asyncio.to_thread(node.stop_fn)
                    except Exception as e:
                        logger.error("Error stopping subsystem '%s': %s", node.name, e)
                node.state = SubsystemState.STOPPED

        self._is_started = False
        logger.info("All subsystems stopped.")
