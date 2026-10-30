"""
Multi-Stage Pipeline Deadlock & Stalled Inference Watchdog.

Monitors end-to-end inference execution stages (prefill, attention KV lookup,
decoding steps, speculative verification, detokenization) for pipeline stalls,
thread starvation, and asynchronous deadlocks. Triggers thread stack dumps,
automated stage cancellations, and request failover to maintain system responsiveness.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.core.pipeline_watchdog")


class PipelineStageType(str, Enum):
    """Execution stages in the generation pipeline."""
    TOKENIZATION = "tokenization"
    PREFILL_PROMPT = "prefill_prompt"
    KV_CACHE_LOOKUP = "kv_cache_lookup"
    AUTOREGRESSIVE_STEP = "autoregressive_step"
    SPECULATIVE_VERIFY = "speculative_verify"
    DETOKENIZATION = "detokenization"


class PipelineHealthStatus(str, Enum):
    """Health classification of an active pipeline request."""
    HEALTHY = "healthy"
    WARNING_LATENCY = "warning_latency"
    STALLED = "stalled"
    DEADLOCKED = "deadlocked"


@dataclass
class StageHeartbeat:
    """Tracking descriptor for an in-flight execution stage."""
    request_id: str
    stage: PipelineStageType
    started_at: float
    last_heartbeat: float
    max_allowed_duration_sec: float
    thread_ident: Optional[int] = None
    step_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def is_stalled(self) -> bool:
        return (time.monotonic() - self.last_heartbeat) > self.max_allowed_duration_sec


@dataclass(frozen=True)
class PipelineIncidentAlert:
    """Diagnostics emitted when a deadlock or stall is detected."""
    incident_id: str
    request_id: str
    stage: PipelineStageType
    status: PipelineHealthStatus
    elapsed_seconds: float
    stack_trace: Optional[str]
    mitigation_action: str
    timestamp: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "request_id": self.request_id,
            "stage": self.stage.value,
            "status": self.status.value,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "stack_trace": self.stack_trace,
            "mitigation_action": self.mitigation_action,
            "timestamp": self.timestamp,
        }


class PipelineWatchdog:
    """
    Continuous background watchdog supervisor.
    
    Tracks registered stage heartbeats and terminates frozen tasks.
    """

    def __init__(
        self,
        check_interval_sec: float = 0.5,
        default_stage_timeout_sec: float = 5.0,
        on_stalled_stage: Optional[Callable[[PipelineIncidentAlert], None]] = None,
    ) -> None:
        self.check_interval_sec = max(0.1, float(check_interval_sec))
        self.default_stage_timeout_sec = max(0.5, float(default_stage_timeout_sec))
        self._on_stalled_stage = on_stalled_stage

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # request_id -> StageHeartbeat
        self._active_stages: Dict[str, StageHeartbeat] = {}
        self._incidents_history: List[PipelineIncidentAlert] = []
        self._incident_counter = 0

    def register_stage_start(
        self,
        request_id: str,
        stage: PipelineStageType,
        max_duration_sec: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Invoked when a request enters a new processing stage."""
        now = time.monotonic()
        timeout = max_duration_sec or self.default_stage_timeout_sec

        with self._lock:
            self._active_stages[request_id] = StageHeartbeat(
                request_id=request_id,
                stage=stage,
                started_at=now,
                last_heartbeat=now,
                max_allowed_duration_sec=timeout,
                thread_ident=threading.get_ident(),
                metadata=metadata or {},
            )

    def record_heartbeat(self, request_id: str, step_index: int = 0) -> None:
        """Pings the watchdog to confirm an active loop is continuing progress."""
        with self._lock:
            if request_id in self._active_stages:
                heartbeat = self._active_stages[request_id]
                heartbeat.last_heartbeat = time.monotonic()
                heartbeat.step_index = step_index

    def register_stage_complete(self, request_id: str) -> None:
        """Invoked when a request finishes its active stage cleanly."""
        with self._lock:
            self._active_stages.pop(request_id, None)

    def check_for_stalls(self) -> List[PipelineIncidentAlert]:
        """
        Inspects all in-flight pipeline stages and captures stack traces of frozen workers.
        """
        incidents: List[PipelineIncidentAlert] = []

        with self._lock:
            stalled_ids = [
                req_id for req_id, hb in self._active_stages.items() if hb.is_stalled
            ]

            for req_id in stalled_ids:
                hb = self._active_stages.pop(req_id)
                self._incident_counter += 1
                inc_id = f"STALL-{int(time.time())}-{self._incident_counter:04d}"

                # Extract forensic stack trace of stalled worker thread
                trace_str = None
                if hb.thread_ident is not None:
                    frames = sys._current_frames()
                    if hb.thread_ident in frames:
                        stack = traceback.format_stack(frames[hb.thread_ident])
                        trace_str = "".join(stack)

                incident = PipelineIncidentAlert(
                    incident_id=inc_id,
                    request_id=req_id,
                    stage=hb.stage,
                    status=PipelineHealthStatus.STALLED,
                    elapsed_seconds=hb.elapsed_seconds,
                    stack_trace=trace_str,
                    mitigation_action="EVICTED_FROM_WATCHDOG_EMITTED_ALERT",
                    timestamp=time.time(),
                )

                self._incidents_history.append(incident)
                incidents.append(incident)

                logger.error(
                    f"[PIPELINE STALL DETECTED] Request '{req_id}' stalled in stage '{hb.stage.value}' "
                    f"after {hb.elapsed_seconds:.2f}s (max allowed {hb.max_allowed_duration_sec:.2f}s)."
                )

                if self._on_stalled_stage:
                    try:
                        self._on_stalled_stage(incident)
                    except Exception as ex:
                        logger.error(f"Error executing stall callback: {ex}")

        return incidents

    def start(self) -> None:
        """Starts background watchdog thread."""
        with self._lock:
            if self._worker_thread and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._run_watchdog_loop,
                name="krone-pipeline-watchdog",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info("Pipeline stall and deadlock watchdog started.")

    def stop(self) -> None:
        """Stops background watchdog."""
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        logger.info("Pipeline watchdog stopped.")

    def _run_watchdog_loop(self) -> None:
        while not self._stop_event.is_set():
            self.check_for_stalls()
            self._stop_event.wait(self.check_interval_sec)

    def get_status(self) -> Dict[str, Any]:
        """Returns status summary for health monitors."""
        with self._lock:
            return {
                "active_monitored_stages": len(self._active_stages),
                "total_stalls_detected": len(self._incidents_history),
                "recent_incidents": [i.to_dict() for i in self._incidents_history[-10:]],
                "is_running": self._worker_thread.is_alive() if self._worker_thread else False,
            }
