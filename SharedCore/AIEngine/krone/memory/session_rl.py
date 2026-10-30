"""
Utility 5: Session RL / Continuous Learning Loop.
Tracks developer acceptance telemetry (kept-rate, accepted hunks, manual reverts)
and dynamically adapts in-session reranking weights and inference temperature
without modifying base model weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.memory.session_rl")


class FeedbackEventType(str, Enum):
    SUGGESTION_ACCEPTED = "SUGGESTION_ACCEPTED"
    SUGGESTION_PARTIAL = "SUGGESTION_PARTIAL"
    SUGGESTION_REJECTED = "SUGGESTION_REJECTED"
    HUNK_ACCEPTED = "HUNK_ACCEPTED"
    HUNK_REJECTED = "HUNK_REJECTED"
    MANUAL_REVERT = "MANUAL_REVERT"


@dataclass
class FeedbackEvent:
    event_type: FeedbackEventType
    kept_rate: float
    file_path: str = ""
    model_used: str = ""
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "kept_rate": self.kept_rate,
            "file_path": self.file_path,
            "model_used": self.model_used,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
        }


@dataclass
class AdaptedSessionParameters:
    session_id: str
    dense_vector_weight: float = 0.50
    sparse_bm25_weight: float = 0.30
    lsp_graph_weight: float = 0.20
    suggested_temperature: float = 0.20
    overall_kept_rate: float = 1.0
    total_events: int = 0
    accepted_count: int = 0
    rejected_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SessionRLTracker:
    """
    Session-bounded continuous learning loop adjusting retrieval weights
    and decoding temperature from real-time developer feedback.
    """

    def __init__(self, session_id: Optional[str] = None) -> None:
        self.session_id = session_id or f"session_{int(time.time())}"
        self.events: List[FeedbackEvent] = []

    def record_feedback(
        self,
        event_type: FeedbackEventType,
        kept_rate: float,
        file_path: str = "",
        model_used: str = "",
        latency_ms: float = 0.0,
    ) -> AdaptedSessionParameters:
        """Records an interaction event and computes updated parameters."""
        clamped_kept = max(0.0, min(1.0, kept_rate))
        ev = FeedbackEvent(
            event_type=event_type,
            kept_rate=clamped_kept,
            file_path=file_path,
            model_used=model_used,
            latency_ms=latency_ms,
        )
        self.events.append(ev)
        return self.get_adapted_parameters()

    def get_adapted_parameters(self) -> AdaptedSessionParameters:
        """
        Dynamically computes adapted retrieval weights based on session history.
        """
        if not self.events:
            return AdaptedSessionParameters(session_id=self.session_id)

        total = len(self.events)
        total_kept = sum(e.kept_rate for e in self.events)
        avg_kept_rate = total_kept / total

        accepted_count = sum(
            1 for e in self.events
            if e.event_type in (FeedbackEventType.SUGGESTION_ACCEPTED, FeedbackEventType.HUNK_ACCEPTED)
        )
        rejected_count = sum(
            1 for e in self.events
            if e.event_type in (FeedbackEventType.SUGGESTION_REJECTED, FeedbackEventType.HUNK_REJECTED, FeedbackEventType.MANUAL_REVERT)
        )

        # Baseline weights
        dense_w = 0.50
        bm25_w = 0.30
        lsp_w = 0.20
        temp = 0.20

        # High acceptance trajectory: reinforce deterministic generation
        if avg_kept_rate >= 0.80:
            temp = max(0.05, temp - 0.05)
            dense_w = 0.55
            bm25_w = 0.25
            lsp_w = 0.20

        # Low acceptance or frequent reverts: bias toward grounded LSP call-graph and exact BM25 symbols
        elif avg_kept_rate <= 0.40:
            temp = min(0.40, temp + 0.10)
            dense_w = 0.30
            bm25_w = 0.40
            lsp_w = 0.30

        # Reverts specifically bias heavily toward LSP type signatures
        revert_count = sum(1 for e in self.events if e.event_type == FeedbackEventType.MANUAL_REVERT)
        if revert_count > 0:
            lsp_w = min(0.45, lsp_w + (revert_count * 0.05))
            dense_w = max(0.20, 1.0 - (bm25_w + lsp_w))

        # Normalize weights to sum to 1.0
        s = dense_w + bm25_w + lsp_w
        dense_w = round(dense_w / s, 3)
        bm25_w = round(bm25_w / s, 3)
        lsp_w = round(1.0 - (dense_w + bm25_w), 3)

        return AdaptedSessionParameters(
            session_id=self.session_id,
            dense_vector_weight=dense_w,
            sparse_bm25_weight=bm25_w,
            lsp_graph_weight=lsp_w,
            suggested_temperature=round(temp, 2),
            overall_kept_rate=round(avg_kept_rate, 3),
            total_events=total,
            accepted_count=accepted_count,
            rejected_count=rejected_count,
        )

    def persist_session_metrics(self, output_dir: str) -> str:
        """Persists current session metrics to disk."""
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"session_rl_{self.session_id}.json")
        data = {
            "parameters": self.get_adapted_parameters().to_dict(),
            "events": [e.to_dict() for e in self.events],
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Persisted session RL metrics to: {out_path}")
        return out_path
