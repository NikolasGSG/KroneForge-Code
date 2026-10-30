"""Proactive Workflow Observer & One-Click Predictive Automation Specialist.

Analyzes non-intrusive perceptual screen delta sequences and repetitive user interactions
to synthesize one-click deterministic automation proposals that save developer time.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import time
from typing import Any, Final, Sequence

from krone.vision.screen_delta_tracker import FrameDeltaRecord


class AutomationKind(str, Enum):
    """Classification of synthesized predictive workflow automations."""

    REPETITIVE_PASTE = "repetitive_paste"
    EXCEL_FORMULA_PROPAGATION = "excel_formula_propagation"
    TEST_ON_SAVE = "test_on_save"
    LINT_BATCH_REPAIR = "lint_batch_repair"
    CROSS_SUITE_SYNC = "cross_suite_sync"


@dataclass(frozen=True)
class ObservedAction:
    """Captured action correlated with a perceptual screen delta."""

    timestamp_ms: int
    app_context: str  # "sheets", "docs", "slides", "studio"
    action_type: str  # "copy", "paste", "save", "edit", "run"
    delta_ratio: float
    dirty_rect: tuple[float, float, float, float]


@dataclass(frozen=True)
class ProactiveAutomationProposal:
    """Synthesized one-click automation suggestion presented to the user."""

    proposal_id: str
    title: str
    description: str
    automation_kind: AutomationKind
    confidence: float
    estimated_seconds_saved: float
    executable_script: str
    detected_repetitions: int


class ProactiveWorkflowObserver:
    """Non-intrusive specialist discovering macro patterns from screen deltas."""

    def __init__(
        self,
        min_repetitions_to_trigger: int = 3,
        min_confidence: float = 0.75,
    ) -> None:
        self.min_repetitions = min_repetitions_to_trigger
        self.min_confidence = min_confidence
        self._action_buffer: list[ObservedAction] = []
        self._generated_proposals: dict[str, ProactiveAutomationProposal] = {}

    async def observe_frame_delta(
        self,
        delta: FrameDeltaRecord,
        app_context: str,
        action_type: str,
    ) -> ProactiveAutomationProposal | None:
        """Asynchronously ingests a screen delta event and evaluates pattern emergence."""
        return await asyncio.to_thread(
            self._observe_sync,
            delta,
            app_context,
            action_type,
        )

    def _observe_sync(
        self,
        delta: FrameDeltaRecord,
        app_context: str,
        action_type: str,
    ) -> ProactiveAutomationProposal | None:
        if not delta.has_changed:
            return None

        primary_rect = delta.dirty_rects[0] if delta.dirty_rects else (0.0, 0.0, 0.0, 0.0)

        action = ObservedAction(
            timestamp_ms=int(time.time() * 1000),
            app_context=app_context.lower(),
            action_type=action_type.lower(),
            delta_ratio=delta.changed_ratio,
            dirty_rect=primary_rect,
        )

        self._action_buffer.append(action)
        if len(self._action_buffer) > 100:
            self._action_buffer.pop(0)

        return self._detect_patterns()

    def _detect_patterns(self) -> ProactiveAutomationProposal | None:
        # Pattern 1: Repetitive copy-paste between sheets and docs
        paste_count = sum(1 for a in self._action_buffer[-8:] if a.action_type == "paste")
        apps_used = {a.app_context for a in self._action_buffer[-8:]}

        if paste_count >= self.min_repetitions and "sheets" in apps_used and "docs" in apps_used:
            prop_id = "prop_cross_suite_sync_sheets_docs"
            if prop_id not in self._generated_proposals:
                proposal = ProactiveAutomationProposal(
                    proposal_id=prop_id,
                    title="Automate Sheets-to-Docs Table Transclusion",
                    description=f"Detected {paste_count} manual copy-paste cycles between Sheets and Docs. One-click transclusion can keep this table continuously synced.",
                    automation_kind=AutomationKind.CROSS_SUITE_SYNC,
                    confidence=0.88,
                    estimated_seconds_saved=45.0,
                    executable_script='await macro_recorder.compile_to_mcp_tool("sync_sheets_table", ...)',
                    detected_repetitions=paste_count,
                )
                self._generated_proposals[prop_id] = proposal
                return proposal

        # Pattern 2: Save-then-test loop in KroneStudio
        recent = self._action_buffer[-6:]
        save_test_pairs = 0
        for i in range(len(recent) - 1):
            if recent[i].action_type == "save" and recent[i + 1].action_type in ("test", "run"):
                save_test_pairs += 1

        if save_test_pairs >= 2:
            prop_id = "prop_auto_test_on_save"
            if prop_id not in self._generated_proposals:
                proposal = ProactiveAutomationProposal(
                    proposal_id=prop_id,
                    title="Enable Continuous Background Test-on-Save",
                    description="Detected repeated manual test runs after saving. Enable incremental eCPG shadow testing on save to save 20s per edit cycle.",
                    automation_kind=AutomationKind.TEST_ON_SAVE,
                    confidence=0.92,
                    estimated_seconds_saved=120.0,
                    executable_script="workspace.enable_shadow_test_on_save()",
                    detected_repetitions=save_test_pairs,
                )
                self._generated_proposals[prop_id] = proposal
                return proposal

        return None

    def reset(self) -> None:
        """Clears action history and proposals."""
        self._action_buffer.clear()
        self._generated_proposals.clear()
