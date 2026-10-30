"""
Autonomous Preference Learning and Prompt Adaptation Loop.
Feature 50: Captures developer code decisions (accept/reject/revise), generates local
DPO preference datasets, and dynamically adapts system prompts to developer coding style.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.learning.feedback_loop")


class DeveloperDecision(str, Enum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    MANUAL_REVISE = "MANUAL_REVISE"


@dataclass
class FeedbackEvent:
    event_id: str
    decision: DeveloperDecision
    prompt: str
    ai_suggestion: str
    developer_final_code: str
    file_type: str
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["decision"] = self.decision.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FeedbackEvent:
        data_copy = dict(data)
        data_copy["decision"] = DeveloperDecision(data_copy["decision"])
        return cls(**data_copy)


@dataclass
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    category: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LearnedStyleProfile:
    total_events: int
    accepted_count: int
    rejected_count: int
    revised_count: int
    acceptance_rate: float
    preferred_patterns: List[str] = field(default_factory=list)
    negative_rules: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_events": self.total_events,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "revised_count": self.revised_count,
            "acceptance_rate": round(self.acceptance_rate, 3),
            "preferred_patterns": self.preferred_patterns,
            "negative_rules": self.negative_rules,
        }


class PreferenceFeedbackLoop:
    """
    Online feedback loop that turns raw developer interactions into
    continuous alignment signals and dynamic prompt adaptations.
    """

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self.storage_dir = storage_dir or Path(".krone/learning")
        self._events: List[FeedbackEvent] = []
        self._dpo_pairs: List[PreferencePair] = []
        self._lock = asyncio.Lock()

    def _ensure_dir(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    async def record_decision(
        self,
        decision: DeveloperDecision,
        prompt: str,
        ai_suggestion: str,
        developer_final_code: str,
        file_type: str = "python",
        latency_ms: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> FeedbackEvent:
        """
        Records an acceptance, rejection, or revision event,
        automatically deriving DPO pairs for rejected/revised instances.
        """
        async with self._lock:
            event = FeedbackEvent(
                event_id=f"fb_{int(time.time())}_{uuid.uuid4().hex[:6]}",
                decision=decision,
                prompt=prompt,
                ai_suggestion=ai_suggestion,
                developer_final_code=developer_final_code,
                file_type=file_type,
                latency_ms=latency_ms,
                timestamp=time.time(),
                metadata=metadata or {},
            )
            self._events.append(event)

            # Synthesize DPO preference pairs
            if decision == DeveloperDecision.REJECT:
                # Developer rejected suggestion
                self._dpo_pairs.append(
                    PreferencePair(
                        prompt=prompt,
                        chosen=developer_final_code or "# Explicitly rejected by developer",
                        rejected=ai_suggestion,
                        category=f"{file_type}_rejection",
                    )
                )
            elif decision == DeveloperDecision.MANUAL_REVISE:
                # Developer modified suggestion: refined code is chosen, raw suggestion is rejected
                if developer_final_code.strip() != ai_suggestion.strip():
                    self._dpo_pairs.append(
                        PreferencePair(
                            prompt=prompt,
                            chosen=developer_final_code,
                            rejected=ai_suggestion,
                            category=f"{file_type}_manual_revision",
                        )
                    )

            # Persist incrementally in background
            await self._persist_event_async(event)
            return event

    async def _persist_event_async(self, event: FeedbackEvent) -> None:
        def _write() -> None:
            self._ensure_dir()
            ledger_file = self.storage_dir / "interaction_feedback.jsonl"
            with open(ledger_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event.to_dict()) + "\n")

        await asyncio.to_thread(_write)

    async def export_dpo_dataset(self, target_file: Optional[Path] = None) -> int:
        """Exports accumulated chosen/rejected pairs to a standard JSONL dataset."""
        out_file = target_file or (self.storage_dir / "dpo_preference_dataset.jsonl")

        async with self._lock:
            pairs_to_save = list(self._dpo_pairs)

        def _write() -> None:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "w", encoding="utf-8") as f:
                for p in pairs_to_save:
                    f.write(json.dumps(p.to_dict()) + "\n")

        await asyncio.to_thread(_write)
        logger.info("Exported %d DPO preference pairs to %s", len(pairs_to_save), out_file)
        return len(pairs_to_save)

    async def get_style_profile(self) -> LearnedStyleProfile:
        """Analyzes event history to construct developer style profile."""
        async with self._lock:
            total = len(self._events)
            if total == 0:
                return LearnedStyleProfile(
                    total_events=0,
                    accepted_count=0,
                    rejected_count=0,
                    revised_count=0,
                    acceptance_rate=1.0,
                    preferred_patterns=["Maintain typed annotations", "Adhere to PEP 8 / Rust standard idioms"],
                    negative_rules=[],
                )

            acc = sum(1 for e in self._events if e.decision == DeveloperDecision.ACCEPT)
            rej = sum(1 for e in self._events if e.decision == DeveloperDecision.REJECT)
            rev = sum(1 for e in self._events if e.decision == DeveloperDecision.MANUAL_REVISE)

            rate = acc / total

            # Analyze revision diffs for style heuristics
            preferred: List[str] = ["Enforce strict type annotations"]
            negative: List[str] = []

            # Check if developer frequently replaces verbose constructs
            for e in self._events:
                if e.decision == DeveloperDecision.MANUAL_REVISE:
                    if "async def" in e.developer_final_code and "async def" not in e.ai_suggestion:
                        if "Prefer async implementations" not in preferred:
                            preferred.append("Prefer async implementations")
                    if "raise " in e.developer_final_code and "pass" in e.ai_suggestion:
                        if "Do not stub exceptions with pass" not in negative:
                            negative.append("Do not stub exceptions with pass")

            return LearnedStyleProfile(
                total_events=total,
                accepted_count=acc,
                rejected_count=rej,
                revised_count=rev,
                acceptance_rate=rate,
                preferred_patterns=preferred,
                negative_rules=negative,
            )

    async def get_dynamic_prompt_additions(self) -> str:
        """Generates dynamic style directives for injection into system prompts."""
        profile = await self.get_style_profile()
        directives = ["DEVELOPER TAILORED STYLE DIRECTIVES:"]

        for pat in profile.preferred_patterns:
            directives.append(f"- DO: {pat}")
        for neg in profile.negative_rules:
            directives.append(f"- DO NOT: {neg}")

        directives.append(f"- Baseline Acceptance Rate: {profile.acceptance_rate * 100:.1f}%")
        return "\n".join(directives)
