"""
KroneForge v2.0 - Multi-Agent Reputation & Historical Accuracy Scoring Engine
Feature Reference: Feature 108 (Multi-Agent Reputation & Historical Accuracy Scoring Engine)

Maintains Elo/Bayesian historical accuracy scores, compiler success rates,
and dynamic voting weight allocations for multi-agent council deliberations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.council.reputation")


@dataclass
class AgentReputationRecord:
    agent_id: str
    reputation_score: float = 1000.0  # Base Elo
    proposals_submitted: int = 0
    proposals_accepted: int = 0
    compilation_successes: int = 0
    compilation_failures: int = 0
    tests_passed: int = 0
    tests_failed: int = 0
    security_penalties: int = 0
    last_updated: float = field(default_factory=time.time)

    @property
    def dynamic_voting_weight(self) -> float:
        """Computes normalized voting weight relative to baseline 1000."""
        # Scale between 0.1x (severely penalized) and 3.0x (highly verified)
        weight = self.reputation_score / 1000.0
        return max(0.1, min(3.0, weight))


class AgentReputationEngine:
    """
    Tracks and persists agent performance metrics, allocating higher council
    deliberation weight to historically accurate and robust agents.
    """

    def __init__(self, storage_path: Optional[str | Path] = None) -> None:
        self._storage_path = Path(
            storage_path or Path.home() / ".kroneforge" / "council" / "reputation.json"
        ).resolve()
        self._records: Dict[str, AgentReputationRecord] = {}
        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """Loads reputation records from disk."""
        async with self._lock:
            if self._initialized:
                return

            await asyncio.to_thread(self._storage_path.parent.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread(self._load_from_disk_sync)
            self._initialized = True
            logger.info("Agent reputation engine initialized with %d records.", len(self._records))

    def _load_from_disk_sync(self) -> None:
        if not self._storage_path.exists():
            return

        try:
            with open(self._storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("agents", []):
                rec = AgentReputationRecord(**item)
                self._records[rec.agent_id] = rec
        except Exception as e:
            logger.error("Failed to load agent reputation file: %s", e)

    async def _persist_to_disk(self) -> None:
        payload = {
            "updated_at": time.time(),
            "agents": [asdict(r) for r in self._records.values()],
        }

        def _write() -> None:
            tmp = self._storage_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            tmp.replace(self._storage_path)

        await asyncio.to_thread(_write)

    async def get_or_create_record(self, agent_id: str) -> AgentReputationRecord:
        await self.initialize()
        async with self._lock:
            if agent_id not in self._records:
                self._records[agent_id] = AgentReputationRecord(agent_id=agent_id)
            return self._records[agent_id]

    async def record_compilation_outcome(self, agent_id: str, success: bool) -> float:
        """Updates reputation based on code compilation outcome."""
        rec = await self.get_or_create_record(agent_id)
        async with self._lock:
            if success:
                rec.compilation_successes += 1
                rec.reputation_score += 15.0
            else:
                rec.compilation_failures += 1
                rec.reputation_score = max(100.0, rec.reputation_score - 25.0)

            rec.last_updated = time.time()
            await self._persist_to_disk()
            logger.info("Agent %s compilation outcome: %s (Score: %.1f)", agent_id, success, rec.reputation_score)
            return rec.reputation_score

    async def record_test_outcome(self, agent_id: str, passed: bool) -> float:
        """Updates reputation based on unit/integration test outcome."""
        rec = await self.get_or_create_record(agent_id)
        async with self._lock:
            if passed:
                rec.tests_passed += 1
                rec.reputation_score += 20.0
            else:
                rec.tests_failed += 1
                rec.reputation_score = max(100.0, rec.reputation_score - 30.0)

            rec.last_updated = time.time()
            await self._persist_to_disk()
            return rec.reputation_score

    async def record_security_penalty(self, agent_id: str, reason: str = "") -> float:
        """Imposes severe penalty for security, taint, or prompt injection flaws."""
        rec = await self.get_or_create_record(agent_id)
        async with self._lock:
            rec.security_penalties += 1
            rec.reputation_score = max(50.0, rec.reputation_score - 100.0)
            rec.last_updated = time.time()
            await self._persist_to_disk()
            logger.warning("Agent %s penalized for security flaw: %s (Score: %.1f)", agent_id, reason, rec.reputation_score)
            return rec.reputation_score

    async def get_voting_weight(self, agent_id: str) -> float:
        """Returns normalized deliberation voting weight."""
        rec = await self.get_or_create_record(agent_id)
        return rec.dynamic_voting_weight
