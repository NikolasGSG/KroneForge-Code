"""
KroneForge v2.0 - Multi-Agent Council Voting & Consensus Protocol
Feature Reference: Feature 86 (Multi-Agent Council Voting & Consensus Protocol)

Coordinates structured multi-round deliberation between specialized agent personas
(Architect, Security, Performance, QA) with critique generation, weighted voting,
and consensus resolution.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("krone.council.deliberation_engine")


class CouncilRole(str, Enum):
    ARCHITECT = "architect"
    SECURITY_OFFICER = "security_officer"
    PERFORMANCE_ENGINEER = "performance_engineer"
    QA_VERIFIER = "qa_verifier"
    DOMAIN_EXPERT = "domain_expert"


class VoteDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    ABSTAIN = "abstain"


class DeliberationStatus(str, Enum):
    RATIFIED = "ratified"
    REJECTED = "rejected"
    AMENDMENT_REQUIRED = "amendment_required"


@dataclass
class CouncilMember:
    agent_id: str
    role: CouncilRole
    invoker: Callable[[str], Any]
    vote_weight: float = 1.0


@dataclass
class CouncilVote:
    agent_id: str
    role: CouncilRole
    decision: VoteDecision
    confidence: float
    justification: str
    suggested_amendments: List[str] = field(default_factory=list)


@dataclass
class DeliberationResult:
    deliberation_id: str
    proposal_title: str
    status: DeliberationStatus
    approval_score: float
    votes: List[CouncilVote]
    ratified_text: str
    transcript: List[Dict[str, str]]
    duration_sec: float


class CouncilDeliberationEngine:
    """
    Coordinates multi-agent dialectical deliberation rounds and weighted voting
    to ratify high-stakes architectural and code modifications.
    """

    def __init__(
        self,
        members: Optional[List[CouncilMember]] = None,
        approval_threshold: float = 0.65,
        max_amendment_rounds: int = 2,
    ) -> None:
        self.members: List[CouncilMember] = members or []
        self.approval_threshold = approval_threshold
        self.max_amendment_rounds = max_amendment_rounds
        self._lock = asyncio.Lock()

    def register_member(self, member: CouncilMember) -> None:
        self.members.append(member)

    async def _invoke_agent(self, member: CouncilMember, prompt: str) -> str:
        """Invokes a council member synchronously or asynchronously."""
        try:
            if asyncio.iscoroutinefunction(member.invoker):
                res = await member.invoker(prompt)
            else:
                res = await asyncio.to_thread(member.invoker, prompt)
            return str(res)
        except Exception as e:
            logger.error("Council member %s (%s) invocation error: %s", member.agent_id, member.role.value, e)
            return ""

    async def deliberate_and_vote(
        self,
        proposal_title: str,
        proposal_content: str,
    ) -> DeliberationResult:
        """Runs multi-round council deliberation, amendment review, and final ballot."""
        deliberation_id = f"delib_{uuid.uuid4().hex[:8]}"
        start_time = time.time()
        transcript: List[Dict[str, str]] = []
        current_proposal = proposal_content

        for round_idx in range(1, self.max_amendment_rounds + 1):
            logger.info("Starting Deliberation Round %d for '%s'", round_idx, proposal_title)

            # Round 1: Gather critiques and proposed amendments in parallel
            critique_tasks = [
                self._collect_critique(member, proposal_title, current_proposal)
                for member in self.members
            ]
            critiques = await asyncio.gather(*critique_tasks)

            for member, crit in zip(self.members, critiques):
                transcript.append({
                    "round": str(round_idx),
                    "speaker": f"{member.agent_id} ({member.role.value})",
                    "text": crit,
                })

            # Check if any member requested mandatory amendments
            all_amendments: List[str] = []
            for c in critiques:
                found = re.findall(r"AMENDMENT:\s*(.+)", c, re.IGNORECASE)
                all_amendments.extend(found)

            if not all_amendments or round_idx == self.max_amendment_rounds:
                # Proceed to voting ballot
                break

            # Synthesize amendments into revised proposal
            current_proposal += "\n\n### Deliberation Amendments Adopted:\n" + "\n".join(f"- {a}" for a in all_amendments)

        # Final Voting Ballot
        vote_tasks = [
            self._collect_vote(member, proposal_title, current_proposal)
            for member in self.members
        ]
        votes: List[CouncilVote] = await asyncio.gather(*vote_tasks)

        # Calculate weighted consensus score
        total_weight = sum(m.vote_weight for m in self.members)
        if total_weight <= 0.0:
            total_weight = 1.0

        approve_weight = sum(
            m.vote_weight for m, v in zip(self.members, votes) if v.decision == VoteDecision.APPROVE
        )
        approval_score = approve_weight / total_weight

        status = DeliberationStatus.RATIFIED if approval_score >= self.approval_threshold else DeliberationStatus.REJECTED

        duration = time.time() - start_time
        logger.info(
            "Deliberation %s complete: %s (score: %.2f / threshold: %.2f)",
            deliberation_id,
            status.value,
            approval_score,
            self.approval_threshold,
        )

        return DeliberationResult(
            deliberation_id=deliberation_id,
            proposal_title=proposal_title,
            status=status,
            approval_score=approval_score,
            votes=votes,
            ratified_text=current_proposal if status == DeliberationStatus.RATIFIED else "",
            transcript=transcript,
            duration_sec=duration,
        )

    async def _collect_critique(self, member: CouncilMember, title: str, proposal: str) -> str:
        prompt = (
            f"You are the {member.role.value.upper()} on the KroneForge Architecture Council.\n"
            f"Review the proposal: '{title}'\n\n{proposal[:2500]}\n\n"
            f"From your perspective as {member.role.value}, state your analysis and any critical requirements. "
            "If changes are mandatory, prefix them with 'AMENDMENT: <requirement>'."
        )
        res = await self._invoke_agent(member, prompt)
        return res or "No critique submitted."

    async def _collect_vote(self, member: CouncilMember, title: str, proposal: str) -> CouncilVote:
        prompt = (
            f"You are casting your official council ballot as {member.role.value.upper()}.\n"
            f"Proposal: '{title}'\n\n{proposal[:2500]}\n\n"
            "Respond strictly in JSON format with this schema:\n"
            '{"decision": "approve"|"reject"|"abstain", "confidence": <float 0.0-1.0>, "justification": "<string>"}'
        )
        resp = await self._invoke_agent(member, prompt)

        # Parse JSON
        decision = VoteDecision.APPROVE
        confidence = 0.7
        justification = "Vote cast automatically."

        try:
            data = json.loads(resp)
            dec_str = data.get("decision", "approve").lower()
            if dec_str in ("approve", "reject", "abstain"):
                decision = VoteDecision(dec_str)
            confidence = float(data.get("confidence", 0.7))
            justification = str(data.get("justification", justification))
        except Exception:
            if "reject" in resp.lower():
                decision = VoteDecision.REJECT
            justification = resp[:200]

        return CouncilVote(
            agent_id=member.agent_id,
            role=member.role,
            decision=decision,
            confidence=confidence,
            justification=justification,
        )
