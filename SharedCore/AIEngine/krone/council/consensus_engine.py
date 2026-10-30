import asyncio
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Callable

logger = logging.getLogger("ConsensusEngine")

class SpecialistRole(str, Enum):
    SECURITY = "security"
    ARCHITECTURE = "architecture"
    PERFORMANCE = "performance"
    DOMAIN_EXPERT = "domain_expert"
    VERIFIER = "verifier"

@dataclass
class SpecialistVote:
    agent_id: str
    role: SpecialistRole
    decision: str  # "APPROVE", "REJECT", "AMEND"
    confidence: float
    rationale: str
    dissenting_risks: List[str] = field(default_factory=list)
    suggested_amendments: List[str] = field(default_factory=list)

@dataclass
class ConsensusVerdict:
    approved: bool
    decision: str
    weighted_score: float
    is_unanimous: bool
    votes: List[SpecialistVote]
    critical_blockers: List[str]
    reconciliation_summary: str

class ByzantineConsensusEngine:
    """
    KroneForge v2.0 Byzantine Fault-Tolerant Multi-Agent Consensus Engine (Feature 32).
    Coordinates deliberative voting across specialized AI agents, applying role-weighted
    thresholds and security veto powers to eliminate hallucinations and defects.
    """

    ROLE_WEIGHTS: Dict[SpecialistRole, float] = {
        SpecialistRole.SECURITY: 1.5,       # Security possesses veto power
        SpecialistRole.ARCHITECTURE: 1.25,
        SpecialistRole.PERFORMANCE: 1.0,
        SpecialistRole.DOMAIN_EXPERT: 1.0,
        SpecialistRole.VERIFIER: 1.1
    }

    def __init__(self, approval_threshold: float = 0.65):
        self.approval_threshold = approval_threshold

    async def deliberate_proposal(
        self,
        proposal_description: str,
        proposal_code: str,
        voters: List[Tuple[SpecialistRole, Callable[[str, str], SpecialistVote]]]
    ) -> ConsensusVerdict:
        """
        Gathers votes from all registered specialist agents concurrently and evaluates consensus.
        """
        loop = asyncio.get_running_loop()
        vote_tasks = []

        for role, vote_fn in voters:
            vote_tasks.append(
                loop.run_in_executor(None, vote_fn, proposal_description, proposal_code)
            )

        raw_votes: List[SpecialistVote] = await asyncio.gather(*vote_tasks)
        return self.evaluate_votes(raw_votes)

    def evaluate_votes(self, votes: List[SpecialistVote]) -> ConsensusVerdict:
        """Calculates role-weighted consensus score and checks for veto triggers."""
        if not votes:
            return ConsensusVerdict(
                approved=False,
                decision="REJECT",
                weighted_score=0.0,
                is_unanimous=False,
                votes=[],
                critical_blockers=["No specialist votes recorded."],
                reconciliation_summary="Consensus failed due to empty voter registry."
            )

        total_weight = 0.0
        weighted_positive_score = 0.0
        critical_blockers: List[str] = []
        security_veto = False

        for v in votes:
            weight = self.ROLE_WEIGHTS.get(v.role, 1.0)
            confidence = max(0.1, min(1.0, v.confidence))
            effective_weight = weight * confidence
            total_weight += effective_weight

            if v.decision == "APPROVE":
                weighted_positive_score += effective_weight
            elif v.decision == "AMEND":
                weighted_positive_score += effective_weight * 0.5
                critical_blockers.extend(v.dissenting_risks)
            elif v.decision == "REJECT":
                critical_blockers.extend(v.dissenting_risks)
                if v.role == SpecialistRole.SECURITY and confidence >= 0.8:
                    security_veto = True
                    critical_blockers.insert(0, f"SECURITY VETO: {v.rationale}")

        final_score = weighted_positive_score / max(1e-5, total_weight)
        is_unanimous = all(v.decision == "APPROVE" for v in votes)

        if security_veto:
            approved = False
            decision = "REJECT_SECURITY_VETO"
            reconciliation = "Rejected due to high-confidence Security Specialist veto."
        elif final_score >= self.approval_threshold:
            approved = True
            decision = "APPROVE"
            reconciliation = f"Approved with {final_score * 100:.1f}% weighted consensus."
        else:
            approved = False
            decision = "AMEND" if any(v.decision == "AMEND" for v in votes) else "REJECT"
            reconciliation = f"Consensus threshold not met ({final_score * 100:.1f}% < {self.approval_threshold * 100:.1f}%)."

        return ConsensusVerdict(
            approved=approved,
            decision=decision,
            weighted_score=round(final_score, 4),
            is_unanimous=is_unanimous,
            votes=votes,
            critical_blockers=list(dict.fromkeys(critical_blockers)), # deduplicate
            reconciliation_summary=reconciliation
        )
