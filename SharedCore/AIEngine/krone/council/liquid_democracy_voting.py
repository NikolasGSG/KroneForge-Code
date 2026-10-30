"""
Liquid Democracy Dynamic Vote Delegation & Proxy Arbiter.

Implements transitive proxy voting for multi-agent council consensus:
  1. Direct voting with explicit ballots
  2. Transitive proxy delegation (Agent A -> Agent B -> Agent C)
  3. Cycle detection and self-healing loop resolution
  4. Direct vote override (delegator reclaimed weight upon direct participation)
Produces complete delegation audit graphs and final weighted tallies.
"""

from __future__ import annotations

import collections
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.council.liquid_democracy_voting")


class VoteOption(str, Enum):
    """Standard ballot choices."""
    YES = "yes"
    NO = "no"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class DelegationLink:
    """Directed proxy delegation from one agent to another."""
    delegator_id: str
    proxy_id: str
    topic_tag: Optional[str] = None


@dataclass(frozen=True)
class LiquidVoteResult:
    """Outcome of liquid democracy motion vote."""
    motion_id: str
    passed: bool
    tallies: Dict[VoteOption, float]
    effective_voter_weights: Dict[str, float]
    direct_voters_count: int
    delegated_voters_count: int
    delegation_chains: Dict[str, List[str]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "motion_id": self.motion_id,
            "passed": self.passed,
            "tallies": {k.value: round(v, 2) for k, v in self.tallies.items()},
            "effective_weights": {k: round(v, 2) for k, v in self.effective_voter_weights.items()},
            "direct_voters_count": self.direct_voters_count,
            "delegated_voters_count": self.delegated_voters_count,
            "delegation_chains": self.delegation_chains,
        }


class LiquidDemocracyEngine:
    """
    Liquid democracy consensus orchestrator.
    
    Resolves multi-hop delegations, breaks cycles, and applies direct overrides.
    """

    def __init__(self, pass_threshold_ratio: float = 0.50) -> None:
        self.pass_threshold_ratio = max(0.50, min(0.99, float(pass_threshold_ratio)))

    def conduct_vote(
        self,
        motion_id: str,
        registered_agents: Dict[str, float],      # agent_id -> base_reputation_weight
        delegations: List[DelegationLink],
        direct_ballots: Dict[str, VoteOption],    # agent_id -> VoteOption
    ) -> LiquidVoteResult:
        """
        Executes liquid democracy vote aggregation.
        """
        if not registered_agents:
            raise ValueError("No agents registered in council.")

        # 1. Build delegation map: delegator -> proxy
        # Direct votes override delegations
        active_delegations: Dict[str, str] = {}
        for d in delegations:
            if d.delegator_id in registered_agents and d.proxy_id in registered_agents:
                # If delegator voted directly, direct vote overrides proxy
                if d.delegator_id not in direct_ballots:
                    active_delegations[d.delegator_id] = d.proxy_id

        # 2. Resolve transitive delegation chains and detect cycles
        effective_proxy: Dict[str, str] = {}
        delegation_chains: Dict[str, List[str]] = {}

        for agent in registered_agents:
            if agent in direct_ballots:
                effective_proxy[agent] = agent
                delegation_chains[agent] = [agent]
                continue

            visited: List[str] = [agent]
            curr = agent

            while curr in active_delegations:
                nxt = active_delegations[curr]
                if nxt in visited:
                    # Cycle detected: break loop and fallback to self
                    logger.warning(f"Delegation cycle detected: {' -> '.join(visited)} -> {nxt}. Breaking loop.")
                    nxt = agent
                    break
                visited.append(nxt)
                curr = nxt
                if curr in direct_ballots:
                    break

            effective_proxy[agent] = curr
            delegation_chains[agent] = visited

        # 3. Accumulate effective weights at the endpoints
        accumulated_weights: Dict[str, float] = collections.defaultdict(float)
        for agent, base_w in registered_agents.items():
            final_voter = effective_proxy.get(agent, agent)
            accumulated_weights[final_voter] += base_w

        # 4. Tally votes
        tallies: Dict[VoteOption, float] = {
            VoteOption.YES: 0.0,
            VoteOption.NO: 0.0,
            VoteOption.ABSTAIN: 0.0,
        }

        direct_voters = 0
        delegated_voters = 0

        for agent, weight in accumulated_weights.items():
            if agent in direct_ballots:
                choice = direct_ballots[agent]
                tallies[choice] += weight
                direct_voters += 1
            else:
                # Endpoint did not cast ballot: counts as abstain
                tallies[VoteOption.ABSTAIN] += weight

        delegated_voters = len(registered_agents) - len(direct_ballots)

        # 5. Determine outcome
        total_decisive = tallies[VoteOption.YES] + tallies[VoteOption.NO]
        passed = False
        if total_decisive > 0:
            passed = (tallies[VoteOption.YES] / total_decisive) > self.pass_threshold_ratio

        return LiquidVoteResult(
            motion_id=motion_id,
            passed=passed,
            tallies=tallies,
            effective_voter_weights=dict(accumulated_weights),
            direct_voters_count=direct_voters,
            delegated_voters_count=delegated_voters,
            delegation_chains=delegation_chains,
        )
