"""
Instant-Runoff Ranked Choice Council Voting Engine.

Implements preferential voting for multi-agent council consensus, including:
  1. Instant-Runoff Voting (IRV / Alternative Vote) with fractional reputation weights
  2. Condorcet pairwise head-to-head matrix analysis
  3. Borda Count auxiliary scoring and deterministic tie-breaking
Produces complete round-by-round audit trails and vote transfer trees.
"""

from __future__ import annotations

import collections
import hashlib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("krone.council.ranked_choice_voting")


class VotingMethod(str, Enum):
    """Voting aggregation algorithms supported by the council engine."""
    INSTANT_RUNOFF = "instant_runoff"
    BORDA_COUNT = "borda_count"
    CONDORCET_METHOD = "condorcet_method"


@dataclass(frozen=True)
class Ballot:
    """A single agent's ranked preference ballot."""
    voter_id: str
    rankings: Tuple[str, ...]  # Ordered from 1st choice to last choice
    weight: float = 1.0        # Multiplier derived from reputation/stake

    def get_current_preference(self, eliminated: Set[str]) -> Optional[str]:
        """Returns the highest-ranked candidate not currently eliminated."""
        for candidate in self.rankings:
            if candidate not in eliminated:
                return candidate
        return None  # Ballot is exhausted


@dataclass(frozen=True)
class RoundTally:
    """Snapshot of tallies for an individual round of instant-runoff elimination."""
    round_number: int
    candidate_votes: Dict[str, float]
    total_active_weight: float
    majority_threshold: float
    eliminated_candidate: Optional[str]
    transfers: Dict[str, float] = field(default_factory=dict)
    is_decisive: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_number": self.round_number,
            "candidate_votes": {c: round(v, 4) for c, v in self.candidate_votes.items()},
            "total_active_weight": round(self.total_active_weight, 4),
            "majority_threshold": round(self.majority_threshold, 4),
            "eliminated_candidate": self.eliminated_candidate,
            "transfers": {k: round(v, 4) for k, v in self.transfers.items()},
            "is_decisive": self.is_decisive,
        }


@dataclass(frozen=True)
class IRVElectionResult:
    """Comprehensive final output of a ranked-choice voting election."""
    winner: Optional[str]
    is_consensus_reached: bool
    total_rounds: int
    all_candidates: List[str]
    rounds: List[RoundTally]
    condorcet_winner: Optional[str] = None
    borda_scores: Dict[str, float] = field(default_factory=dict)
    exhausted_ballot_count: int = 0
    audit_hash: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "winner": self.winner,
            "is_consensus_reached": self.is_consensus_reached,
            "total_rounds": self.total_rounds,
            "all_candidates": self.all_candidates,
            "rounds": [r.to_dict() for r in self.rounds],
            "condorcet_winner": self.condorcet_winner,
            "borda_scores": {c: round(s, 2) for c, s in self.borda_scores.items()},
            "exhausted_ballot_count": self.exhausted_ballot_count,
            "audit_hash": self.audit_hash,
        }


class RankedChoiceVotingEngine:
    """
    Council preferential voting orchestrator.
    
    Accepts weighted preference ballots, computes instant-runoff rounds,
    determines Condorcet winners, and calculates Borda counts.
    """

    def __init__(self, majority_ratio: float = 0.5) -> None:
        self.majority_ratio = max(0.50, min(0.99, float(majority_ratio)))

    def conduct_election(
        self,
        ballots: Sequence[Ballot],
        candidates: Optional[Sequence[str]] = None,
    ) -> IRVElectionResult:
        """
        Executes a complete Instant-Runoff Voting election.
        
        If candidates is None, derives candidates from all ranked options across ballots.
        Iteratively eliminates candidate with lowest weighted tally until one achieves
        > majority_ratio of remaining active ballots.
        """
        if not ballots:
            raise ValueError("Cannot run election with zero ballots.")

        # Determine complete candidate pool
        if candidates is not None:
            all_candidates_set = set(candidates)
        else:
            all_candidates_set = set()
            for b in ballots:
                all_candidates_set.update(b.rankings)

        all_candidates = sorted(all_candidates_set)
        if not all_candidates:
            raise ValueError("No candidates found in election ballots.")

        # Compute auxiliary Borda count & Condorcet analysis
        borda_scores = self._compute_borda_scores(ballots, all_candidates)
        condorcet_winner = self._find_condorcet_winner(ballots, all_candidates)

        eliminated: Set[str] = set()
        rounds_history: List[RoundTally] = []
        winner: Optional[str] = None
        current_round = 1

        while len(eliminated) < len(all_candidates):
            remaining_candidates = [c for c in all_candidates if c not in eliminated]
            
            # Single candidate remaining
            if len(remaining_candidates) == 1:
                winner = remaining_candidates[0]
                last_tally: Dict[str, float] = {winner: sum(b.weight for b in ballots if b.get_current_preference(eliminated) == winner)}
                active_weight = sum(last_tally.values())
                rounds_history.append(
                    RoundTally(
                        round_number=current_round,
                        candidate_votes=last_tally,
                        total_active_weight=active_weight,
                        majority_threshold=active_weight * self.majority_ratio,
                        eliminated_candidate=None,
                        is_decisive=True,
                    )
                )
                break

            # Tally active preferences
            tallies: Dict[str, float] = {c: 0.0 for c in remaining_candidates}
            active_weight = 0.0

            for b in ballots:
                pref = b.get_current_preference(eliminated)
                if pref is not None and pref in tallies:
                    tallies[pref] += b.weight
                    active_weight += b.weight

            threshold = active_weight * self.majority_ratio

            # Check if any candidate surpasses majority threshold
            for cand, vote_count in tallies.items():
                if vote_count > threshold:
                    winner = cand
                    rounds_history.append(
                        RoundTally(
                            round_number=current_round,
                            candidate_votes=tallies,
                            total_active_weight=active_weight,
                            majority_threshold=threshold,
                            eliminated_candidate=None,
                            is_decisive=True,
                        )
                    )
                    break

            if winner is not None:
                break

            # Find candidate to eliminate (lowest votes)
            min_vote = min(tallies.values())
            tied_lowest = [c for c, v in tallies.items() if abs(v - min_vote) < 1e-9]

            # Deterministic tie-breaker for elimination:
            # 1. Lowest Borda score
            # 2. Lexicographical / hash ordering
            if len(tied_lowest) > 1:
                tied_lowest.sort(key=lambda c: (borda_scores.get(c, 0.0), c))
                candidate_to_eliminate = tied_lowest[0]
            else:
                candidate_to_eliminate = tied_lowest[0]

            # Calculate vote transfers before elimination
            transfers: Dict[str, float] = collections.defaultdict(float)
            for b in ballots:
                if b.get_current_preference(eliminated) == candidate_to_eliminate:
                    # Look for next preference after eliminating this candidate
                    hypothetical_eliminated = eliminated | {candidate_to_eliminate}
                    next_pref = b.get_current_preference(hypothetical_eliminated)
                    if next_pref is not None:
                        transfers[next_pref] += b.weight
                    else:
                        transfers["[EXHAUSTED]"] += b.weight

            rounds_history.append(
                RoundTally(
                    round_number=current_round,
                    candidate_votes=tallies,
                    total_active_weight=active_weight,
                    majority_threshold=threshold,
                    eliminated_candidate=candidate_to_eliminate,
                    transfers=dict(transfers),
                    is_decisive=False,
                )
            )

            eliminated.add(candidate_to_eliminate)
            current_round += 1

        # Count exhausted ballots
        exhausted_count = sum(
            1 for b in ballots if b.get_current_preference(eliminated) is None and b.rankings
        )

        # Compute cryptographic audit hash
        audit_payload = f"{winner}:{len(rounds_history)}:{[r.round_number for r in rounds_history]}"
        audit_hash = hashlib.sha256(audit_payload.encode("utf-8")).hexdigest()

        return IRVElectionResult(
            winner=winner,
            is_consensus_reached=winner is not None,
            total_rounds=len(rounds_history),
            all_candidates=all_candidates,
            rounds=rounds_history,
            condorcet_winner=condorcet_winner,
            borda_scores=borda_scores,
            exhausted_ballot_count=exhausted_count,
            audit_hash=audit_hash,
        )

    def _compute_borda_scores(
        self,
        ballots: Sequence[Ballot],
        candidates: Sequence[str],
    ) -> Dict[str, float]:
        """Calculates Borda count points for all candidates across ballots."""
        m = len(candidates)
        scores: Dict[str, float] = {c: 0.0 for c in candidates}

        for b in ballots:
            ranked_in_ballot = list(b.rankings)
            for rank_idx, cand in enumerate(ranked_in_ballot):
                if cand in scores:
                    points = max(0, m - 1 - rank_idx)
                    scores[cand] += points * b.weight

        return scores

    def _find_condorcet_winner(
        self,
        ballots: Sequence[Ballot],
        candidates: Sequence[str],
    ) -> Optional[str]:
        """
        Determines the Condorcet winner if one exists.
        A candidate who beats all other candidates in head-to-head pairwise comparison.
        """
        if len(candidates) < 2:
            return candidates[0] if candidates else None

        # Matrix: pairwise[A][B] = votes preferring A over B
        pairwise: Dict[str, Dict[str, float]] = {
            a: {b: 0.0 for b in candidates if b != a} for a in candidates
        }

        for ballot in ballots:
            rankings = ballot.rankings
            for i, a in enumerate(candidates):
                for j, b in enumerate(candidates):
                    if a == b:
                        continue
                    # Check which comes earlier in ballot rankings
                    idx_a = rankings.index(a) if a in rankings else 999999
                    idx_b = rankings.index(b) if b in rankings else 999999
                    if idx_a < idx_b:
                        pairwise[a][b] += ballot.weight

        # Check for Condorcet winner
        for a in candidates:
            beats_all = True
            for b in candidates:
                if a == b:
                    continue
                if pairwise[a][b] <= pairwise[b][a]:
                    beats_all = False
                    break
            if beats_all:
                return a

        return None
