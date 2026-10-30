"""
Multi-Round Delphi Method Blinded Expert Deliberation Moderator.

Implements structured consensus convergence for heterogeneous agent panels:
  1. Anonymized, blinded Round 1 elicitation to eliminate bandwagon bias and groupthink
  2. Statistical synthesis: computes median, interquartile range (IQR), and outlier rationale
  3. Controlled feedback loop: shares summary statistics and prompts outlier revisions
  4. Automatic termination upon variance convergence (IQR < threshold) or max rounds
"""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("krone.council.delphi_method_moderator")


@dataclass(frozen=True)
class DelphiSubmission:
    """An individual agent's estimate and rationale."""
    expert_id: str
    numeric_estimate: float
    rationale: str
    confidence: float = 1.0


@dataclass(frozen=True)
class DelphiRoundSnapshot:
    """Aggregated statistics of an individual Delphi deliberation round."""
    round_number: int
    median_estimate: float
    mean_estimate: float
    q1_estimate: float
    q3_estimate: float
    interquartile_range: float
    standard_deviation: float
    anonymized_rationales: List[str]
    is_consensus_reached: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_number": self.round_number,
            "median": round(self.median_estimate, 4),
            "mean": round(self.mean_estimate, 4),
            "q1": round(self.q1_estimate, 4),
            "q3": round(self.q3_estimate, 4),
            "iqr": round(self.interquartile_range, 4),
            "std_dev": round(self.standard_deviation, 4),
            "is_consensus_reached": self.is_consensus_reached,
            "anonymized_rationales": self.anonymized_rationales,
        }


@dataclass(frozen=True)
class DelphiConsensusVerdict:
    """Final consensus verdict produced across all Delphi rounds."""
    task_topic: str
    final_consensus_estimate: float
    total_rounds: int
    variance_reduction_percent: float
    is_converged: bool
    round_history: List[DelphiRoundSnapshot]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_topic": self.task_topic,
            "final_consensus_estimate": round(self.final_consensus_estimate, 4),
            "total_rounds": self.total_rounds,
            "variance_reduction_percent": round(self.variance_reduction_percent, 2),
            "is_converged": self.is_converged,
            "round_history": [r.to_dict() for r in self.round_history],
        }


class DelphiMethodModerator:
    """
    Delphi panel deliberation moderator.
    
    Coordinates blind estimation rounds, computes distribution metrics,
    and constructs neutral feedback summaries.
    """

    def __init__(
        self,
        iqr_convergence_threshold: float = 0.10,
        max_rounds: int = 4,
    ) -> None:
        self.iqr_convergence_threshold = max(0.001, float(iqr_convergence_threshold))
        self.max_rounds = max(1, int(max_rounds))

    def process_round(
        self,
        round_number: int,
        submissions: Sequence[DelphiSubmission],
    ) -> DelphiRoundSnapshot:
        """
        Synthesizes submissions from a single round into an anonymized distribution snapshot.
        """
        if not submissions:
            raise ValueError("Cannot moderate an empty set of expert submissions.")

        estimates = sorted([s.numeric_estimate for s in submissions])
        n = len(estimates)

        # Statistical calculations
        median_val = statistics.median(estimates)
        mean_val = statistics.mean(estimates)
        std_val = statistics.stdev(estimates) if n > 1 else 0.0

        # Quartiles
        q1 = estimates[n // 4]
        q3 = estimates[(3 * n) // 4] if (3 * n) // 4 < n else estimates[-1]
        iqr = max(0.0, q3 - q1)

        # Check convergence: IQR relative to median or absolute
        norm_iqr = iqr / max(1e-6, abs(median_val))
        converged = norm_iqr <= self.iqr_convergence_threshold or iqr <= self.iqr_convergence_threshold

        # Anonymize and collect rationales
        anonymized = [
            f"[Expert {i+1}]: {sub.rationale}"
            for i, sub in enumerate(submissions)
            if sub.rationale.strip()
        ]

        return DelphiRoundSnapshot(
            round_number=round_number,
            median_estimate=median_val,
            mean_estimate=mean_val,
            q1_estimate=q1,
            q3_estimate=q3,
            interquartile_range=iqr,
            standard_deviation=std_val,
            anonymized_rationales=anonymized,
            is_consensus_reached=converged,
        )

    def generate_feedback_prompt(
        self,
        snapshot: DelphiRoundSnapshot,
        expert_estimate: float,
    ) -> str:
        """
        Generates structured feedback prompting an expert to reconsider their estimate.
        """
        is_low = expert_estimate < snapshot.q1_estimate
        is_high = expert_estimate > snapshot.q3_estimate

        lines = [
            f"--- Delphi Round {snapshot.round_number} Feedback ---",
            f"Panel Median: {snapshot.median_estimate:.3f} | IQR: [{snapshot.q1_estimate:.3f}, {snapshot.q3_estimate:.3f}]",
            f"Your previous estimate was: {expert_estimate:.3f}",
        ]

        if is_low:
            lines.append("Note: Your estimate falls in the lower quartile of panel estimates.")
        elif is_high:
            lines.append("Note: Your estimate falls in the upper quartile of panel estimates.")
        else:
            lines.append("Note: Your estimate lies within the central interquartile range.")

        lines.append("Selected panel rationales from this round:")
        for r in snapshot.anonymized_rationales[:4]:
            lines.append(f"  - {r}")

        lines.append("Please provide your updated estimate and rationale for the next round.")
        return "\n".join(lines)

    def finalize_verdict(
        self,
        topic: str,
        round_snapshots: Sequence[DelphiRoundSnapshot],
    ) -> DelphiConsensusVerdict:
        """
        Compiles final verdict across all completed deliberation rounds.
        """
        if not round_snapshots:
            raise ValueError("No round snapshots provided to finalize verdict.")

        first_round = round_snapshots[0]
        last_round = round_snapshots[-1]

        # Variance reduction calculation
        initial_var = first_round.interquartile_range
        final_var = last_round.interquartile_range

        if initial_var > 1e-9:
            reduction_pct = max(0.0, (1.0 - (final_var / initial_var)) * 100.0)
        else:
            reduction_pct = 100.0

        return DelphiConsensusVerdict(
            task_topic=topic,
            final_consensus_estimate=last_round.median_estimate,
            total_rounds=len(round_snapshots),
            variance_reduction_percent=reduction_pct,
            is_converged=last_round.is_consensus_reached,
            round_history=list(round_snapshots),
        )
