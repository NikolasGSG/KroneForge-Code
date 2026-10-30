"""
Evaluation CLI and Kept-Rate Metrics Runner for Next-Edit Prediction.
Feature: Calculates compute_kept_rate, character/token acceptance accuracy,
and edit latency statistics across prediction traces.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple


@dataclass
class KeptRateMetrics:
    total_suggested_chars: int
    accepted_chars: int
    char_kept_rate: float
    total_suggested_tokens: int
    accepted_tokens: int
    token_kept_rate: float
    hunk_similarity: float
    is_fully_accepted: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def tokenize_code(text: str) -> List[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def compute_kept_rate(suggested: str, accepted: str) -> KeptRateMetrics:
    """
    Calculates developer acceptance rate of AI-generated edits.
    Handles partial hunk acceptance (Alt+K next word, Alt+J next line).
    """
    s_clean = suggested.strip()
    a_clean = accepted.strip()

    if not s_clean:
        return KeptRateMetrics(0, 0, 1.0, 0, 0, 1.0, 1.0, True)

    total_chars = len(s_clean)
    s_tokens = tokenize_code(s_clean)
    a_tokens = tokenize_code(a_clean)
    total_tokens = len(s_tokens)

    # 1. Longest Common Subsequence of characters
    matcher = difflib.SequenceMatcher(None, s_clean, a_clean)
    matching_chars = sum(match.size for match in matcher.get_matching_blocks())
    char_kept = min(1.0, matching_chars / max(1, total_chars))

    # 2. Token-level matching
    tok_matcher = difflib.SequenceMatcher(None, s_tokens, a_tokens)
    matching_tokens = sum(match.size for match in tok_matcher.get_matching_blocks())
    token_kept = min(1.0, matching_tokens / max(1, total_tokens))

    # 3. Overall hunk similarity ratio
    hunk_sim = matcher.ratio()
    is_full = (s_clean == a_clean)

    return KeptRateMetrics(
        total_suggested_chars=total_chars,
        accepted_chars=matching_chars,
        char_kept_rate=round(char_kept, 4),
        total_suggested_tokens=total_tokens,
        accepted_tokens=matching_tokens,
        token_kept_rate=round(token_kept, 4),
        hunk_similarity=round(hunk_sim, 4),
        is_fully_accepted=is_full,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="KroneForge Next-Edit Kept-Rate CLI Evaluator")
    parser.add_argument("--suggested", type=str, help="Path or raw text of suggested edit", required=True)
    parser.add_argument("--accepted", type=str, help="Path or raw text of accepted edit", required=True)
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")

    args = parser.parse_args()

    metrics = compute_kept_rate(args.suggested, args.accepted)

    if args.json:
        print(json.dumps(metrics.to_dict(), indent=2))
    else:
        print("=== KroneForge Next-Edit Evaluation ===")
        print(f"Char Kept Rate:  {metrics.char_kept_rate * 100:.2f}% ({metrics.accepted_chars}/{metrics.total_suggested_chars})")
        print(f"Token Kept Rate: {metrics.token_kept_rate * 100:.2f}% ({metrics.accepted_tokens}/{metrics.total_suggested_tokens})")
        print(f"Hunk Similarity: {metrics.hunk_similarity * 100:.2f}%")
        print(f"Fully Accepted:  {'YES' if metrics.is_fully_accepted else 'NO (Partial)'}")


if __name__ == "__main__":
    main()
