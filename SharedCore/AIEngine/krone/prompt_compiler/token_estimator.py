"""
Fast, Deterministic Token Estimator for Code and Natural Language Prompts.
"""

from __future__ import annotations

import re
from typing import Dict

_TOKEN_CACHE: Dict[int, int] = {}


def estimate_tokens(text: str) -> int:
    """
    Heuristic token estimator optimized for codebases and technical prompts.
    Calibrated against standard BPE tokenizers (~3.5 to 3.8 characters per token).
    """
    if not text:
        return 0

    text_hash = hash(text)
    if text_hash in _TOKEN_CACHE:
        return _TOKEN_CACHE[text_hash]

    # Split by whitespace and code delimiters
    words = re.findall(r"\w+|[^\w\s]", text)
    count = 0
    for w in words:
        length = len(w)
        if length <= 4:
            count += 1
        elif length <= 8:
            count += 2
        else:
            count += (length + 3) // 4

    # Keep cache bounded to 10,000 entries
    if len(_TOKEN_CACHE) >= 10000:
        _TOKEN_CACHE.clear()

    _TOKEN_CACHE[text_hash] = count
    return count
