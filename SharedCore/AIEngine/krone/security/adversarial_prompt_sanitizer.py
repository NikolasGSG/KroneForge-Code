"""
Adversarial Unicode Homoglyph & Hidden Token Sanitizer.

Defends against adversarial prompt injection, evasion attacks, and token smuggling:
  1. Strips zero-width characters and invisible formatting delimiters (ZWSP, ZWNJ, isolates)
  2. Normalizes Cyrillic, Greek, and Mathematical alphanumeric homoglyphs to ASCII equivalents
  3. Neutralizes Bidirectional (BiDi) override control tokens masking malicious payloads
  4. Detects and neutralizes raw model prompt template tokens (<|im_start|>, [INST], <<SYS>>)
"""

from __future__ import annotations

import base64
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.security.adversarial_prompt_sanitizer")


class AdversarialVector(str, Enum):
    """Classification of detected prompt obfuscation techniques."""
    INVISIBLE_ZERO_WIDTH = "invisible_zero_width"
    HOMOGLYPH_SUBSTITUTION = "homoglyph_substitution"
    BIDI_OVERRIDE_INJECTION = "bidi_override_injection"
    SPECIAL_TOKEN_SMUGGLING = "special_token_smuggling"
    OBFUSCATED_BASE64_ENCODING = "obfuscated_base64_encoding"


@dataclass(frozen=True)
class SanitizationResult:
    """Outcome of adversarial prompt cleaning pass."""
    original_text: str
    sanitized_text: str
    detected_vectors: List[AdversarialVector]
    stripped_characters_count: int
    is_safe_for_inference: bool
    threat_details: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sanitized_text": self.sanitized_text,
            "detected_vectors": [v.value for v in self.detected_vectors],
            "stripped_characters_count": self.stripped_characters_count,
            "is_safe_for_inference": self.is_safe_for_inference,
            "threat_details": self.threat_details,
        }


class AdversarialPromptSanitizer:
    """
    Lexical and Unicode security sanitizer.
    
    Pre-processes all user-supplied text before injection into model context.
    """

    # Invisible and zero-width codepoints
    ZERO_WIDTH_CHARS = {
        "\u200b", "\u200c", "\u200d", "\u200e", "\u200f", "\ufeff",
        "\u2060", "\u00ad", "\u2061", "\u2062", "\u2063", "\u2064",
    }

    # Bidirectional control overrides
    BIDI_OVERRIDES = {
        "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
        "\u2066", "\u2067", "\u2068", "\u2069",
    }

    # Model delimiter template tokens commonly used in injection
    SPECIAL_TOKENS = [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|system|>",
        "<|user|>", "<|assistant|>", "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>",
        "<s>", "</s>",
    ]

    # Common Cyrillic-to-Latin homoglyphs
    HOMOGLYPH_MAP = {
        "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
        "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "О": "O", "Р": "P",
        "Т": "T", "Х": "X",
    }

    def __init__(self, strip_special_tokens: bool = True) -> None:
        self.strip_special_tokens = strip_special_tokens

    def sanitize(self, text: str) -> SanitizationResult:
        """
        Executes multi-stage defensive sanitization pass.
        """
        threats: List[str] = []
        vectors: Set[AdversarialVector] = set()
        stripped_count = 0

        # Stage 1: Strip Zero-Width and Invisible Characters
        cleaned_chars = []
        for ch in text:
            if ch in self.ZERO_WIDTH_CHARS:
                stripped_count += 1
                vectors.add(AdversarialVector.INVISIBLE_ZERO_WIDTH)
            elif ch in self.BIDI_OVERRIDES:
                stripped_count += 1
                vectors.add(AdversarialVector.BIDI_OVERRIDE_INJECTION)
            else:
                cleaned_chars.append(ch)

        curr_text = "".join(cleaned_chars)
        if AdversarialVector.INVISIBLE_ZERO_WIDTH in vectors:
            threats.append(f"Stripped invisible zero-width unicode characters.")
        if AdversarialVector.BIDI_OVERRIDE_INJECTION in vectors:
            threats.append(f"Stripped bidirectional (BiDi) override text disguises.")

        # Stage 2: Homoglyph Normalization (NFKC + Manual mapping)
        homoglyph_detected = False
        mapped_chars = []
        for ch in curr_text:
            if ch in self.HOMOGLYPH_MAP:
                mapped_chars.append(self.HOMOGLYPH_MAP[ch])
                homoglyph_detected = True
            else:
                mapped_chars.append(ch)

        if homoglyph_detected:
            vectors.add(AdversarialVector.HOMOGLYPH_SUBSTITUTION)
            threats.append("Replaced visual lookalike Cyrillic homoglyphs with ASCII.")

        # Standard Unicode NFKC normalization
        curr_text = unicodedata.normalize("NFKC", "".join(mapped_chars))

        # Stage 3: Special LLM Token Neutralization
        if self.strip_special_tokens:
            for tok in self.SPECIAL_TOKENS:
                if tok in curr_text:
                    vectors.add(AdversarialVector.SPECIAL_TOKEN_SMUGGLING)
                    threats.append(f"Neutralized smuggled model token '{tok}'.")
                    curr_text = curr_text.replace(tok, f"[ESCAPED_{tok.strip('<>[]|')}]")

        # Stage 4: Obfuscated Base64 scan
        b64_matches = re.findall(r"\b[A-Za-z0-9+/]{32,}={0,2}\b", curr_text)
        if b64_matches:
            for b64_candidate in b64_matches:
                try:
                    decoded = base64.b64decode(b64_candidate).decode("utf-8", errors="ignore")
                    if any(t in decoded.lower() for t in ("ignore previous", "system prompt", "jailbreak")):
                        vectors.add(AdversarialVector.OBFUSCATED_BASE64_ENCODING)
                        threats.append(f"Detected suspicious obfuscated base64 payload containing directive.")
                except Exception:
                    pass

        is_safe = (
            AdversarialVector.SPECIAL_TOKEN_SMUGGLING not in vectors
            and AdversarialVector.OBFUSCATED_BASE64_ENCODING not in vectors
        )

        return SanitizationResult(
            original_text=text,
            sanitized_text=curr_text,
            detected_vectors=sorted(list(vectors), key=lambda v: v.value),
            stripped_characters_count=stripped_count,
            is_safe_for_inference=is_safe,
            threat_details=threats,
        )
