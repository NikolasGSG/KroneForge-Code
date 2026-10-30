"""
Context-Aware Secret Sanitizer and Zero-Leak Redactor.
Feature 65: Pre-flight redaction engine identifying and replacing API keys, JWTs,
private keys, and connection credentials with reversible placeholders prior to inference.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.security.secret_sanitizer")


@dataclass
class RedactionFinding:
    placeholder: str
    category: str
    original_masked: str
    line_number: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SanitizedOutput:
    sanitized_text: str
    redactions_count: int
    findings: List[RedactionFinding]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sanitized_text": self.sanitized_text,
            "redactions_count": self.redactions_count,
            "findings": [f.to_dict() for f in self.findings],
        }


class ContextSecretSanitizer:
    """
    Scans and neutralizes sensitive credentials from code, prompts, and logs,
    maintaining an in-memory session mapping for safe client-side restoration.
    """

    PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
        ("AWS_ACCESS_KEY", re.compile(r"""\bAKIA[0-9A-Z]{16}\b""")),
        ("GITHUB_PAT", re.compile(r"""\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,255}\b""")),
        ("OPENAI_KEY", re.compile(r"""\bsk-[A-Za-z0-9_-]{32,64}\b""")),
        ("GOOGLE_API_KEY", re.compile(r"""\bAIza[0-9A-Za-z-_]{35}\b""")),
        ("SLACK_TOKEN", re.compile(r"""\bxox[baprs]-[0-9A-Za-z_-]{10,48}\b""")),
        ("JWT_TOKEN", re.compile(r"""\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b""")),
        ("PRIVATE_KEY", re.compile(r"""-----BEGIN (?:[A-Z0-9 ]+)?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+)?PRIVATE KEY-----""")),
        ("URL_CREDENTIALS", re.compile(r"""https?://([^:\s]+):([^@\s]+)@""")),
        ("GENERIC_SECRET_ASSIGNMENT", re.compile(r"""(?i)(?:api_key|secret_key|auth_token|client_secret|password)\s*=\s*['"]([A-Za-z0-9_\-+=/]{16,})['"]""")),
    ]

    def __init__(self) -> None:
        self._token_map: Dict[str, str] = {}  # placeholder -> original_secret

    def _mask_secret(self, secret: str) -> str:
        """Returns partially masked string (first 3 and last 3 chars visible)."""
        if len(secret) <= 8:
            return "***"
        return f"{secret[:3]}...{secret[-3:]}"

    def sanitize(self, text: str) -> SanitizedOutput:
        """
        Replaces sensitive credentials with deterministic reversible token placeholders.
        """
        if not text:
            return SanitizedOutput(sanitized_text="", redactions_count=0, findings=[])

        sanitized = text
        findings: List[RedactionFinding] = []
        counter = 0

        for category, pattern in self.PATTERNS:
            matches = list(pattern.finditer(sanitized))
            # Process in reverse to maintain string index offsets
            for match in reversed(matches):
                secret = match.group(0)
                # Compute short digest for consistent token naming
                digest = hashlib.sha256(secret.encode("utf-8")).hexdigest()[:8]
                placeholder = f"[REDACTED_{category}_{digest}]"

                self._token_map[placeholder] = secret
                counter += 1

                line_num = sanitized[:match.start()].count("\n") + 1
                findings.append(
                    RedactionFinding(
                        placeholder=placeholder,
                        category=category,
                        original_masked=self._mask_secret(secret),
                        line_number=line_num,
                    )
                )

                sanitized = sanitized[:match.start()] + placeholder + sanitized[match.end():]

        findings.reverse()
        return SanitizedOutput(
            sanitized_text=sanitized,
            redactions_count=len(findings),
            findings=findings,
        )

    def desanitize(self, text: str) -> str:
        """
        Restores sanitized tokens back to their original values locally.
        """
        restored = text
        for placeholder, original in self._token_map.items():
            if placeholder in restored:
                restored = restored.replace(placeholder, original)
        return restored

    def clear_session_map(self) -> None:
        """Flushes in-memory token translation tables."""
        self._token_map.clear()
