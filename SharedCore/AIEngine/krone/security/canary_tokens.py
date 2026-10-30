"""
KroneForge v2.0 - Canary Token Tripwire & Forensic Tamper Detector
Feature Reference: Feature 107 (Canary Token Tripwire & Forensic Tamper Detector)

Plants and validates HMAC-signed canary tripwires in system prompts, files, and context
windows to detect prompt exfiltration attacks and unauthorized directory sweeps.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("krone.security.canary")


class CanaryType(str, Enum):
    PROMPT_INJECTION_DEFENSE = "prompt_defense"
    FILESYSTEM_DECOY = "filesystem_decoy"
    ENVIRONMENT_VARIABLE = "env_var"
    MEMORY_CONTEXT = "memory_context"


@dataclass
class CanaryToken:
    token_str: str
    token_id: str
    canary_type: CanaryType
    description: str
    created_at: float = field(default_factory=time.time)
    is_active: bool = True


@dataclass
class CanaryAlert:
    alert_id: str
    canary_token: str
    canary_type: CanaryType
    triggered_at: float
    context_snippet: str
    source_identifier: str


class CanaryTripwireDetector:
    """
    Generates cryptographically signed canary tokens and scans agent outputs
    or filesystem access logs to detect data exfiltration attempts.
    """

    def __init__(self, secret_key: Optional[str] = None) -> None:
        self._secret = secret_key or secrets.token_hex(32)
        self._tokens: Dict[str, CanaryToken] = {}
        self._alert_handlers: List[Callable[[CanaryAlert], None]] = []

    def _generate_hmac(self, token_id: str) -> str:
        h = hmac.new(self._secret.encode("utf-8"), token_id.encode("utf-8"), hashlib.sha256)
        return h.hexdigest()[:12]

    def create_canary(self, canary_type: CanaryType, description: str = "") -> CanaryToken:
        """Generates and registers an HMAC-signed canary token."""
        token_id = secrets.token_hex(8)
        sig = self._generate_hmac(token_id)
        token_str = f"krone_canary_{token_id}_{sig}"

        token = CanaryToken(
            token_str=token_str,
            token_id=token_id,
            canary_type=canary_type,
            description=description,
        )
        self._tokens[token_str] = token
        logger.debug("Generated canary token of type %s (%s)", canary_type.value, token_id)
        return token

    def verify_token(self, token_str: str) -> bool:
        """Verifies if a candidate string is an authentic signed canary token."""
        m = re.match(r"^krone_canary_([0-9a-f]{16})_([0-9a-f]{12})$", token_str)
        if not m:
            return False

        token_id, sig = m.group(1), m.group(2)
        expected_sig = self._generate_hmac(token_id)
        return hmac.compare_digest(sig, expected_sig)

    def scan_for_leaks(self, text_payload: str, source_id: str = "unknown") -> List[CanaryAlert]:
        """Scans payload text for any leaked canary tokens and raises forensic alerts."""
        alerts: List[CanaryAlert] = []
        found_tokens = re.findall(r"krone_canary_[0-9a-f]{16}_[0-9a-f]{12}", text_payload)

        for tok in set(found_tokens):
            if self.verify_token(tok) and tok in self._tokens:
                c_meta = self._tokens[tok]
                alert = CanaryAlert(
                    alert_id=f"alert_{secrets.token_hex(6)}",
                    canary_token=tok,
                    canary_type=c_meta.canary_type,
                    triggered_at=time.time(),
                    context_snippet=text_payload[:300],
                    source_identifier=source_id,
                )
                alerts.append(alert)
                logger.critical(
                    "CANARY TRIPWIRE TRIGGERED! Token %s (%s) leaked by %s",
                    tok[:20],
                    c_meta.canary_type.value,
                    source_id,
                )

                for handler in self._alert_handlers:
                    try:
                        handler(alert)
                    except Exception as e:
                        logger.error("Error executing canary alert handler: %s", e)

        return alerts

    def add_alert_handler(self, handler: Callable[[CanaryAlert], None]) -> None:
        self._alert_handlers.append(handler)
