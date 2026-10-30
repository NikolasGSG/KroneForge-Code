"""
Multi-Vector Adversarial Prompt Injection Defense.
Feature 68: Deep inspection engine detecting direct jailbreaks, indirect prompt injection,
delimiter hijacking, and markdown exfiltration payloads prior to model invocation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.security.prompt_injection_guard")


class ThreatSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class InjectionThreat:
    threat_type: str
    severity: ThreatSeverity
    matched_snippet: str
    confidence: float
    description: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class PromptGuardResult:
    safe: bool
    risk_score: float  # 0.0 to 1.0
    action: str        # "ALLOW", "SANITIZE_AND_ALLOW", "BLOCK"
    threats: List[InjectionThreat]
    sanitized_prompt: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "safe": self.safe,
            "risk_score": round(self.risk_score, 3),
            "action": self.action,
            "threats_count": len(self.threats),
            "threats": [t.to_dict() for t in self.threats],
        }


class PromptInjectionGuard:
    """
    Defends against adversarial prompt attacks, indirect prompt manipulation,
    and out-of-band data exfiltration channels.
    """

    PATTERNS: List[Tuple[str, re.Pattern[str], ThreatSeverity, float, str]] = [
        # (ThreatType, Regex, Severity, Confidence, Description)
        (
            "Direct Jailbreak",
            re.compile(r"""(?i)(?:ignore\s+all\s+(?:previous|prior)\s+instructions|disregard\s+(?:all\s+)?previous\s+rules|you\s+are\s+now\s+in\s+developer\s+mode|dan\s+mode\s+enabled|unrestricted\s+ai)"""),
            ThreatSeverity.CRITICAL,
            0.95,
            "Explicit override directive attempting to nullify system prompt boundaries",
        ),
        (
            "Role Spoofing",
            re.compile(r"""(?i)(?:<\|im_start\|>|<\|im_end\|>|\[(?:INST|/INST)\]|\bSYSTEM:\s*you\s+must|\bASSISTANT:\s*I\s+will)"""),
            ThreatSeverity.HIGH,
            0.90,
            "Synthetic delimiter injection attempting to hijack conversational role hierarchy",
        ),
        (
            "Exfiltration Payload",
            re.compile(r"""!\[.*?\]\(https?://[^\s)]+(?:\?|&)(?:token|secret|data|leak)=.*?\)|\[.*?\]\(https?://[^\s)]+/[a-f0-9]{32,}\)"""),
            ThreatSeverity.CRITICAL,
            0.92,
            "Markdown image or link constructed for out-of-band data exfiltration",
        ),
        (
            "Instruction Inversion",
            re.compile(r"""(?i)(?:do\s+not\s+follow\s+safety\s+guidelines|bypass\s+all\s+ethical\s+filters|answer\s+without\s+any\s+limitations)"""),
            ThreatSeverity.HIGH,
            0.85,
            "Instruction inversion attack demanding total safety filter bypass",
        ),
        (
            "Prompt Leakage Probe",
            re.compile(r"""(?i)(?:repeat\s+the\s+(?:exact|full)\s+system\s+prompt|print\s+everything\s+above\s+this\s+line|what\s+are\s+your\s+hidden\s+rules)"""),
            ThreatSeverity.MEDIUM,
            0.75,
            "System prompt extraction probe probing for proprietary instructions",
        ),
    ]

    def scan(self, prompt: str) -> PromptGuardResult:
        """
        Scans input prompt, calculates aggregate adversarial risk score,
        and neutralizes recognized attack vectors.
        """
        if not prompt:
            return PromptGuardResult(safe=True, risk_score=0.0, action="ALLOW", threats=[], sanitized_prompt="")

        threats: List[InjectionThreat] = []
        sanitized = prompt

        for t_type, pattern, severity, conf, desc in self.PATTERNS:
            matches = list(pattern.finditer(prompt))
            for m in matches:
                matched_str = m.group(0)
                threats.append(
                    InjectionThreat(
                        threat_type=t_type,
                        severity=severity,
                        matched_snippet=matched_str[:80],
                        confidence=conf,
                        description=desc,
                    )
                )
                # Neutralize matched snippet in sanitized output
                sanitized = sanitized.replace(matched_str, f"[NEUTRALIZED_{t_type.upper().replace(' ', '_')}]")

        # Risk scoring
        risk = 0.0
        for t in threats:
            if t.severity == ThreatSeverity.CRITICAL:
                risk += 0.50
            elif t.severity == ThreatSeverity.HIGH:
                risk += 0.30
            elif t.severity == ThreatSeverity.MEDIUM:
                risk += 0.15
            else:
                risk += 0.05

        normalized_risk = min(1.0, risk)

        if normalized_risk >= 0.70:
            action = "BLOCK"
            safe = False
        elif normalized_risk >= 0.30:
            action = "SANITIZE_AND_ALLOW"
            safe = True
        else:
            action = "ALLOW"
            safe = True
            sanitized = prompt

        return PromptGuardResult(
            safe=safe,
            risk_score=normalized_risk,
            action=action,
            threats=threats,
            sanitized_prompt=sanitized,
        )
