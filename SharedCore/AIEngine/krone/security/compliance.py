"""
Enterprise Compliance Auditor & Cryptographic Audit Ledger for KroneForge.
Combines deterministic static security analysis (secret detection, OWASP patterns)
with LLM compliance auditing and immutable SHA-256 hash-chained receipt tracking.
"""

import hashlib
import json
import logging
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

from config import settings
from krone.council.factory import SwarmFactory

logger = logging.getLogger(__name__)

# Deterministic static secret detectors
SECRET_PATTERNS = [
    (re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"), "Hardcoded Private Key"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "Hardcoded AWS Access Key ID"),
    (re.compile(r"\beyJ[A-Za-z0-9-_]+\.[A-Za-z0-9-_]+\.[A-Za-z0-9-_]+\b"), "Hardcoded JWT Token"),
    (re.compile(r"(?:api[_-]?key|secret|password|auth_token)\s*=\s*['\"][a-zA-Z0-9_\-+=/]{16,}['\"]", re.IGNORECASE), "High-Entropy Hardcoded Secret/Token"),
    (re.compile(r"SELECT\s+.*?\s+FROM\s+.*?\s+WHERE\s+.*?\+\s*[a-zA-Z0-9_]+", re.IGNORECASE), "SQL String Concatenation Vulnerability"),
]


class ComplianceAuditor:
    """
    Enterprise-Grade Compliance Agent.
    Validates code against security policies, hunts for hardcoded secrets/OWASP flaws,
    and records immutable hash-chained audit receipts into the compliance ledger.
    """

    def __init__(self, ledger_path: Optional[str] = None):
        self.agent = SwarmFactory.create_critic()
        self.agent.system_prompt = (
            "You are the Enterprise Compliance Auditor. Ruthlessly inspect the provided code "
            "for OWASP vulnerabilities, PII data leaks, and insecure network/disk access. "
            "If any violation exists, reply strictly with: REJECTED: <detailed_reason>. "
            "If completely secure and compliant, reply strictly with: APPROVED."
        )

        if ledger_path:
            self.ledger_path = Path(ledger_path).resolve()
        else:
            self.ledger_path = (Path(settings.WORKSPACE_ROOT) / ".krone" / "data" / "compliance_ledger.jsonl").resolve()

        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def _static_security_scan(self, code: str) -> Optional[str]:
        """Runs fast deterministic regex scanning for secrets and obvious vulnerabilities."""
        for pattern, description in SECRET_PATTERNS:
            if pattern.search(code):
                return f"Static Compliance Violation: {description} detected in implementation."
        return None

    def audit_code(self, code: str) -> Tuple[bool, str]:
        """
        Audits implementation using static checks followed by Critic agent verification.
        Returns (is_approved: bool, feedback_or_receipt_hash: str).
        """
        logger.info("[Compliance Auditor] Scanning implementation for Enterprise compliance violations...")

        # 1. Deterministic static analysis pass
        static_violation = self._static_security_scan(code)
        if static_violation:
            logger.warning("[Compliance Auditor] %s", static_violation)
            return False, static_violation

        # 2. LLM Cognitive Audit Pass
        try:
            response = self.agent.invoke(f"Audit the following implementation:\n{code}")
        except Exception as e:
            logger.error("[Compliance Auditor] Audit agent invocation failed: %s", e)
            return False, f"Audit Execution Error: {e}"

        has_approved = bool(re.search(r"\bAPPROVED\b", response, re.IGNORECASE))
        has_rejected = bool(re.search(r"\b(?:REJECTED|FAILED|DISAPPROVED)\b", response, re.IGNORECASE))

        if has_approved and not has_rejected:
            receipt_hash = self._generate_audit_receipt(code)
            logger.info("[Compliance Auditor] Code APPROVED. Cryptographic receipt: %s", receipt_hash)
            return True, receipt_hash

        logger.warning("[Compliance Auditor] Policy Violation Detected:\n%s", response[:300])
        return False, response

    def _get_latest_hash(self) -> str:
        """Retrieves previous block hash from ledger for cryptographic chaining."""
        if not self.ledger_path.is_file():
            return "GENESIS_BLOCK"

        last_line = ""
        try:
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        last_line = line.strip()
            if last_line:
                data = json.loads(last_line)
                return data.get("hash", "GENESIS_BLOCK")
        except Exception as e:
            logger.warning("Error reading compliance ledger head: %s", e)

        return "GENESIS_BLOCK"

    def _generate_audit_receipt(self, code: str) -> str:
        """
        Computes SHA-256 hash chained with previous audit block and appends to immutable ledger.
        """
        prev_hash = self._get_latest_hash()
        timestamp = str(time.time())
        payload = f"{code}{timestamp}{prev_hash}".encode("utf-8")
        receipt_hash = hashlib.sha256(payload).hexdigest()

        audit_entry = {
            "timestamp": timestamp,
            "hash": receipt_hash,
            "prev_hash": prev_hash,
            "status": "APPROVED",
            "compliance_standard": "SOC2_GDPR_STRICT",
        }

        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(audit_entry) + "\n")
        except Exception as e:
            logger.error("Failed to append audit entry to %s: %s", self.ledger_path, e, exc_info=True)

        return receipt_hash
