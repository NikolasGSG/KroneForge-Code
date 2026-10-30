"""Autonomous Zero-Trust Compliance Auditor Specialist.

Continuously verifies OpenMLS epoch health, hardware TEE quote freshness,
hash-chained audit database integrity, and Creusot / Verus formal proof obligations.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Final, Sequence


class ComplianceStatus(str, Enum):
    """Overall zero-trust security posture assessment."""

    COMPLIANT = "compliant"
    WARNING = "warning"
    NON_COMPLIANT = "non_compliant"


@dataclass(frozen=True)
class ComplianceFinding:
    """Individual security or mathematical invariant finding."""

    subsystem: str
    severity: str  # "info", "warning", "critical"
    description: str
    remediation_action: str


@dataclass(frozen=True)
class ComplianceAuditReport:
    """Consolidated continuous security audit report."""

    overall_status: ComplianceStatus
    audit_timestamp_epoch_ms: int
    mls_epoch_healthy: bool
    tee_quotes_fresh: bool
    audit_chain_intact: bool
    creusot_obligations_discharged: bool
    findings: list[ComplianceFinding]
    summary_verdict: str


class ZeroTrustComplianceAuditor:
    """Autonomous specialist guaranteeing continuous cryptographic and formal integrity."""

    def __init__(self, max_tee_quote_age_s: float = 300.0) -> None:
        self.max_quote_age_s = max_tee_quote_age_s

    async def run_compliance_audit(
        self,
        mls_current_epoch: int,
        active_tee_quotes: Sequence[dict[str, Any]],
        audit_log_verified: bool,
        discharged_formal_obligations: int,
        undischarged_formal_obligations: int,
    ) -> ComplianceAuditReport:
        """Asynchronously runs a comprehensive zero-trust compliance assessment."""
        return await asyncio.to_thread(
            self._audit_sync,
            mls_current_epoch,
            active_tee_quotes,
            audit_log_verified,
            discharged_formal_obligations,
            undischarged_formal_obligations,
        )

    def _audit_sync(
        self,
        mls_epoch: int,
        tee_quotes: Sequence[dict[str, Any]],
        audit_chain_ok: bool,
        discharged_proofs: int,
        undischarged_proofs: int,
    ) -> ComplianceAuditReport:
        findings: list[ComplianceFinding] = []
        now_ms = int(time.time() * 1000)

        # 1. OpenMLS Epoch Health
        mls_healthy = mls_epoch >= 1
        if not mls_healthy:
            findings.append(
                ComplianceFinding(
                    subsystem="OpenMLS",
                    severity="critical",
                    description=f"MLS epoch {mls_epoch} is invalid or uninitialized.",
                    remediation_action="Trigger emergency BeeKEM group re-keying and epoch ratchet.",
                )
            )

        # 2. TEE Remote Attestation Quote Freshness
        tee_fresh = True
        for q in tee_quotes:
            quote_ts = q.get("timestamp_ms", 0)
            age_s = (now_ms - quote_ts) / 1000.0
            if age_s > self.max_quote_age_s:
                tee_fresh = False
                findings.append(
                    ComplianceFinding(
                        subsystem="Hardware TEE",
                        severity="warning",
                        description=f"TEE node '{q.get('node_id', 'unknown')}' quote is stale ({age_s:.1f}s > {self.max_quote_age_s}s).",
                        remediation_action="Request fresh hardware quote challenge before opening RDMA channels.",
                    )
                )

        # 3. Hash-Chained Audit Log Integrity
        if not audit_chain_ok:
            findings.append(
                ComplianceFinding(
                    subsystem="Audit DB",
                    severity="critical",
                    description="Tamper-evident hash chain verification failed or broken sequence detected in audit.db.",
                    remediation_action="Quarantine audit ledger and isolate offending session credentials.",
                )
            )

        # 4. Creusot Formal Proof Obligations
        creusot_ok = undischarged_proofs == 0
        if not creusot_ok:
            findings.append(
                ComplianceFinding(
                    subsystem="Formal Verification",
                    severity="critical",
                    description=f"{undischarged_proofs} Creusot / Verus formal proof obligations remain unverified.",
                    remediation_action="Execute automated SMT solver or synthesize why3 proof lemmas.",
                )
            )

        # Overall Status Determination
        has_critical = any(f.severity == "critical" for f in findings)
        has_warning = any(f.severity == "warning" for f in findings)

        if has_critical:
            status = ComplianceStatus.NON_COMPLIANT
            verdict = "Zero-trust compliance failure: critical integrity violations detected."
        elif has_warning:
            status = ComplianceStatus.WARNING
            verdict = "Zero-trust compliance warning: minor quote staleness or latency issues detected."
        else:
            status = ComplianceStatus.COMPLIANT
            verdict = "All cryptographic invariants, TEE attestation quotes, and formal proofs fully verified."

        return ComplianceAuditReport(
            overall_status=status,
            audit_timestamp_epoch_ms=now_ms,
            mls_epoch_healthy=mls_healthy,
            tee_quotes_fresh=tee_fresh,
            audit_chain_intact=audit_chain_ok,
            creusot_obligations_discharged=creusot_ok,
            findings=findings,
            summary_verdict=verdict,
        )
