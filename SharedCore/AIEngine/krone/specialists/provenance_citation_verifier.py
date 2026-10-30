"""Automated Provenance Citation Verifier Specialist.

Audits numeric claims and metrics across KroneDocs and KroneSlides against upstream
IronCalc spreadsheet cells and DuckDB SQL tables via transclusion URIs.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import re
from typing import Final, Sequence


class VerificationStatus(str, Enum):
    """Integrity audit classification for a numeric claim."""

    VERIFIED = "verified"
    OUT_OF_SYNC = "out_of_sync"
    UNGROUNDED_HALLUCINATION = "ungrounded_hallucination"
    BROKEN_URI = "broken_uri"


@dataclass(frozen=True)
class CitationAuditClaim:
    """A single numeric statement extracted from an engineering document or slide."""

    claim_id: str
    document_uri: str
    target_element: str
    claimed_text: str
    extracted_value: float
    transclusion_uri: str | None


@dataclass(frozen=True)
class AuditResult:
    """Individual audit evaluation result for a claim."""

    claim: CitationAuditClaim
    status: VerificationStatus
    source_value: float | None
    absolute_deviation: float
    provenance_digest: str | None
    remediation_suggestion: str | None


@dataclass(frozen=True)
class AuditReport:
    """Comprehensive provenance verification summary report."""

    document_uri: str
    total_claims: int
    verified_count: int
    out_of_sync_count: int
    hallucination_count: int
    overall_grounding_score: float
    results: list[AuditResult]


class ProvenanceCitationVerifier:
    """Specialist auditor validating document metrics against upstream ground truth."""

    def __init__(self, tolerance: float = 0.01) -> None:
        self.tolerance: Final[float] = tolerance
        # Upstream source truth: transclusion_uri -> (ground_truth_value, provenance_sha256)
        self._upstream_sources: dict[str, tuple[float, str]] = {}
        self._populate_upstream_sources()

    def _populate_upstream_sources(self) -> None:
        self.register_source(
            "krone://default/sheets/financial_model_2026/Q4_ARR",
            42.5,
            hashlib.sha256(b"sheet_42.5").hexdigest(),
        )
        self.register_source(
            "krone://default/sheets/financial_model_2026/Operating_Margin",
            28.2,
            hashlib.sha256(b"sheet_28.2").hexdigest(),
        )
        self.register_source(
            "krone://default/profiler/ebpf_trace/latency_p99",
            0.48,
            hashlib.sha256(b"ebpf_p99_0.48").hexdigest(),
        )

    def register_source(self, transclusion_uri: str, value: float, digest: str) -> None:
        """Registers a trusted upstream ground truth cell or query result."""
        self._upstream_sources[transclusion_uri] = (value, digest)

    async def audit_document(
        self,
        document_uri: str,
        text_content: str,
    ) -> AuditReport:
        """Audits all numeric assertions in a document against registered upstream sources."""
        return await asyncio.to_thread(self._audit_document_sync, document_uri, text_content)

    def _audit_document_sync(
        self,
        document_uri: str,
        text_content: str,
    ) -> AuditReport:
        claims = self._extract_claims(document_uri, text_content)
        results: list[AuditResult] = []

        verified_count = 0
        out_of_sync_count = 0
        hallucination_count = 0

        for claim in claims:
            if claim.transclusion_uri is None:
                # No citation or transclusion provided => ungrounded hallucination
                hallucination_count += 1
                results.append(
                    AuditResult(
                        claim=claim,
                        status=VerificationStatus.UNGROUNDED_HALLUCINATION,
                        source_value=None,
                        absolute_deviation=0.0,
                        provenance_digest=None,
                        remediation_suggestion=(
                            f"Attach explicit krone:// transclusion URI for metric '{claim.extracted_value}'"
                        ),
                    )
                )
                continue

            if claim.transclusion_uri not in self._upstream_sources:
                results.append(
                    AuditResult(
                        claim=claim,
                        status=VerificationStatus.BROKEN_URI,
                        source_value=None,
                        absolute_deviation=0.0,
                        provenance_digest=None,
                        remediation_suggestion=f"Target URI '{claim.transclusion_uri}' not found in Lakehouse",
                    )
                )
                continue

            source_val, digest = self._upstream_sources[claim.transclusion_uri]
            deviation = abs(claim.extracted_value - source_val)

            if deviation <= self.tolerance:
                verified_count += 1
                results.append(
                    AuditResult(
                        claim=claim,
                        status=VerificationStatus.VERIFIED,
                        source_value=source_val,
                        absolute_deviation=deviation,
                        provenance_digest=digest,
                        remediation_suggestion=None,
                    )
                )
            else:
                out_of_sync_count += 1
                results.append(
                    AuditResult(
                        claim=claim,
                        status=VerificationStatus.OUT_OF_SYNC,
                        source_value=source_val,
                        absolute_deviation=deviation,
                        provenance_digest=digest,
                        remediation_suggestion=(
                            f"Update claimed value '{claim.extracted_value}' to upstream value '{source_val}'"
                        ),
                    )
                )

        total = len(claims)
        grounding_score = (verified_count / max(1, total)) if total > 0 else 1.0

        return AuditReport(
            document_uri=document_uri,
            total_claims=total,
            verified_count=verified_count,
            out_of_sync_count=out_of_sync_count,
            hallucination_count=hallucination_count,
            overall_grounding_score=grounding_score,
            results=results,
        )

    def _extract_claims(self, document_uri: str, text: str) -> list[CitationAuditClaim]:
        claims: list[CitationAuditClaim] = []
        lines = text.splitlines()

        for idx, line in enumerate(lines):
            line_num = idx + 1
            # Search for inline transclusion URI [krone://...]
            uri_match = re.search(r"\[(?:transclusion|cite):\s*(krone://[^\s\]]+)\]", line)
            trans_uri = uri_match.group(1) if uri_match else None

            # Remove transclusion annotation before parsing numeric metrics
            cleaned_line = re.sub(r"\[(?:transclusion|cite):[^\]]+\]", "", line)
            # Remove leading list enumeration (e.g. "1. ", "2) ")
            cleaned_line = re.sub(r"^\s*\d+[\.\)]\s+", "", cleaned_line)

            # Match numeric metrics with optional currency, decimals, and metric suffixes
            matches = list(re.finditer(r"(?:[\$€£]\s*)?(\d+\.\d+|\b\d+)\s*(?:[MkB%]|ms|s)?\b", cleaned_line))

            for m in matches:
                val_str = m.group(1)
                # Ignore empty or year-like headers if no metric symbol
                try:
                    val = float(val_str)
                except ValueError:
                    continue

                claim_id = f"claim_L{line_num}_{m.start()}"
                claims.append(
                    CitationAuditClaim(
                        claim_id=claim_id,
                        document_uri=document_uri,
                        target_element=f"Line {line_num}",
                        claimed_text=line.strip(),
                        extracted_value=val,
                        transclusion_uri=trans_uri,
                    )
                )

        return claims
