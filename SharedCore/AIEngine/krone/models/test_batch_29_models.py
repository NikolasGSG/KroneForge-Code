"""Integration and unit tests for Batch 29: Multimodal Lakehouse & Cross-Suite Transclusion."""

from __future__ import annotations

import pytest

from krone.rag.multimodal_lakehouse_rag import (
    ArtifactDomain,
    CorrelatedEvidence,
    MultimodalLakehouseRagPlanner,
    QueryPlan,
)
from krone.specialists.provenance_citation_verifier import (
    AuditReport,
    ProvenanceCitationVerifier,
    VerificationStatus,
)
from krone.specialists.autonomous_data_pipeline import (
    AutonomousDataPipeline,
    PipelineIngestionResult,
    SourceFormat,
)


@pytest.mark.asyncio
async def test_multimodal_lakehouse_rag_planner() -> None:
    """Verifies multimodal SQL + vector + FTS query planning and cross-suite evidence correlation."""
    planner = MultimodalLakehouseRagPlanner()

    plan: QueryPlan = await planner.plan_query("Cloud revenue ARR margin in financial sheets and shareholder docs")
    assert ArtifactDomain.SHEETS in plan.target_domains
    assert ArtifactDomain.DOCS in plan.target_domains
    assert len(plan.fts_keywords) > 0

    evidence: list[CorrelatedEvidence] = await planner.execute_retrieval(plan, top_k=3)
    assert len(evidence) >= 2
    top = evidence[0]
    assert top.score > 0.0
    assert "krone://" in top.transclusion_uri
    assert len(top.provenance_hash) == 64
    assert any("arr_mil" in e.related_metrics for e in evidence)


@pytest.mark.asyncio
async def test_provenance_citation_verifier() -> None:
    """Verifies automated citation auditing against upstream IronCalc and DuckDB sources."""
    verifier = ProvenanceCitationVerifier(tolerance=0.05)

    doc_text = """
    Q4 Financial Performance Summary:
    1. Cloud ARR reached $42.5M [transclusion: krone://default/sheets/financial_model_2026/Q4_ARR]
    2. Operating margin contracted to 15.0% [transclusion: krone://default/sheets/financial_model_2026/Operating_Margin]
    3. Speculative moonshot revenue reached $99.9M without ground truth.
    """

    report: AuditReport = await verifier.audit_document("krone://default/docs/audit_test", doc_text)

    assert report.total_claims == 3
    assert report.verified_count == 1
    assert report.out_of_sync_count == 1
    assert report.hallucination_count == 1
    assert 0.3 <= report.overall_grounding_score <= 0.35

    verified_claim = [r for r in report.results if r.status == VerificationStatus.VERIFIED][0]
    assert verified_claim.claim.extracted_value == 42.5
    assert verified_claim.provenance_digest is not None

    out_of_sync_claim = [r for r in report.results if r.status == VerificationStatus.OUT_OF_SYNC][0]
    assert out_of_sync_claim.source_value == 28.2
    assert out_of_sync_claim.remediation_suggestion is not None


@pytest.mark.asyncio
async def test_autonomous_data_pipeline_etl() -> None:
    """Verifies schema inference, ETL processing, and LanceDB fragment manifest versioning."""
    pipeline = AutonomousDataPipeline()

    csv_data = """id,service_name,latency_ms,active
1,auth_service,12.5,true
2,billing_api,45.2,true
3,cache_redis,0.8,false
"""

    result: PipelineIngestionResult = await pipeline.ingest_dataset(
        table_name="microservice_telemetry",
        raw_data=csv_data,
        format_type=SourceFormat.CSV,
    )

    assert result.table_name == "microservice_telemetry"
    assert result.manifest_version == 1
    assert result.rows_ingested == 3
    assert len(result.columns_inferred) == 4
    assert "frag_microservice_telemetry_v0001" in result.fragment_id
    assert len(result.manifest_commit_sha256) == 64
    assert result.duration_ms >= 0.0

    col_types = {c.name: c.inferred_type for c in result.columns_inferred}
    assert col_types["id"] == "int64"
    assert col_types["service_name"] == "utf8"
    assert col_types["latency_ms"] == "float64"
    assert col_types["active"] == "bool"
