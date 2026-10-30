"""Integration and unit tests for Batch 28: eCPG, Time-Travel Debugging, and Continuous eBPF Profiling."""

from __future__ import annotations

import pytest

from krone.rag.selecom_hybrid_retriever import (
    CodeDocument,
    RetrievalLeg,
    ScoredCodeMatch,
    SeleComHybridRetriever,
)
from krone.rag.artifact_graph_linker import (
    ArtifactGraphLinker,
    ArtifactSource,
    BlastRadiusReport,
    EngineeringArtifact,
)
from krone.specialists.autonomous_root_cause_agent import (
    AutonomousRootCauseAgent,
    FlamegraphHotspotEvidence,
    RootCauseAnalysisReport,
    WatchpointEvidence,
)


@pytest.mark.asyncio
async def test_selecom_hybrid_retriever_6leg_rrf_and_ppr() -> None:
    """Verifies 6-leg RRF retrieval with Personalized PageRank and SeleCom compression."""
    retriever = SeleComHybridRetriever(rrf_k=60, ppr_alpha=0.85)

    matches: list[ScoredCodeMatch] = await retriever.retrieve("virtualized rope text buffer edits", top_k=2)
    assert len(matches) > 0
    top = matches[0]
    assert "rope" in top.document.file_path or "diff" in top.document.file_path
    assert top.rrf_score > 0.0
    assert top.final_score > top.rrf_score  # PPR boost applied
    assert len(top.compressed_content) > 0
    assert len(top.leg_ranks) == 6

    # Verify query targeting flamegraph view
    flame_matches = await retriever.retrieve("differential flamegraph ebpf hotspot", top_k=1)
    assert len(flame_matches) == 1
    assert "flame" in flame_matches[0].document.file_path.lower()


@pytest.mark.asyncio
async def test_artifact_graph_linker_blast_radius() -> None:
    """Verifies cross-source artifact graph linker and blast-radius impact analysis."""
    linker = ArtifactGraphLinker(risk_fanout_threshold=5)

    report: BlastRadiusReport = await linker.compute_blast_radius("CodeBufferEntity", max_depth=3)

    assert report.root_artifact_id == "CodeBufferEntity"
    assert "CodeBufferEntity" in report.impacted_symbols
    assert any("rope_buffer.rs" in fp for fp in report.impacted_files)
    assert len(report.linked_jira_tickets) >= 1
    assert len(report.affected_testrail_tests) >= 1
    assert report.fan_out_count >= 2
    assert 0.0 <= report.risk_score <= 1.0


@pytest.mark.asyncio
async def test_autonomous_root_cause_agent_diagnosis() -> None:
    """Tests root-cause correlation of rr watchpoints with differential flame graphs."""
    agent = AutonomousRootCauseAgent()

    watchpoints = [
        WatchpointEvidence(
            tick=104,
            address=0x7fff00,
            old_val=4096,
            new_val=8192,
            mutating_function="reallocate_rope_buffer",
            source_line=145,
        ),
    ]

    hotspots = [
        FlamegraphHotspotEvidence(
            symbol_name="reallocate_rope_buffer",
            base_samples=100,
            head_samples=950,
            delta_samples=850,
            pct_change=850.0,
            file_path="src/editor/rope_buffer.rs",
            line_number=145,
        ),
    ]

    report: RootCauseAnalysisReport = await agent.diagnose_and_remediate(
        defect_id="BUG-409",
        error_message="Unexpected heap exhaustion during large text insertion",
        watchpoints=watchpoints,
        flamegraph_hotspots=hotspots,
    )

    assert report.defect_id == "BUG-409"
    assert report.culprit_symbol == "reallocate_rope_buffer"
    assert report.culprit_line == 145
    assert report.watchpoint_tick == 104
    assert report.flamegraph_delta_pct == 850.0
    assert report.confidence_score >= 0.90
    assert "proof_assert!" in report.remediation_patch
