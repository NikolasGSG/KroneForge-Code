"""Cross-Source Artifact Graph Linker for Blast-Radius Impact Analysis.

Connects Jira tickets, Linear issues, TestRail test cases, Xray specifications,
and Git commit logs into Extended Code Property Graph (eCPG) nodes to evaluate
transitive blast radius and regression risk (`sem impact`).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, Sequence, TypeAlias

ArtifactId: TypeAlias = str


class ArtifactSource(str, Enum):
    """Origin system of the software engineering artifact."""

    JIRA = "jira"
    LINEAR = "linear"
    TESTRAIL = "testrail"
    XRAY = "xray"
    GIT_COMMIT = "git_commit"
    ECPG_CODE_NODE = "ecpg_code_node"


@dataclass(frozen=True)
class EngineeringArtifact:
    """An external or internal development artifact."""

    artifact_id: ArtifactId
    source: ArtifactSource
    title: str
    description: str
    target_symbols: tuple[str, ...]
    file_paths: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlastRadiusReport:
    """Calculated blast-radius impact analysis for a code mutation or ticket."""

    root_artifact_id: ArtifactId
    impacted_symbols: tuple[str, ...]
    impacted_files: tuple[str, ...]
    linked_jira_tickets: tuple[ArtifactId, ...]
    linked_linear_issues: tuple[ArtifactId, ...]
    affected_testrail_tests: tuple[ArtifactId, ...]
    affected_xray_tests: tuple[ArtifactId, ...]
    blast_radius_depth: int
    fan_out_count: int
    risk_score: float  # [0.0, 1.0]
    untested_critical_paths: int


class ArtifactGraphLinker:
    """Cross-source artifact graph linker and blast-radius impact analyzer."""

    def __init__(self, risk_fanout_threshold: int = 10) -> None:
        self.risk_fanout_threshold: Final[int] = risk_fanout_threshold
        self._artifacts: dict[ArtifactId, EngineeringArtifact] = {}
        self._symbol_to_artifacts: dict[str, set[ArtifactId]] = {}
        self._file_to_artifacts: dict[str, set[ArtifactId]] = {}
        self._graph_edges: dict[ArtifactId, set[ArtifactId]] = {}

        self._populate_sample_knowledge_graph()

    def _populate_sample_knowledge_graph(self) -> None:
        sample_artifacts = [
            EngineeringArtifact(
                artifact_id="JIRA-1042",
                source=ArtifactSource.JIRA,
                title="Optimize Rope text buffer deletion latency",
                description="High latency on multi-megabyte rope deletes under Windows DirectStorage.",
                target_symbols=("CodeBufferEntity", "delete_range"),
                file_paths=("src/editor/rope_buffer.rs",),
            ),
            EngineeringArtifact(
                artifact_id="LIN-88",
                source=ArtifactSource.LINEAR,
                title="Integrate eBPF 99Hz sampling profiler",
                description="Continuous stack sampling with Aya eBPF probes at 99Hz.",
                target_symbols=("AyaEbpf99HzSampler", "ingest_sample"),
                file_paths=("src/profiling/aya_ebpf_99hz_sampler.rs",),
            ),
            EngineeringArtifact(
                artifact_id="TR-204",
                source=ArtifactSource.TESTRAIL,
                title="Test Rope Buffer Concurrent Mutation",
                description="Verifies CRDT and rope buffer consistency across multi-threaded edits.",
                target_symbols=("CodeBufferEntity",),
                file_paths=("src/editor/rope_buffer.rs",),
            ),
            EngineeringArtifact(
                artifact_id="XRAY-55",
                source=ArtifactSource.XRAY,
                title="Flame Graph Hotspot Navigation Invariant",
                description="Validates that clicking flame graph node navigates to CST line.",
                target_symbols=("GpuiDiffFlameGraphView", "select_node_at"),
                file_paths=("src/profiling/gpui_diff_flamegraph_view.rs",),
            ),
            EngineeringArtifact(
                artifact_id="commit-7b8a1c",
                source=ArtifactSource.GIT_COMMIT,
                title="perf: eliminate rope reallocation on slice delete",
                description="Uses Cow slice chunks to achieve zero copy.",
                target_symbols=("CodeBufferEntity",),
                file_paths=("src/editor/rope_buffer.rs",),
            ),
        ]

        for a in sample_artifacts:
            self.register_artifact(a)

    def register_artifact(self, artifact: EngineeringArtifact) -> None:
        """Registers an artifact and builds inverted symbol/file indexes."""
        self._artifacts[artifact.artifact_id] = artifact
        self._graph_edges.setdefault(artifact.artifact_id, set())

        for sym in artifact.target_symbols:
            if sym not in self._symbol_to_artifacts:
                self._symbol_to_artifacts[sym] = set()
            self._symbol_to_artifacts[sym].add(artifact.artifact_id)

        for fp in artifact.file_paths:
            if fp not in self._file_to_artifacts:
                self._file_to_artifacts[fp] = set()
            self._file_to_artifacts[fp].add(artifact.artifact_id)

    def add_link(self, from_id: ArtifactId, to_id: ArtifactId) -> None:
        """Adds an explicit dependency or traceability link between two artifacts."""
        self._graph_edges.setdefault(from_id, set()).add(to_id)
        self._graph_edges.setdefault(to_id, set()).add(from_id)

    async def compute_blast_radius(
        self,
        target_symbol_or_file: str,
        max_depth: int = 3,
    ) -> BlastRadiusReport:
        """Asynchronously computes transitive blast-radius reachability and risk score."""
        return await asyncio.to_thread(self._compute_blast_radius_sync, target_symbol_or_file, max_depth)

    def _compute_blast_radius_sync(self, target: str, max_depth: int) -> BlastRadiusReport:
        impacted_artifacts: set[ArtifactId] = set()

        # Seed initial artifacts from symbol or file path
        if target in self._symbol_to_artifacts:
            impacted_artifacts.update(self._symbol_to_artifacts[target])
        if target in self._file_to_artifacts:
            impacted_artifacts.update(self._file_to_artifacts[target])
        if target in self._artifacts:
            impacted_artifacts.add(target)

        # Transitive graph traversal
        visited = set(impacted_artifacts)
        frontier = list(impacted_artifacts)
        current_depth = 1

        while frontier and current_depth < max_depth:
            next_frontier = []
            for art_id in frontier:
                neighbors = self._graph_edges.get(art_id, set())
                for nbr in neighbors:
                    if nbr not in visited:
                        visited.add(nbr)
                        impacted_artifacts.add(nbr)
                        next_frontier.append(nbr)
            frontier = next_frontier
            current_depth += 1

        # Classify impacted artifacts
        impacted_symbols: set[str] = set()
        impacted_files: set[str] = set()
        jiras: list[ArtifactId] = []
        linears: list[ArtifactId] = []
        testrails: list[ArtifactId] = []
        xrays: list[ArtifactId] = []

        for aid in impacted_artifacts:
            art = self._artifacts.get(aid)
            if not art:
                continue
            impacted_symbols.update(art.target_symbols)
            impacted_files.update(art.file_paths)

            if art.source == ArtifactSource.JIRA:
                jiras.append(aid)
            elif art.source == ArtifactSource.LINEAR:
                linears.append(aid)
            elif art.source == ArtifactSource.TESTRAIL:
                testrails.append(aid)
            elif art.source == ArtifactSource.XRAY:
                xrays.append(aid)

        total_tests = len(testrails) + len(xrays)
        fanout = len(impacted_artifacts)

        # Risk scoring: high fanout + low test coverage = high risk
        risk = min(1.0, (fanout / max(1.0, float(self.risk_fanout_threshold))) * (1.0 / max(1.0, float(total_tests))))
        untested_critical = max(0, fanout - (total_tests * 2))

        return BlastRadiusReport(
            root_artifact_id=target,
            impacted_symbols=tuple(sorted(impacted_symbols)),
            impacted_files=tuple(sorted(impacted_files)),
            linked_jira_tickets=tuple(sorted(jiras)),
            linked_linear_issues=tuple(sorted(linears)),
            affected_testrail_tests=tuple(sorted(testrails)),
            affected_xray_tests=tuple(sorted(xrays)),
            blast_radius_depth=current_depth,
            fan_out_count=fanout,
            risk_score=risk,
            untested_critical_paths=untested_critical,
        )
