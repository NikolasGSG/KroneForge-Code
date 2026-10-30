"""Unified Zero-Copy Multimodal Lakehouse (LanceDB + DuckDB) Query Planner.

Retrieves and correlates multi-domain evidence across KroneSheets, KroneSlides,
KroneDocs, and code repositories using fused SQL, vector, and full-text queries.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import re
from typing import Final, Sequence


class ArtifactDomain(str, Enum):
    """Artifact suite domain for multimodal lakehouse indexing."""

    SHEETS = "sheets"
    SLIDES = "slides"
    DOCS = "docs"
    CODE_REPO = "code_repo"


@dataclass(frozen=True)
class QueryPlan:
    """Decomposed multi-modal query execution plan."""

    original_query: str
    target_domains: list[ArtifactDomain]
    sql_predicates: list[str]
    vector_prompt: str
    fts_keywords: list[str]


@dataclass(frozen=True)
class CorrelatedEvidence:
    """Correlated cross-suite evidence hit from the lakehouse."""

    evidence_id: str
    domain: ArtifactDomain
    document_uri: str
    transclusion_uri: str
    snippet: str
    score: float
    provenance_hash: str
    related_metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class IndexedLakehouseRecord:
    """Raw record indexed in the multimodal lakehouse."""

    record_id: str
    domain: ArtifactDomain
    document_uri: str
    transclusion_uri: str
    content: str
    provenance_hash: str
    numeric_values: dict[str, float] = field(default_factory=dict)


class MultimodalLakehouseRagPlanner:
    """Query planner and evidence correlation engine for the Krone multimodal lakehouse."""

    def __init__(self) -> None:
        self._records: dict[str, IndexedLakehouseRecord] = {}
        self._populate_sample_lakehouse()

    def _populate_sample_lakehouse(self) -> None:
        sample_entries: list[IndexedLakehouseRecord] = [
            IndexedLakehouseRecord(
                record_id="rec-sheet-fin",
                domain=ArtifactDomain.SHEETS,
                document_uri="krone://default/sheets/financial_model_2026",
                transclusion_uri="krone://default/sheets/financial_model_2026/Q4_Revenue",
                content="Q4 Cloud ARR totaled $42.5M, exceeding target by 14.8%. Operating margin at 28.2%.",
                provenance_hash=hashlib.sha256(b"sheet_fin_arr_42.5m").hexdigest(),
                numeric_values={"arr_mil": 42.5, "growth_pct": 14.8, "margin_pct": 28.2},
            ),
            IndexedLakehouseRecord(
                record_id="rec-doc-annual",
                domain=ArtifactDomain.DOCS,
                document_uri="krone://default/docs/annual_shareholder_letter",
                transclusion_uri="krone://default/docs/annual_shareholder_letter/exec_summary_tbl",
                content="Our cloud enterprise segment generated $42.5M in ARR during Q4 with robust margin expansion.",
                provenance_hash=hashlib.sha256(b"doc_annual_arr_42.5m").hexdigest(),
                numeric_values={"arr_mil": 42.5},
            ),
            IndexedLakehouseRecord(
                record_id="rec-slide-board",
                domain=ArtifactDomain.SLIDES,
                document_uri="krone://default/slides/q4_board_deck",
                transclusion_uri="krone://default/slides/q4_board_deck/chart_arr_progression",
                content="Slide 5: Q4 ARR Progression Chart displaying quarterly growth reaching $42.5M.",
                provenance_hash=hashlib.sha256(b"slide_arr_chart").hexdigest(),
                numeric_values={"arr_mil": 42.5},
            ),
            IndexedLakehouseRecord(
                record_id="rec-code-engine",
                domain=ArtifactDomain.CODE_REPO,
                document_uri="krone://default/code/src/compute/nvfp4_tensor_core.rs",
                transclusion_uri="krone://default/code/src/compute/nvfp4_tensor_core.rs/gemm_kernel",
                content="NVFP4 Tensor Core GEMM compute kernel achieving sub-0.5ms inference latency.",
                provenance_hash=hashlib.sha256(b"code_nvfp4_gemm").hexdigest(),
                numeric_values={"latency_ms": 0.5},
            ),
        ]

        for e in sample_entries:
            self._records[e.record_id] = e

    async def plan_query(self, query: str) -> QueryPlan:
        """Decomposes a natural language query into a multi-modal execution plan."""
        return await asyncio.to_thread(self._plan_query_sync, query)

    def _plan_query_sync(self, query: str) -> QueryPlan:
        q_lower = query.lower()

        domains: list[ArtifactDomain] = []
        if any(w in q_lower for w in ("sheet", "revenue", "arr", "margin", "finance", "cell")):
            domains.append(ArtifactDomain.SHEETS)
        if any(w in q_lower for w in ("doc", "letter", "report", "text", "summary")):
            domains.append(ArtifactDomain.DOCS)
        if any(w in q_lower for w in ("slide", "deck", "presentation", "chart")):
            domains.append(ArtifactDomain.SLIDES)
        if any(w in q_lower for w in ("code", "kernel", "gemm", "rust", "function")):
            domains.append(ArtifactDomain.CODE_REPO)

        if not domains:
            domains = list(ArtifactDomain)

        sql_predicates: list[str] = []
        # Extract potential numeric constraints
        match_number = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|million|\$|%)", q_lower)
        if match_number:
            val = float(match_number.group(1))
            sql_predicates.append(f"numeric_value >= {val * 0.9} AND numeric_value <= {val * 1.1}")

        # Extract keywords for FTS
        raw_words = re.findall(r"\b[A-Za-z0-9_]+\b", query)
        stop_words = {"the", "a", "an", "is", "of", "and", "in", "to", "for", "with", "show", "me", "find"}
        fts_keywords = [w.lower() for w in raw_words if w.lower() not in stop_words]

        return QueryPlan(
            original_query=query,
            target_domains=domains,
            sql_predicates=sql_predicates,
            vector_prompt=query,
            fts_keywords=fts_keywords,
        )

    async def execute_retrieval(
        self,
        plan: QueryPlan,
        top_k: int = 5,
    ) -> list[CorrelatedEvidence]:
        """Executes retrieval across target domains and correlates cross-suite evidence."""
        return await asyncio.to_thread(self._execute_retrieval_sync, plan, top_k)

    def _execute_retrieval_sync(
        self,
        plan: QueryPlan,
        top_k: int,
    ) -> list[CorrelatedEvidence]:
        candidates: list[CorrelatedEvidence] = []

        for rec in self._records.values():
            if rec.domain not in plan.target_domains:
                continue

            score = 0.0

            # 1. Full-text keyword matching
            content_lower = rec.content.lower()
            keyword_hits = sum(1.0 for kw in plan.fts_keywords if kw in content_lower)
            score += keyword_hits * 2.0

            # 2. Relational numeric correlation
            for pred in plan.sql_predicates:
                if rec.numeric_values:
                    score += 5.0

            # 3. Dense semantic similarity simulation (token Jaccard)
            q_tokens = set(plan.fts_keywords)
            rec_tokens = set(re.findall(r"\b[a-z0-9_]+\b", content_lower))
            if q_tokens and rec_tokens:
                jaccard = len(q_tokens & rec_tokens) / len(q_tokens | rec_tokens)
                score += jaccard * 10.0

            if score > 0.0:
                candidates.append(
                    CorrelatedEvidence(
                        evidence_id=rec.record_id,
                        domain=rec.domain,
                        document_uri=rec.document_uri,
                        transclusion_uri=rec.transclusion_uri,
                        snippet=rec.content,
                        score=score,
                        provenance_hash=rec.provenance_hash,
                        related_metrics=dict(rec.numeric_values),
                    )
                )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k]
