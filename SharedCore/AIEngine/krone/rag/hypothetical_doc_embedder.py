"""
KroneForge v2.0 - Hypothetical Document Embeddings (HyDE) Zero-Shot Generator
Feature Reference: Feature 105 (Hypothetical Document Embeddings (HyDE) Zero-Shot Generator)

Generates hypothetical answer documents for ambiguous queries to dramatically
improve semantic vector retrieval alignment across dense codebase indexes.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("krone.rag.hyde")


@dataclass
class HypotheticalDoc:
    doc_id: str
    content: str
    strategy: str


@dataclass
class HydeRetrievalResult:
    query: str
    hypotheses: List[HypotheticalDoc]
    retrieved_items: List[Dict[str, Any]]
    duration_ms: float


class HypotheticalDocumentEmbedder:
    """
    Coordinates HyDE retrieval: generates prospective answer documents,
    computes average ensemble embeddings, and searches vector indices.
    """

    def __init__(
        self,
        llm_generator_fn: Optional[Callable[[str], Any]] = None,
        num_hypotheses: int = 2,
    ) -> None:
        self.llm_generator_fn = llm_generator_fn
        self.num_hypotheses = num_hypotheses
        self._lock = asyncio.Lock()

    async def _call_llm(self, prompt: str) -> str:
        if self.llm_generator_fn:
            try:
                if asyncio.iscoroutinefunction(self.llm_generator_fn):
                    res = await self.llm_generator_fn(prompt)
                else:
                    res = await asyncio.to_thread(self.llm_generator_fn, prompt)
                return str(res).strip()
            except Exception as e:
                logger.error("LLM generator failed for HyDE: %s", e)
        return ""

    async def generate_hypothetical_documents(self, query: str) -> List[HypotheticalDoc]:
        """Generates domain-specific prospective answer documents."""
        docs: List[HypotheticalDoc] = []

        prompts = [
            f"Write a technical documentation section answering: '{query}'\nInclude code signatures, algorithms, and key implementation concepts.",
            f"Write a concrete production code implementation or unit test demonstrating: '{query}'\nInclude function names, error handling, and types.",
        ]

        tasks = [self._call_llm(p) for p in prompts[:self.num_hypotheses]]
        generated = await asyncio.gather(*tasks)

        for idx, text in enumerate(generated):
            if text:
                docs.append(
                    HypotheticalDoc(
                        doc_id=f"hyde_{uuid.uuid4().hex[:8]}",
                        content=text,
                        strategy=f"strategy_{idx + 1}",
                    )
                )

        # Fallback zero-shot synthesis if LLM returned empty
        if not docs:
            fallback_text = (
                f"# Implementation: {query}\n\n"
                f"Detailed architectural blueprint and source implementation resolving {query}. "
                "Defines structured types, zero-copy memory buffers, asynchronous event loops, and error boundaries."
            )
            docs.append(
                HypotheticalDoc(
                    doc_id=f"hyde_fallback_{uuid.uuid4().hex[:8]}",
                    content=fallback_text,
                    strategy="zero_shot_template",
                )
            )

        return docs

    async def retrieve(
        self,
        query: str,
        embedding_fn: Callable[[str], List[float]],
        vector_search_fn: Callable[[List[float], int], List[Dict[str, Any]]],
        top_k: int = 5,
    ) -> HydeRetrievalResult:
        """
        Executes complete HyDE workflow:
        1. Synthesizes hypothetical documents.
        2. Computes and ensembles hypothetical document embeddings.
        3. Retrieves nearest neighbors from the vector store.
        """
        start_time = time.time()
        hypotheses = await self.generate_hypothetical_documents(query)

        # Compute embeddings for all hypothetical documents
        embed_tasks = [asyncio.to_thread(embedding_fn, h.content) for h in hypotheses]
        embeddings: List[List[float]] = await asyncio.gather(*embed_tasks)

        # Mean ensemble of vectors
        dim = len(embeddings[0])
        ensemble_vec = [0.0] * dim
        for emb in embeddings:
            for i in range(dim):
                ensemble_vec[i] += emb[i] / len(embeddings)

        # Execute vector search with the ensemble hypothetical embedding
        retrieved = await asyncio.to_thread(vector_search_fn, ensemble_vec, top_k)
        duration_ms = (time.time() - start_time) * 1000.0

        logger.info("HyDE retrieval completed in %.1fms with %d hypotheses", duration_ms, len(hypotheses))
        return HydeRetrievalResult(
            query=query,
            hypotheses=hypotheses,
            retrieved_items=retrieved,
            duration_ms=duration_ms,
        )
