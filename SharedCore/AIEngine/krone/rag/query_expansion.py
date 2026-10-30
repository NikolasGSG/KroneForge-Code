"""
Multi-Perspective Pseudo-Relevance Feedback & Query Expander.

Implements query reformulation for dense-sparse hybrid RAG retrieval:
  1. Rocchio-style Pseudo-Relevance Feedback (PRF) on top-k retrieval candidate terms
  2. Multi-perspective query facet decomposition (architectural, algorithmic, API, error)
  3. Domain synonym & acronym expansion for software engineering concepts
  4. Query term weighting and normalization for BM25+ sparse scoring
"""

from __future__ import annotations

import collections
import logging
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("krone.rag.query_expansion")


class QueryFacet(str, Enum):
    """Semantic perspective for multi-angle query decomposition."""
    CANONICAL = "canonical"
    ARCHITECTURAL = "architectural"
    IMPLEMENTATION_DETAIL = "implementation_detail"
    DIAGNOSTIC_OR_ERROR = "diagnostic_or_error"
    API_CONTRACT = "api_contract"


@dataclass(frozen=True)
class SubQuery:
    """An individual reformulated or decomposed query variant."""
    text: str
    facet: QueryFacet
    weight: float = 1.0


@dataclass(frozen=True)
class ExpandedQuerySet:
    """Consolidated set of expanded queries and weighted terms for hybrid retrieval."""
    original_query: str
    sub_queries: List[SubQuery]
    weighted_sparse_terms: Dict[str, float]
    expansion_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_query": self.original_query,
            "sub_queries": [
                {"text": sq.text, "facet": sq.facet.value, "weight": round(sq.weight, 3)}
                for sq in self.sub_queries
            ],
            "top_sparse_terms": {
                k: round(v, 4)
                for k, v in sorted(self.weighted_sparse_terms.items(), key=lambda x: x[1], reverse=True)[:20]
            },
            "expansion_metadata": self.expansion_metadata,
        }


class QueryExpansionEngine:
    """
    RAG query reformulation and expansion engine.
    
    Transforms short or ambiguous developer queries into comprehensive
    dense multi-queries and calibrated sparse keyword bags.
    """

    # Common domain programming synonyms and acronyms
    DOMAIN_SYNONYMS: Dict[str, List[str]] = {
        "shm": ["shared memory", "ipc", "ring buffer"],
        "numa": ["non-uniform memory access", "memory affinity", "numa node"],
        "llm": ["large language model", "transformer", "neural network"],
        "kv": ["key value cache", "attention cache", "kv cache"],
        "ast": ["abstract syntax tree", "parser", "syntax tree"],
        "rag": ["retrieval augmented generation", "vector search", "bm25"],
        "crdt": ["conflict free replicated data type", "operational transform"],
        "pbft": ["practical byzantine fault tolerance", "consensus protocol"],
        "p2p": ["peer to peer", "gossip protocol", "decentralized"],
        "vram": ["video ram", "gpu memory", "cuda memory"],
        "oom": ["out of memory", "memory exhaustion", "allocation failure"],
        "tls": ["transport layer security", "ssl", "encrypted channel"],
    }

    # Standard English and programming stopwords
    STOPWORDS: Set[str] = {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "could", "did", "do", "does", "doing", "down",
        "during", "each", "few", "for", "from", "further", "had", "has", "have",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
        "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
        "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
        "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
        "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
        "the", "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until", "up",
        "very", "was", "we", "were", "what", "when", "where", "which", "while",
        "who", "whom", "why", "with", "would", "you", "your", "yours", "yourself",
    }

    def __init__(
        self,
        rocchio_alpha: float = 1.0,  # Weight on original query
        rocchio_beta: float = 0.75,  # Weight on relevant feedback docs
        max_expansion_terms: int = 30,
    ) -> None:
        self.rocchio_alpha = float(rocchio_alpha)
        self.rocchio_beta = float(rocchio_beta)
        self.max_expansion_terms = max(5, int(max_expansion_terms))

    def expand_query(
        self,
        query: str,
        pseudo_relevance_docs: Optional[Sequence[str]] = None,
    ) -> ExpandedQuerySet:
        """
        Executes multi-perspective facet decomposition and Rocchio PRF term weighting.
        """
        cleaned_query = query.strip()
        tokens = self._tokenize(cleaned_query)

        # 1. Multi-Perspective Facet Generation
        sub_queries: List[SubQuery] = [
            SubQuery(text=cleaned_query, facet=QueryFacet.CANONICAL, weight=1.0)
        ]

        # Architectural facet
        arch_query = f"{cleaned_query} architecture design data flow"
        sub_queries.append(SubQuery(text=arch_query, facet=QueryFacet.ARCHITECTURAL, weight=0.85))

        # Implementation facet
        impl_query = f"{cleaned_query} implementation function struct class"
        sub_queries.append(SubQuery(text=impl_query, facet=QueryFacet.IMPLEMENTATION_DETAIL, weight=0.85))

        # Diagnostic/Error facet
        diag_query = f"{cleaned_query} error handling edge cases invariants"
        sub_queries.append(SubQuery(text=diag_query, facet=QueryFacet.DIAGNOSTIC_OR_ERROR, weight=0.75))

        # 2. Domain Acronym & Synonym Expansion
        expanded_synonyms: List[str] = []
        for token in tokens:
            lower = token.lower()
            if lower in self.DOMAIN_SYNONYMS:
                syns = self.DOMAIN_SYNONYMS[lower]
                expanded_synonyms.extend(syns)
                sub_queries.append(
                    SubQuery(
                        text=f"{cleaned_query} {' '.join(syns[:2])}",
                        facet=QueryFacet.API_CONTRACT,
                        weight=0.90,
                    )
                )

        # 3. Rocchio-style Term Weighting for Sparse BM25
        # Q_m = alpha * Q_0 + beta * (1 / |D|) * sum(D_i)
        sparse_weights: Dict[str, float] = collections.defaultdict(float)

        # Original query term frequencies
        q_term_counts = collections.Counter(tokens)
        for t, count in q_term_counts.items():
            sparse_weights[t] += self.rocchio_alpha * (1.0 + math.log(count))

        # Synonyms weighting
        for syn_phrase in expanded_synonyms:
            for st in self._tokenize(syn_phrase):
                sparse_weights[st] += 0.5 * self.rocchio_alpha

        # Incorporate Pseudo-Relevance Feedback docs if provided
        prf_used = False
        if pseudo_relevance_docs:
            prf_used = True
            doc_count = len(pseudo_relevance_docs)
            for doc in pseudo_relevance_docs:
                doc_tokens = self._tokenize(doc)
                doc_counts = collections.Counter(doc_tokens)
                for t, count in doc_counts.items():
                    # TF-like weight contribution
                    term_score = 1.0 + math.log(count)
                    sparse_weights[t] += (self.rocchio_beta / doc_count) * term_score

        # Prune down to top terms
        sorted_terms = sorted(sparse_weights.items(), key=lambda x: x[1], reverse=True)
        final_sparse_terms = dict(sorted_terms[:self.max_expansion_terms])

        metadata = {
            "num_tokens_original": len(tokens),
            "num_sub_queries": len(sub_queries),
            "synonyms_added_count": len(expanded_synonyms),
            "prf_feedback_applied": prf_used,
            "feedback_doc_count": len(pseudo_relevance_docs) if pseudo_relevance_docs else 0,
        }

        return ExpandedQuerySet(
            original_query=cleaned_query,
            sub_queries=sub_queries,
            weighted_sparse_terms=final_sparse_terms,
            expansion_metadata=metadata,
        )

    def _tokenize(self, text: str) -> List[str]:
        """Splits text into alphanumeric code and English tokens, removing stopwords."""
        words = re.findall(r"[A-Za-z0-9_]+", text.lower())
        return [w for w in words if len(w) > 1 and w not in self.STOPWORDS]
