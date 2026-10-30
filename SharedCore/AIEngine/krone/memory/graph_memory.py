"""
Semantic Knowledge Graph and Relational Code Memory.
Feature 35: High-performance in-memory and persistent graph database for
tracking code entities, architectural relationships, dependencies, and vector similarity.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.memory.graph_memory")


@dataclass
class CodeEntity:
    id: str
    name: str
    kind: str  # function, class, module, file, struct, interface, bug, decision, doc
    file_path: str = ""
    line_start: int = 0
    line_end: int = 0
    docstring: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CodeEntity:
        return cls(**data)


@dataclass
class CodeRelationship:
    source_id: str
    target_id: str
    relation: str  # calls, imports, inherits, overrides, tests, implements, depends_on, modifies, deprecates
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CodeRelationship:
        return cls(**data)


class SemanticGraphMemory:
    """
    Thread-safe semantic graph memory for codebases.
    Stores entities, edges, indexes embeddings, and executes subgraph traversals
    for context window packaging and architectural reasoning.
    """

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self.storage_path = storage_path
        self._entities: Dict[str, CodeEntity] = {}
        # Adjacency lists: source_id -> list of CodeRelationship
        self._out_edges: Dict[str, List[CodeRelationship]] = {}
        # Inverted adjacency lists: target_id -> list of CodeRelationship
        self._in_edges: Dict[str, List[CodeRelationship]] = {}
        self._lock = asyncio.Lock()

    async def add_entity(self, entity: CodeEntity) -> None:
        """Adds or updates an entity in the graph."""
        async with self._lock:
            entity.updated_at = time.time()
            self._entities[entity.id] = entity
            if entity.id not in self._out_edges:
                self._out_edges[entity.id] = []
            if entity.id not in self._in_edges:
                self._in_edges[entity.id] = []

    async def get_entity(self, entity_id: str) -> Optional[CodeEntity]:
        """Retrieves an entity by ID."""
        async with self._lock:
            return self._entities.get(entity_id)

    async def remove_entity(self, entity_id: str) -> bool:
        """Removes an entity and all its attached relationships."""
        async with self._lock:
            if entity_id not in self._entities:
                return False

            del self._entities[entity_id]

            # Remove outbound edges
            out_rel = self._out_edges.pop(entity_id, [])
            for rel in out_rel:
                if rel.target_id in self._in_edges:
                    self._in_edges[rel.target_id] = [
                        e for e in self._in_edges[rel.target_id] if e.source_id != entity_id
                    ]

            # Remove inbound edges
            in_rel = self._in_edges.pop(entity_id, [])
            for rel in in_rel:
                if rel.source_id in self._out_edges:
                    self._out_edges[rel.source_id] = [
                        e for e in self._out_edges[rel.source_id] if e.target_id != entity_id
                    ]

            return True

    async def add_relationship(self, relationship: CodeRelationship) -> None:
        """Adds a directed relationship between two entities."""
        async with self._lock:
            src = relationship.source_id
            tgt = relationship.target_id

            # Ensure placeholder nodes exist if unknown
            if src not in self._entities:
                self._entities[src] = CodeEntity(id=src, name=src, kind="unknown")
                self._out_edges[src] = []
                self._in_edges[src] = []
            if tgt not in self._entities:
                self._entities[tgt] = CodeEntity(id=tgt, name=tgt, kind="unknown")
                self._out_edges[tgt] = []
                self._in_edges[tgt] = []

            # Deduplicate edge
            self._out_edges[src] = [
                e for e in self._out_edges[src]
                if not (e.target_id == tgt and e.relation == relationship.relation)
            ]
            self._in_edges[tgt] = [
                e for e in self._in_edges[tgt]
                if not (e.source_id == src and e.relation == relationship.relation)
            ]

            self._out_edges[src].append(relationship)
            self._in_edges[tgt].append(relationship)

    async def get_neighbors(
        self,
        node_id: str,
        direction: str = "both",
        relation_type: Optional[str] = None,
    ) -> List[CodeEntity]:
        """Returns neighbor entities based on direction ('out', 'in', or 'both')."""
        async with self._lock:
            result_ids: Set[str] = set()

            if direction in ("out", "both"):
                for rel in self._out_edges.get(node_id, []):
                    if relation_type is None or rel.relation == relation_type:
                        result_ids.add(rel.target_id)

            if direction in ("in", "both"):
                for rel in self._in_edges.get(node_id, []):
                    if relation_type is None or rel.relation == relation_type:
                        result_ids.add(rel.source_id)

            return [self._entities[nid] for nid in result_ids if nid in self._entities]

    async def get_subgraph(
        self,
        start_ids: List[str],
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """
        Extracts a localized k-hop neighborhood around seed entities.
        Ideal for compacting graph context into LLM prompts.
        """
        async with self._lock:
            visited_nodes: Set[str] = set()
            subgraph_edges: List[Dict[str, Any]] = []

            queue: deque[Tuple[str, int]] = deque([(sid, 0) for sid in start_ids if sid in self._entities])

            while queue:
                current_id, depth = queue.popleft()
                if current_id in visited_nodes:
                    continue
                visited_nodes.add(current_id)

                if depth >= max_hops:
                    continue

                for edge in self._out_edges.get(current_id, []):
                    subgraph_edges.append(edge.to_dict())
                    if edge.target_id not in visited_nodes:
                        queue.append((edge.target_id, depth + 1))

                for edge in self._in_edges.get(current_id, []):
                    subgraph_edges.append(edge.to_dict())
                    if edge.source_id not in visited_nodes:
                        queue.append((edge.source_id, depth + 1))

            subgraph_nodes = [
                self._entities[nid].to_dict()
                for nid in visited_nodes
                if nid in self._entities
            ]

            return {
                "nodes": subgraph_nodes,
                "edges": subgraph_edges,
                "total_nodes": len(subgraph_nodes),
                "total_edges": len(subgraph_edges),
            }

    async def shortest_path(self, source_id: str, target_id: str) -> Optional[List[str]]:
        """Computes unweighted shortest path via BFS between two entities."""
        async with self._lock:
            if source_id not in self._entities or target_id not in self._entities:
                return None

            if source_id == target_id:
                return [source_id]

            queue: deque[Tuple[str, List[str]]] = deque([(source_id, [source_id])])
            visited: Set[str] = {source_id}

            while queue:
                curr_node, path = queue.popleft()

                for edge in self._out_edges.get(curr_node, []):
                    nxt = edge.target_id
                    if nxt == target_id:
                        return path + [nxt]
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, path + [nxt]))

            return None

    async def find_dependency_cycles(self) -> List[List[str]]:
        """Detects circular dependency cycles using Tarjan-style DFS traversal."""
        async with self._lock:
            visited: Set[str] = set()
            on_stack: Set[str] = set()
            cycles: List[List[str]] = []
            stack: List[str] = []

            def dfs(node: str) -> None:
                visited.add(node)
                on_stack.add(node)
                stack.append(node)

                for edge in self._out_edges.get(node, []):
                    tgt = edge.target_id
                    if tgt not in visited:
                        dfs(tgt)
                    elif tgt in on_stack:
                        # Cycle found: extract cycle slice from stack
                        idx = stack.index(tgt)
                        cycle = stack[idx:] + [tgt]
                        cycles.append(cycle)

                stack.pop()
                on_stack.remove(node)

            for node_id in list(self._entities.keys()):
                if node_id not in visited:
                    dfs(node_id)

            return cycles

    async def semantic_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        entity_kind: Optional[str] = None,
    ) -> List[Tuple[CodeEntity, float]]:
        """Finds entities most semantically similar to query embedding via cosine similarity."""
        async with self._lock:
            if not query_embedding:
                return []

            q_norm = math.sqrt(sum(x * x for x in query_embedding))
            if q_norm == 0.0:
                return []

            results: List[Tuple[CodeEntity, float]] = []

            for entity in self._entities.values():
                if entity_kind and entity.kind != entity_kind:
                    continue
                if not entity.embedding or len(entity.embedding) != len(query_embedding):
                    continue

                dot = sum(a * b for a, b in zip(query_embedding, entity.embedding))
                e_norm = math.sqrt(sum(x * x for x in entity.embedding))
                if e_norm == 0.0:
                    continue

                sim = dot / (q_norm * e_norm)
                results.append((entity, sim))

            results.sort(key=lambda x: x[1], reverse=True)
            return results[:top_k]

    async def save_to_disk(self, target_path: Optional[Path] = None) -> None:
        """Persists knowledge graph to disk using atomic temporary swap."""
        path = target_path or self.storage_path
        if not path:
            raise ValueError("No storage path specified for SemanticGraphMemory.")

        async with self._lock:
            data = {
                "version": "2.0.0",
                "entities": [e.to_dict() for e in self._entities.values()],
                "relationships": [
                    rel.to_dict()
                    for edge_list in self._out_edges.values()
                    for rel in edge_list
                ],
            }

            path.parent.mkdir(parents=True, exist_ok=True)
            temp_file = path.with_suffix(".tmp")

            def _write() -> None:
                with open(temp_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
                if temp_file.exists():
                    os.replace(temp_file, path)

            await asyncio.to_thread(_write)
            logger.info("SemanticGraphMemory persisted %d nodes and %d edges to %s",
                        len(data["entities"]), len(data["relationships"]), path)

    async def load_from_disk(self, target_path: Optional[Path] = None) -> None:
        """Loads knowledge graph from disk."""
        path = target_path or self.storage_path
        if not path or not path.exists():
            return

        async with self._lock:
            def _read() -> Dict[str, Any]:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)

            data = await asyncio.to_thread(_read)
            self._entities.clear()
            self._out_edges.clear()
            self._in_edges.clear()

            for edata in data.get("entities", []):
                ent = CodeEntity.from_dict(edata)
                self._entities[ent.id] = ent
                self._out_edges[ent.id] = []
                self._in_edges[ent.id] = []

            for rdata in data.get("relationships", []):
                rel = CodeRelationship.from_dict(rdata)
                src = rel.source_id
                tgt = rel.target_id
                if src not in self._out_edges:
                    self._out_edges[src] = []
                if tgt not in self._in_edges:
                    self._in_edges[tgt] = []
                self._out_edges[src].append(rel)
                self._in_edges[tgt].append(rel)

            logger.info("SemanticGraphMemory loaded %d nodes from %s", len(self._entities), path)
