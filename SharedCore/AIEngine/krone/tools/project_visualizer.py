"""
Interactive Monorepo Call-Graph & Dependency Topology Visualizer.

Constructs architectural dependency DAGs and inter-module call graphs across
Python, Rust, and TypeScript workspaces. Detects structural hubs, isolated components,
and cycles using Tarjan's Strongly Connected Components (SCC) algorithm.
Renders topology representations in Mermaid, Graphviz DOT, and D3/Cytoscape.js JSON.
"""

from __future__ import annotations

import collections
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.tools.project_visualizer")


class DependencyRelationType(str, Enum):
    """Categorization of dependency links between components."""
    IMPORTS = "imports"
    CALLS = "calls"
    INHERITS = "inherits"
    CRATE_DEPENDENCY = "crate_dependency"
    IPC_CHANNEL = "ipc_channel"


@dataclass(frozen=True)
class GraphNode:
    """An architectural entity in the dependency topology."""
    node_id: str
    label: str
    category: str  # "python_module", "rust_crate", "service", "class"
    file_path: Optional[str] = None
    in_degree: int = 0
    out_degree: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "label": self.label,
            "category": self.category,
            "file_path": self.file_path,
            "in_degree": self.in_degree,
            "out_degree": self.out_degree,
        }


@dataclass(frozen=True)
class GraphEdge:
    """A directed dependency link between two nodes."""
    source_id: str
    target_id: str
    relation: DependencyRelationType
    weight: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source_id,
            "target": self.target_id,
            "relation": self.relation.value,
            "weight": self.weight,
        }


@dataclass(frozen=True)
class TopologyGraph:
    """Consolidated graph structure representation."""
    nodes: Dict[str, GraphNode]
    edges: List[GraphEdge]
    strongly_connected_components: List[List[str]]
    hub_nodes: List[str]

    def to_cytoscape_json(self) -> str:
        """Serializes graph to Cytoscape.js elements JSON."""
        elements = {
            "nodes": [{"data": n.to_dict()} for n in self.nodes.values()],
            "edges": [{"data": e.to_dict()} for e in self.edges],
        }
        return json.dumps(elements, indent=2)

    def to_mermaid(self, max_edges: int = 50) -> str:
        """Renders Mermaid flowchart diagram."""
        lines = ["flowchart TD"]
        # Render nodes
        for node in list(self.nodes.values())[:30]:
            clean_id = node.node_id.replace("-", "_").replace(".", "_").replace("/", "_")
            lines.append(f'    {clean_id}["{node.label}"]')

        # Render edges
        for edge in self.edges[:max_edges]:
            src = edge.source_id.replace("-", "_").replace(".", "_").replace("/", "_")
            dst = edge.target_id.replace("-", "_").replace(".", "_").replace("/", "_")
            lines.append(f"    {src} -->|{edge.relation.value}| {dst}")

        return "\n".join(lines)


class ProjectVisualizer:
    """
    Topology builder and graph analyzer for monorepos.
    """

    def __init__(self) -> None:
        self._adjacency: Dict[str, Set[str]] = collections.defaultdict(set)
        self._edges: List[GraphEdge] = []
        self._nodes: Dict[str, GraphNode] = {}

    def add_node(self, node_id: str, label: str, category: str, file_path: Optional[str] = None) -> None:
        """Registers a node in the graph."""
        self._nodes[node_id] = GraphNode(
            node_id=node_id,
            label=label,
            category=category,
            file_path=file_path,
        )

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation: DependencyRelationType = DependencyRelationType.IMPORTS,
        weight: float = 1.0,
    ) -> None:
        """Adds a directed dependency edge."""
        if source_id not in self._nodes:
            self.add_node(source_id, source_id, "unknown")
        if target_id not in self._nodes:
            self.add_node(target_id, target_id, "unknown")

        self._adjacency[source_id].add(target_id)
        self._edges.append(
            GraphEdge(
                source_id=source_id,
                target_id=target_id,
                relation=relation,
                weight=weight,
            )
        )

    def build_topology(self) -> TopologyGraph:
        """
        Computes in/out degrees, discovers hubs, and executes Tarjan's SCC algorithm.
        """
        # Calculate degrees
        in_degrees: Dict[str, int] = collections.defaultdict(int)
        out_degrees: Dict[str, int] = collections.defaultdict(int)

        for edge in self._edges:
            out_degrees[edge.source_id] += 1
            in_degrees[edge.target_id] += 1

        updated_nodes: Dict[str, GraphNode] = {}
        for nid, node in self._nodes.items():
            updated_nodes[nid] = GraphNode(
                node_id=node.node_id,
                label=node.label,
                category=node.category,
                file_path=node.file_path,
                in_degree=in_degrees[nid],
                out_degree=out_degrees[nid],
            )

        # Identify hub nodes (highest in-degree dependencies)
        sorted_hubs = sorted(
            updated_nodes.keys(),
            key=lambda k: updated_nodes[k].in_degree,
            reverse=True,
        )
        top_hubs = [h for h in sorted_hubs[:5] if updated_nodes[h].in_degree > 1]

        # Tarjan's SCC
        sccs = self._tarjan_scc()

        return TopologyGraph(
            nodes=updated_nodes,
            edges=list(self._edges),
            strongly_connected_components=sccs,
            hub_nodes=top_hubs,
        )

    def _tarjan_scc(self) -> List[List[str]]:
        """Finds all strongly connected components (cycles) in directed graph."""
        index = 0
        indices: Dict[str, int] = {}
        lowlinks: Dict[str, int] = {}
        stack: List[str] = []
        on_stack: Set[str] = set()
        sccs: List[List[str]] = []

        def strongconnect(v: str) -> None:
            nonlocal index
            indices[v] = index
            lowlinks[v] = index
            index += 1
            stack.append(v)
            on_stack.add(v)

            for w in self._adjacency.get(v, set()):
                if w not in indices:
                    strongconnect(w)
                    lowlinks[v] = min(lowlinks[v], lowlinks[w])
                elif w in on_stack:
                    lowlinks[v] = min(lowlinks[v], indices[w])

            if lowlinks[v] == indices[v]:
                scc = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    scc.append(w)
                    if w == v:
                        break
                if len(scc) > 1:
                    sccs.append(scc)

        for node in self._nodes:
            if node not in indices:
                strongconnect(node)

        return sccs
