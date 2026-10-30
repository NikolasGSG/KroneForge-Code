"""
KroneForge v2.0 - Automated Circular Dependency Graph Decoupler
Feature Reference: Feature 119 (Automated Circular Dependency Graph Decoupler)

Detects cyclic import graphs using Tarjan's Strongly Connected Components (SCC)
and generates automated decoupling refactoring plans (Interface extraction, TYPE_CHECKING guards).
"""

from __future__ import annotations

import ast
import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.architect.circular_breaker")


class DecoupleStrategy(str, Enum):
    EXTRACT_SHARED_MODULE = "extract_shared_module"
    LAZY_LOCAL_IMPORT = "lazy_local_import"
    TYPE_CHECKING_GUARD = "type_checking_guard"
    DEPENDENCY_INVERSION = "dependency_inversion"


@dataclass
class DecouplingProposal:
    cycle: List[str]
    strategy: DecoupleStrategy
    description: str
    target_file_to_modify: str
    recommended_patch: str


@dataclass
class CircularDependencyReport:
    total_cycles_detected: int
    cycles: List[List[str]]
    proposals: List[DecouplingProposal] = field(default_factory=list)


class CircularDependencyBreaker:
    """
    Constructs module dependency DAGs, identifies cyclic dependency components,
    and synthesizes non-breaking decoupling architectures.
    """

    def __init__(self, workspace_root: Optional[str | Path] = None) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()

    def build_import_graph(self, file_paths: List[Path]) -> Dict[str, Set[str]]:
        """Parses Python import statements and builds directed adjacency list."""
        graph: Dict[str, Set[str]] = {}

        for p in file_paths:
            mod_name = p.stem
            graph.setdefault(mod_name, set())

            try:
                code = p.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(code, filename=str(p))

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            graph[mod_name].add(alias.name.split(".")[0])
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        graph[mod_name].add(node.module.split(".")[0])
            except Exception:
                pass

        # Filter out external non-workspace packages
        known_mods = set(graph.keys())
        for m in graph:
            graph[m] = graph[m].intersection(known_mods)

        return graph

    def find_cycles_tarjan(self, graph: Dict[str, Set[str]]) -> List[List[str]]:
        """Finds all strongly connected components with length > 1 using Tarjan's algorithm."""
        index = 0
        indices: Dict[str, int] = {}
        lowlink: Dict[str, int] = {}
        on_stack: Set[str] = set()
        stack: List[str] = []
        cycles: List[List[str]] = []

        def _strongconnect(node: str) -> None:
            nonlocal index
            indices[node] = index
            lowlink[node] = index
            index += 1
            stack.append(node)
            on_stack.add(node)

            for neighbor in graph.get(node, set()):
                if neighbor not in indices:
                    _strongconnect(neighbor)
                    lowlink[node] = min(lowlink[node], lowlink[neighbor])
                elif neighbor in on_stack:
                    lowlink[node] = min(lowlink[node], indices[neighbor])

            if lowlink[node] == indices[node]:
                scc = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    scc.append(w)
                    if w == node:
                        break
                if len(scc) > 1:
                    cycles.append(scc)

        for n in graph:
            if n not in indices:
                _strongconnect(n)

        return cycles

    async def analyze_and_decouple(self, target_directory: Optional[str | Path] = None) -> CircularDependencyReport:
        """Scans workspace directory, locates cycles, and formulates decoupling proposals."""
        root = Path(target_directory or self.workspace_root).resolve()

        def _analyze() -> CircularDependencyReport:
            py_files = [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]
            graph = self.build_import_graph(py_files)
            cycles = self.find_cycles_tarjan(graph)

            proposals: List[DecouplingProposal] = []
            for cycle in cycles:
                lead_mod = cycle[0]
                cycle_str = " -> ".join(cycle) + f" -> {lead_mod}"

                # Proposal 1: TYPE_CHECKING Guard
                proposals.append(
                    DecouplingProposal(
                        cycle=cycle,
                        strategy=DecoupleStrategy.TYPE_CHECKING_GUARD,
                        description=f"Break cycle ({cycle_str}) by placing typing-only imports behind 'if TYPE_CHECKING:'",
                        target_file_to_modify=f"{lead_mod}.py",
                        recommended_patch=(
                            "from typing import TYPE_CHECKING\n"
                            "if TYPE_CHECKING:\n"
                            f"    from {cycle[1]} import ..."
                        ),
                    )
                )

                # Proposal 2: Shared Types extraction
                proposals.append(
                    DecouplingProposal(
                        cycle=cycle,
                        strategy=DecoupleStrategy.EXTRACT_SHARED_MODULE,
                        description=f"Extract shared data structures from {cycle[0]} and {cycle[1]} into a new types/models module.",
                        target_file_to_modify=f"{cycle[0]}_types.py",
                        recommended_patch=f"Move shared dataclasses/protocols into {cycle[0]}_types.py",
                    )
                )

            return CircularDependencyReport(
                total_cycles_detected=len(cycles),
                cycles=cycles,
                proposals=proposals,
            )

        return await asyncio.to_thread(_analyze)
