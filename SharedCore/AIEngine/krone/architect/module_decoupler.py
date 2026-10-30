"""
Architectural Circular Import Resolver & Dependency Decoupler.

Detects tightly coupled module cycles and circular import hazards across Python monorepos.
Analyzes dependency graphs, calculates Martin's Package Coupling metrics (Afferent Ca,
Efferent Ce, Instability I), and generates automated refactoring proposals (Protocol/Interface
extraction, Dependency Inversion, Deferred imports) to restore clean DAG topologies.
"""

from __future__ import annotations

import ast
import collections
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.architect.module_decoupler")


class DecouplingPattern(str, Enum):
    """Recommended architectural refactoring pattern."""
    EXTRACT_SHARED_INTERFACE = "extract_shared_interface"
    DEFERRED_FUNCTION_IMPORT = "deferred_function_import"
    INTRODUCE_EVENT_MEDIATOR = "introduce_event_mediator"
    MERGE_COHESIVE_MODULES = "merge_cohesive_modules"


@dataclass(frozen=True)
class CouplingMetrics:
    """Robert C. Martin's architectural package metrics."""
    module_name: str
    afferent_coupling_ca: int    # Incoming dependencies (who depends on this module)
    efferent_coupling_ce: int    # Outgoing dependencies (who this module depends on)
    instability_metric_i: float  # I = Ce / (Ca + Ce). 0 = maximally stable, 1 = unstable

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module_name": self.module_name,
            "ca": self.afferent_coupling_ca,
            "ce": self.efferent_coupling_ce,
            "instability": round(self.instability_metric_i, 3),
        }


@dataclass(frozen=True)
class CircularImportCycle:
    """A detected circular dependency loop."""
    cycle_path: List[str]  # e.g. ["module_a", "module_b", "module_a"]
    recommended_pattern: DecouplingPattern
    suggested_action: str
    impact_severity: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle": " -> ".join(self.cycle_path),
            "recommended_pattern": self.recommended_pattern.value,
            "suggested_action": self.suggested_action,
            "impact_severity": self.impact_severity,
        }


@dataclass(frozen=True)
class DecouplingAuditReport:
    """Summary of monorepo coupling analysis."""
    detected_cycles: List[CircularImportCycle]
    module_metrics: Dict[str, CouplingMetrics]
    is_dag_acyclic: bool
    refactoring_recommendations: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_dag_acyclic": self.is_dag_acyclic,
            "detected_cycles_count": len(self.detected_cycles),
            "cycles": [c.to_dict() for c in self.detected_cycles],
            "module_metrics": {k: v.to_dict() for k, v in self.module_metrics.items()},
            "recommendations": self.refactoring_recommendations,
        }


class ModuleDecoupler:
    """
    Dependency cycle detector and decoupling strategist.
    """

    def __init__(self) -> None:
        pass

    def scan_project(self, root_dir: Path) -> DecouplingAuditReport:
        """
        Parses all Python modules under root_dir, builds dependency graph, and detects cycles.
        """
        module_imports: Dict[str, Set[str]] = {}
        py_files = list(root_dir.rglob("*.py"))

        for p in py_files:
            rel = str(p.relative_to(root_dir)).replace("\\", "/")
            if any(x in rel for x in ("target/", "__pycache__", ".git", "node_modules", ".venv")):
                continue
            mod_name = rel.replace(".py", "").replace("/", ".")
            imports = self._extract_imports(p)
            module_imports[mod_name] = imports

        # Map imports to known local modules
        known_modules = set(module_imports.keys())
        cleaned_graph: Dict[str, Set[str]] = {}

        for mod, imps in module_imports.items():
            local_deps = set()
            for imp in imps:
                # Check exact or prefix match
                for km in known_modules:
                    if km == imp or km.endswith(f".{imp}") or imp.startswith(f"{km}."):
                        if km != mod:
                            local_deps.add(km)
            cleaned_graph[mod] = local_deps

        # Calculate Afferent (Ca) and Efferent (Ce) metrics
        ca_counts: Dict[str, int] = collections.defaultdict(int)
        ce_counts: Dict[str, int] = collections.defaultdict(int)

        for src, targets in cleaned_graph.items():
            ce_counts[src] = len(targets)
            for dst in targets:
                ca_counts[dst] += 1

        metrics: Dict[str, CouplingMetrics] = {}
        for mod in known_modules:
            ca = ca_counts[mod]
            ce = ce_counts[mod]
            total = ca + ce
            i_metric = (ce / total) if total > 0 else 0.0
            metrics[mod] = CouplingMetrics(
                module_name=mod,
                afferent_coupling_ca=ca,
                efferent_coupling_ce=ce,
                instability_metric_i=i_metric,
            )

        # Detect cycles via DFS
        cycles = self._find_cycles(cleaned_graph)
        recommendations: List[str] = []

        cycle_records: List[CircularImportCycle] = []
        for c in cycles:
            rec = CircularImportCycle(
                cycle_path=c,
                recommended_pattern=DecouplingPattern.EXTRACT_SHARED_INTERFACE,
                suggested_action=f"Extract shared protocol or data types between '{c[0]}' and '{c[1]}' into a separate interface module.",
                impact_severity="HIGH",
            )
            cycle_records.append(rec)
            recommendations.append(f"Break cycle: {' -> '.join(c)}")

        return DecouplingAuditReport(
            detected_cycles=cycle_records,
            module_metrics=metrics,
            is_dag_acyclic=len(cycle_records) == 0,
            refactoring_recommendations=recommendations,
        )

    def _extract_imports(self, file_path: Path) -> Set[str]:
        """Extracts top-level imported module names from Python file."""
        imports = set()
        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8", errors="replace"), filename=str(file_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.add(node.module)
        except Exception:
            pass
        return imports

    def _find_cycles(self, graph: Dict[str, Set[str]]) -> List[List[str]]:
        """Finds elementary cycles using DFS."""
        visited: Set[str] = set()
        rec_stack: List[str] = []
        found_cycles: List[List[str]] = []

        def dfs(node: str) -> None:
            visited.add(node)
            rec_stack.append(node)

            for neighbor in graph.get(node, set()):
                if neighbor not in visited:
                    dfs(neighbor)
                elif neighbor in rec_stack:
                    # Cycle detected
                    idx = rec_stack.index(neighbor)
                    cycle = rec_stack[idx:] + [neighbor]
                    if len(cycle) > 2 and cycle not in found_cycles:
                        found_cycles.append(cycle)

            rec_stack.pop()

        for n in graph:
            if n not in visited:
                dfs(n)

        return found_cycles
