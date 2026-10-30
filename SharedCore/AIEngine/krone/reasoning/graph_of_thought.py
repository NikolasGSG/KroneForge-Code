import uuid
import asyncio
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Callable, Set

logger = logging.getLogger("GraphOfThought")

@dataclass
class ThoughtNode:
    node_id: str
    content: str
    score: float = 0.0
    depth: int = 0
    parent_ids: List[str] = field(default_factory=list)
    child_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

class GraphOfThoughtEngine:
    """
    KroneForge v2.0 Graph-of-Thought (GoT) Reasoning Engine (Feature 31).
    Generalizes Tree-of-Thought (ToT) into arbitrary directed acyclic graphs (DAGs),
    supporting concurrent branching, cross-path feedback aggregation, and thought merging.
    """

    def __init__(self, max_depth: int = 8, min_score_threshold: float = 0.4):
        self.max_depth = max_depth
        self.min_score_threshold = min_score_threshold
        self.nodes: Dict[str, ThoughtNode] = {}
        self.root_id: Optional[str] = None

    def initialize_graph(self, initial_problem: str) -> ThoughtNode:
        """Initializes the graph root with the user query or engineering task."""
        root = ThoughtNode(
            node_id=f"got_{uuid.uuid4().hex[:8]}",
            content=initial_problem,
            score=1.0,
            depth=0
        )
        self.nodes[root.node_id] = root
        self.root_id = root.node_id
        return root

    async def expand_branch(
        self,
        parent_id: str,
        num_branches: int,
        branch_generator_fn: Callable[[str, int], List[str]],
        scorer_fn: Optional[Callable[[str], float]] = None
    ) -> List[ThoughtNode]:
        """
        Generates branching thought candidates from a single parent node.
        """
        parent = self.nodes.get(parent_id)
        if not parent or parent.depth >= self.max_depth:
            return []

        # Execute candidate thought generation in worker thread
        loop = asyncio.get_running_loop()
        thought_texts = await loop.run_in_executor(
            None,
            branch_generator_fn,
            parent.content,
            num_branches
        )

        children: List[ThoughtNode] = []
        for text in thought_texts:
            score = 0.5
            if scorer_fn:
                score = await loop.run_in_executor(None, scorer_fn, text)

            child = ThoughtNode(
                node_id=f"got_{uuid.uuid4().hex[:8]}",
                content=text,
                score=score,
                depth=parent.depth + 1,
                parent_ids=[parent.node_id]
            )
            self.nodes[child.node_id] = child
            parent.child_ids.append(child.node_id)
            children.append(child)

        return children

    async def merge_thoughts(
        self,
        parent_ids: List[str],
        synthesizer_fn: Callable[[List[str]], str],
        scorer_fn: Optional[Callable[[str], float]] = None
    ) -> Optional[ThoughtNode]:
        """
        Synthesizes multiple parallel thought nodes into a single composite node (DAG Join).
        Combines perspectives from different specialized reasoning pathways.
        """
        valid_parents = [self.nodes[p_id] for p_id in parent_ids if p_id in self.nodes]
        if len(valid_parents) < 2:
            return None

        max_depth = max(p.depth for p in valid_parents)
        if max_depth >= self.max_depth:
            return None

        loop = asyncio.get_running_loop()
        parent_contents = [p.content for p in valid_parents]
        merged_text = await loop.run_in_executor(None, synthesizer_fn, parent_contents)

        score = sum(p.score for p in valid_parents) / len(valid_parents)
        if scorer_fn:
            score = await loop.run_in_executor(None, scorer_fn, merged_text)

        merged_node = ThoughtNode(
            node_id=f"got_merge_{uuid.uuid4().hex[:8]}",
            content=merged_text,
            score=score,
            depth=max_depth + 1,
            parent_ids=[p.node_id for p in valid_parents],
            metadata={"is_merged": True, "source_parent_count": len(valid_parents)}
        )

        self.nodes[merged_node.node_id] = merged_node
        for p in valid_parents:
            p.child_ids.append(merged_node.node_id)

        return merged_node

    def prune_suboptimal_paths(self):
        """Prunes nodes whose evaluation scores fall below the minimum threshold."""
        to_delete: Set[str] = set()

        for node_id, node in self.nodes.items():
            if node_id != self.root_id and node.score < self.min_score_threshold:
                to_delete.add(node_id)

        for del_id in to_delete:
            del_node = self.nodes.pop(del_id, None)
            if del_node:
                for p_id in del_node.parent_ids:
                    if p_id in self.nodes:
                        self.nodes[p_id].child_ids = [c for c in self.nodes[p_id].child_ids if c != del_id]

    def get_highest_scoring_trajectory(self) -> List[ThoughtNode]:
        """Finds the optimal path leading from the root to the highest-scoring leaf node."""
        if not self.nodes:
            return []

        best_leaf = max(self.nodes.values(), key=lambda n: n.score)
        trajectory = [best_leaf]
        curr = best_leaf

        while curr.parent_ids:
            # Pick highest-scoring parent
            parents = [self.nodes[p] for p in curr.parent_ids if p in self.nodes]
            if not parents:
                break
            best_parent = max(parents, key=lambda p: p.score)
            trajectory.append(best_parent)
            curr = best_parent

        trajectory.reverse()
        return trajectory

    def export_mermaid(self) -> str:
        """Generates Mermaid flowchart representation for the Svelte visualizer."""
        lines = ["graph TD"]
        for node in self.nodes.values():
            label = node.content[:40].replace('"', "'").replace("\n", " ") + "..."
            score_badge = f"[{node.score:.2f}]"
            lines.append(f'    {node.node_id}["{score_badge} {label}"]')

        for node in self.nodes.values():
            for child_id in node.child_ids:
                if child_id in self.nodes:
                    lines.append(f"    {node.node_id} --> {child_id}")

        return "\n".join(lines)
