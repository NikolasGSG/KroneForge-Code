"""
KroneForge v2.0 - Tree-of-Thoughts Multi-Branch Search Engine
Feature Reference: Feature 81 (Tree-of-Thoughts Multi-Branch Search Engine)

Provides tree-based deliberate reasoning with multi-branch expansion,
concurrent Critic heuristic evaluation, backtracking search (BFS, DFS, Beam Search),
and defensive multi-pass JSON decision parsing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("krone.reasoning.tree_of_thoughts")


class SearchStrategy(str, Enum):
    BFS = "bfs"
    DFS = "dfs"
    BEAM = "beam"


class CriticEvaluation(BaseModel):
    selected_path: int
    confidence: float
    rationale: str


@dataclass
class ThoughtNode:
    node_id: str
    state_description: str
    thought_content: str
    depth: int = 0
    score: float = 0.0
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    is_terminal: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class TreeOfThoughts:
    """
    Tree-of-Thoughts Planner and Deliberate Search Engine.
    Explores multi-branch problem spaces with heuristic evaluation and backtracking.
    """

    def __init__(
        self,
        architect_or_llm: Any = None,
        critic: Any = None,
        max_depth: int = 4,
        branch_factor: int = 3,
        beam_width: int = 2,
    ) -> None:
        self.architect = architect_or_llm
        self.critic = critic if critic is not None else architect_or_llm
        self.max_depth = max_depth
        self.branch_factor = branch_factor
        self.beam_width = beam_width
        self._nodes: Dict[str, ThoughtNode] = {}
        self._lock = asyncio.Lock()

    def _call_entity_sync(self, entity: Any, prompt: str) -> str:
        """Invokes either an Agent instance or an LLM engine synchronously."""
        if hasattr(entity, "invoke"):
            return str(entity.invoke(prompt))
        elif hasattr(entity, "chat_completion"):
            return str(entity.chat_completion([{"role": "user", "content": prompt}]))
        elif hasattr(entity, "create_chat_completion"):
            res = entity.create_chat_completion(messages=[{"role": "user", "content": prompt}])
            return str(res["choices"][0]["message"]["content"])
        else:
            raise TypeError(f"Provided entity {type(entity)} does not implement invoke or chat_completion")

    async def _call_entity_async(self, entity: Any, prompt: str) -> str:
        """Invokes entity asynchronously, offloading to thread if synchronous."""
        if hasattr(entity, "ainvoke"):
            res = await entity.ainvoke(prompt)
            return str(res)
        elif hasattr(entity, "achat_completion"):
            res = await entity.achat_completion([{"role": "user", "content": prompt}])
            return str(res)
        else:
            return await asyncio.to_thread(self._call_entity_sync, entity, prompt)

    def generate_and_select_best_path(self, goal: str) -> str:
        """
        Synchronous legacy interface: Generates 3 distinct architectural implementation strategies,
        evaluates them via Critic scoring, and returns the selected winning blueprint.
        """
        logger.info("Generating Tree of Thoughts branches for goal: %s", goal[:80])

        branches: List[str] = []
        paradigms = [
            "Modular Decoupled: Emphasize loose coupling, clear interfaces, and test isolation.",
            "High-Throughput Concurrent: Emphasize async I/O, resource pooling, and minimal lock contention.",
            "Defensive Resilient: Emphasize strict typing, zero-trust validation, and comprehensive error boundaries.",
        ]

        for idx, paradigm in enumerate(paradigms, start=1):
            prompt = (
                f"Design a complete technical blueprint for the following goal:\nGoal: {goal}\n\n"
                f"Architecture Strategy: {paradigm}\n\n"
                "Provide a detailed step-by-step technical plan, component breakdown, and data flow."
            )
            try:
                branch_plan = self._call_entity_sync(self.architect, prompt)
                branches.append(branch_plan.strip())
            except Exception as e:
                logger.warning("Failed to generate branch #%d: %s", idx, e)

        if not branches:
            logger.error("All ToT branch generations failed. Generating basic fallback plan.")
            return f"Baseline Technical Plan for: {goal}\n1. Implement modular core components.\n2. Add defensive error validation."

        if len(branches) == 1:
            return branches[0]

        best_index = self.evaluate_branches(branches, goal)
        selected_index = best_index if best_index is not None and 0 <= best_index < len(branches) else 0

        logger.info("Tree of Thoughts selected branch index %d as the winning architectural path", selected_index)
        return branches[selected_index]

    def evaluate_branches(self, generated_branches: List[str], context: str) -> Optional[int]:
        """
        Prompts Critic to evaluate candidate plans and return the optimal branch index (0-indexed).
        """
        if not generated_branches:
            return None

        prompt = (
            f"You are the Tree of Thoughts Judge. Evaluate the following {len(generated_branches)} technical plans "
            f"for the objective:\nObjective: {context}\n\n"
        )
        for i, branch in enumerate(generated_branches):
            prompt += f"=== PATH {i} ===\n{branch[:1200]}\n\n"

        prompt += (
            "Select the best path. Respond strictly with JSON matching this schema:\n"
            '{"selected_path": <int 0 to N-1>, "confidence": <float 0.0-1.0>, "rationale": "<string>"}'
        )

        try:
            response = self._call_entity_sync(self.critic, prompt)
        except Exception as e:
            logger.error("Critic invocation failed during branch evaluation: %s", e)
            return 0

        return self._parse_critic_response(response, len(generated_branches))

    def _parse_critic_response(self, response: str, num_branches: int) -> int:
        """Defensive multi-pass parsing for Critic response."""
        # Pass 1: Strict JSON
        try:
            data = json.loads(response)
            eval_data = CriticEvaluation(**data)
            return self._validate_bounds(eval_data.selected_path, num_branches)
        except (json.JSONDecodeError, ValidationError):
            pass

        # Pass 2: Regex JSON block extraction
        try:
            json_match = re.search(r"\{.*?\}", response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                eval_data = CriticEvaluation(**data)
                return self._validate_bounds(eval_data.selected_path, num_branches)
        except (json.JSONDecodeError, ValidationError):
            pass

        # Pass 3: Regex integer extraction
        match = re.search(r'selected_path["\s:]+(\d+)', response.lower())
        if match:
            return self._validate_bounds(int(match.group(1)), num_branches)

        logger.warning("Critic returned unparseable evaluation; defaulting to branch 0.")
        return 0

    def _validate_bounds(self, index: int, max_len: int) -> int:
        if 0 <= index < max_len:
            return index
        logger.warning("Critic selected out-of-bounds index %d; clamping to 0.", index)
        return 0

    async def search_tree_async(
        self,
        initial_state: str,
        goal: str,
        strategy: SearchStrategy = SearchStrategy.BEAM,
    ) -> List[ThoughtNode]:
        """
        Performs full multi-step tree-of-thoughts search using the chosen search strategy.
        Returns the optimal path of ThoughtNodes from root to winning terminal state.
        """
        root_node = ThoughtNode(
            node_id=f"root_{uuid.uuid4().hex[:8]}",
            state_description=initial_state,
            thought_content="Root State Initialization",
            depth=0,
            score=1.0,
        )
        self._nodes[root_node.node_id] = root_node

        if strategy == SearchStrategy.BEAM:
            return await self._beam_search(root_node, goal)
        elif strategy == SearchStrategy.BFS:
            return await self._bfs_search(root_node, goal)
        else:
            return await self._dfs_search(root_node, goal)

    async def _expand_node(self, node: ThoughtNode, goal: str) -> List[ThoughtNode]:
        """Generates candidate thoughts from a given node concurrently."""
        prompt_templates = [
            f"Given state: {node.state_description}\nGoal: {goal}\nGenerate Next Thought Option A (Direct Progress):",
            f"Given state: {node.state_description}\nGoal: {goal}\nGenerate Next Thought Option B (Risk Mitigation & Validation):",
            f"Given state: {node.state_description}\nGoal: {goal}\nGenerate Next Thought Option C (Alternative Optimization):",
        ]

        async def _gen(tpl: str, idx: int) -> Optional[ThoughtNode]:
            try:
                thought = await self._call_entity_async(self.architect, tpl)
                child = ThoughtNode(
                    node_id=f"node_{uuid.uuid4().hex[:8]}",
                    state_description=f"{node.state_description} -> Step {node.depth+1}: {thought[:80]}",
                    thought_content=thought.strip(),
                    depth=node.depth + 1,
                    parent_id=node.node_id,
                    is_terminal=(node.depth + 1 >= self.max_depth),
                )
                return child
            except Exception as e:
                logger.error("Failed expanding child thought %d: %s", idx, e)
                return None

        tasks = [_gen(tpl, i) for i, tpl in enumerate(prompt_templates[:self.branch_factor])]
        children = [c for c in await asyncio.gather(*tasks) if c is not None]

        # Score children concurrently with Critic
        await self._score_nodes(children, goal)

        for c in children:
            self._nodes[c.node_id] = c
            node.children_ids.append(c.node_id)

        return children

    async def _score_nodes(self, nodes: List[ThoughtNode], goal: str) -> None:
        """Scores candidate nodes using Critic heuristic evaluation."""
        if not nodes:
            return

        async def _score(node: ThoughtNode) -> None:
            prompt = (
                f"Rate the viability (0.0 to 1.0) of this reasoning step towards goal: '{goal}':\n"
                f"Step: {node.thought_content[:500]}\n"
                "Respond with a single float between 0.0 and 1.0."
            )
            try:
                resp = await self._call_entity_async(self.critic, prompt)
                m = re.search(r"(\d+(?:\.\d+)?)", resp)
                score = float(m.group(1)) if m else 0.5
                node.score = max(0.0, min(1.0, score))
            except Exception:
                node.score = 0.5

        await asyncio.gather(*[_score(n) for n in nodes])

    async def _beam_search(self, root: ThoughtNode, goal: str) -> List[ThoughtNode]:
        """Beam Search keeping the top-k highest scoring candidate branches per depth."""
        current_beam = [root]

        for depth in range(self.max_depth):
            candidates: List[ThoughtNode] = []
            for node in current_beam:
                if node.is_terminal:
                    candidates.append(node)
                    continue
                children = await self._expand_node(node, goal)
                candidates.extend(children)

            if not candidates:
                break

            candidates.sort(key=lambda n: n.score, reverse=True)
            current_beam = candidates[:self.beam_width]

        best_terminal = max(current_beam, key=lambda n: n.score)
        return self._reconstruct_path(best_terminal)

    async def _bfs_search(self, root: ThoughtNode, goal: str) -> List[ThoughtNode]:
        """Breadth-first search exploring level by level."""
        queue: List[ThoughtNode] = [root]
        best_node = root

        while queue:
            curr = queue.pop(0)
            if curr.score > best_node.score:
                best_node = curr

            if curr.depth < self.max_depth and not curr.is_terminal:
                children = await self._expand_node(curr, goal)
                queue.extend(children)

        return self._reconstruct_path(best_node)

    async def _dfs_search(self, root: ThoughtNode, goal: str) -> List[ThoughtNode]:
        """Depth-first search with recursive backtracking."""
        best_node = root

        async def _dfs(node: ThoughtNode) -> None:
            nonlocal best_node
            if node.score > best_node.score:
                best_node = node

            if node.depth < self.max_depth and not node.is_terminal:
                children = await self._expand_node(node, goal)
                children.sort(key=lambda n: n.score, reverse=True)
                for child in children:
                    await _dfs(child)

        await _dfs(root)
        return self._reconstruct_path(best_node)

    def _reconstruct_path(self, terminal_node: ThoughtNode) -> List[ThoughtNode]:
        """Backtracks from terminal node to root to produce the winning reasoning path."""
        path = [terminal_node]
        curr = terminal_node
        while curr.parent_id:
            parent = self._nodes.get(curr.parent_id)
            if not parent:
                break
            path.append(parent)
            curr = parent
        path.reverse()
        return path
