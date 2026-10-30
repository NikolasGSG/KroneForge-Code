"""
Monte Carlo Tree Search (MCTS) Multi-Step Architecture Refactoring Engine.
Feature 39: Guided trajectory search for complex, multi-stage codebase refactoring plans
balancing complexity reduction, test coverage preservation, and architectural cohesion.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.reasoning.mcts_planner")


class ActionType(str, Enum):
    EXTRACT_FUNCTION = "EXTRACT_FUNCTION"
    INLINE_METHOD = "INLINE_METHOD"
    SPLIT_MODULE = "SPLIT_MODULE"
    DECOUPLE_DEPENDENCY = "DECOUPLE_DEPENDENCY"
    APPLY_INTERFACE = "APPLY_INTERFACE"
    OPTIMIZE_HOTPATH = "OPTIMIZE_HOTPATH"
    ADD_REGRESSION_TEST = "ADD_REGRESSION_TEST"
    STANDARDIZE_ERROR_HANDLING = "STANDARDIZE_ERROR_HANDLING"


@dataclass
class RefactoringAction:
    action_type: ActionType
    target_symbol: str
    file_path: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    estimated_cost: float = 0.2  # 0.0 to 1.0
    risk_score: float = 0.1      # 0.0 to 1.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["action_type"] = self.action_type.value
        return d


@dataclass
class CodeState:
    state_id: str
    complexity_score: float        # Lower is better (0.0 to 100.0)
    coupling_score: float          # Lower is better (0.0 to 1.0)
    cohesion_score: float          # Higher is better (0.0 to 1.0)
    test_pass_rate: float          # Higher is better (0.0 to 1.0)
    active_symbols: List[str] = field(default_factory=list)
    history_actions: List[RefactoringAction] = field(default_factory=list)

    def calculate_fitness(self) -> float:
        """
        Computes composite scalar fitness in range [0.0, 1.0].
        Rewards high test pass rates and cohesion; penalizes high complexity and coupling.
        """
        norm_complexity = max(0.0, min(1.0, 1.0 - (self.complexity_score / 100.0)))
        norm_coupling = max(0.0, min(1.0, 1.0 - self.coupling_score))
        norm_cohesion = max(0.0, min(1.0, self.cohesion_score))
        norm_tests = max(0.0, min(1.0, self.test_pass_rate))

        # Weighted multi-objective fitness
        return (
            0.35 * norm_tests +
            0.25 * norm_complexity +
            0.20 * norm_cohesion +
            0.20 * norm_coupling
        )

    def apply_action(self, action: RefactoringAction) -> CodeState:
        """Simulates the state transition effect of applying a refactoring action."""
        new_history = list(self.history_actions)
        new_history.append(action)

        new_complexity = self.complexity_score
        new_coupling = self.coupling_score
        new_cohesion = self.cohesion_score
        new_test_rate = self.test_pass_rate

        if action.action_type == ActionType.EXTRACT_FUNCTION:
            new_complexity = max(5.0, new_complexity - 4.5)
            new_cohesion = min(1.0, new_cohesion + 0.05)
        elif action.action_type == ActionType.SPLIT_MODULE:
            new_complexity = max(5.0, new_complexity - 8.0)
            new_coupling = max(0.05, new_coupling - 0.12)
            new_cohesion = min(1.0, new_cohesion + 0.15)
        elif action.action_type == ActionType.DECOUPLE_DEPENDENCY:
            new_coupling = max(0.05, new_coupling - 0.20)
            new_cohesion = min(1.0, new_cohesion + 0.08)
        elif action.action_type == ActionType.APPLY_INTERFACE:
            new_coupling = max(0.05, new_coupling - 0.10)
            new_cohesion = min(1.0, new_cohesion + 0.12)
        elif action.action_type == ActionType.ADD_REGRESSION_TEST:
            new_test_rate = min(1.0, new_test_rate + 0.08)
        elif action.action_type == ActionType.STANDARDIZE_ERROR_HANDLING:
            new_test_rate = min(1.0, new_test_rate + 0.04)
            new_complexity = max(5.0, new_complexity - 2.0)
        elif action.action_type == ActionType.OPTIMIZE_HOTPATH:
            new_complexity = max(5.0, new_complexity - 1.5)

        # Risk-based penalty on test pass rate
        if action.risk_score > 0.4:
            new_test_rate = max(0.0, new_test_rate - 0.02)

        return CodeState(
            state_id=f"{self.state_id}_{len(new_history)}",
            complexity_score=new_complexity,
            coupling_score=new_coupling,
            cohesion_score=new_cohesion,
            test_pass_rate=new_test_rate,
            active_symbols=list(self.active_symbols),
            history_actions=new_history,
        )


class MCTSNode:
    """A search tree node in the refactoring Monte Carlo exploration space."""

    def __init__(
        self,
        state: CodeState,
        action: Optional[RefactoringAction] = None,
        parent: Optional[MCTSNode] = None,
        prior_prob: float = 1.0,
        depth: int = 0,
    ) -> None:
        self.state = state
        self.action = action
        self.parent = parent
        self.prior_prob = prior_prob
        self.depth = depth

        self.children: List[MCTSNode] = []
        self.visits: int = 0
        self.total_value: float = 0.0
        self.is_terminal: bool = False

    @property
    def q_value(self) -> float:
        """Mean action value Q."""
        return (self.total_value / self.visits) if self.visits > 0 else 0.0

    def ucb1_score(self, c_puct: float = 1.414) -> float:
        """Upper Confidence Bound for Trees (PUCT variant)."""
        parent_visits = self.parent.visits if self.parent else 1
        exploitation = self.q_value
        exploration = (
            c_puct * self.prior_prob * (math.sqrt(parent_visits) / (1 + self.visits))
        )
        return exploitation + exploration

    def select_best_child(self, c_puct: float = 1.414) -> MCTSNode:
        """Selects child with highest PUCT score."""
        return max(self.children, key=lambda c: c.ucb1_score(c_puct))


@dataclass
class MCTSRefactoringPlan:
    optimal_actions: List[RefactoringAction]
    initial_fitness: float
    projected_fitness: float
    fitness_gain: float
    total_nodes_explored: int
    iterations_completed: int
    search_duration_ms: float
    narrative: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimal_actions": [a.to_dict() for a in self.optimal_actions],
            "initial_fitness": round(self.initial_fitness, 4),
            "projected_fitness": round(self.projected_fitness, 4),
            "fitness_gain": round(self.fitness_gain, 4),
            "total_nodes_explored": self.total_nodes_explored,
            "iterations_completed": self.iterations_completed,
            "search_duration_ms": round(self.search_duration_ms, 2),
            "narrative": self.narrative,
        }


class MCTSRefactoringPlanner:
    """
    Monte Carlo Tree Search Planner that synthesizes multi-step refactoring sequences
    optimizing code health without destabilizing existing functionality.
    """

    def __init__(
        self,
        c_puct: float = 1.414,
        max_depth: int = 6,
        seed: Optional[int] = 42,
    ) -> None:
        self.c_puct = c_puct
        self.max_depth = max_depth
        if seed is not None:
            random.seed(seed)

    def generate_candidate_actions(self, state: CodeState) -> List[RefactoringAction]:
        """Generates legal refactoring action candidates for a given code state."""
        actions: List[RefactoringAction] = []
        applied_types = {a.action_type for a in state.history_actions}
        symbols = state.active_symbols or ["CoreEngine", "DataPipeline", "RequestHandler"]

        for sym in symbols:
            # Recommend function extraction if complexity is high
            if state.complexity_score > 25.0:
                actions.append(
                    RefactoringAction(
                        action_type=ActionType.EXTRACT_FUNCTION,
                        target_symbol=f"{sym}::inner_process",
                        file_path="src/engine.py",
                        description=f"Extract sub-procedure from high-complexity symbol `{sym}`",
                        estimated_cost=0.15,
                        risk_score=0.10,
                    )
                )

            # Recommend module split if complexity is critically high
            if state.complexity_score > 40.0 and ActionType.SPLIT_MODULE not in applied_types:
                actions.append(
                    RefactoringAction(
                        action_type=ActionType.SPLIT_MODULE,
                        target_symbol=sym,
                        file_path="src/module.py",
                        description=f"Decompose monolith module `{sym}` into isolated submodules",
                        estimated_cost=0.45,
                        risk_score=0.25,
                    )
                )

            # Recommend decoupling if coupling is elevated
            if state.coupling_score > 0.35:
                actions.append(
                    RefactoringAction(
                        action_type=ActionType.DECOUPLE_DEPENDENCY,
                        target_symbol=sym,
                        file_path="src/bridge.py",
                        description=f"Introduce abstract dependency inversion for `{sym}`",
                        estimated_cost=0.25,
                        risk_score=0.15,
                    )
                )

            # Recommend interface abstraction
            if state.cohesion_score < 0.70 and ActionType.APPLY_INTERFACE not in applied_types:
                actions.append(
                    RefactoringAction(
                        action_type=ActionType.APPLY_INTERFACE,
                        target_symbol=sym,
                        file_path="src/types.py",
                        description=f"Enforce typed protocol/interface contract on `{sym}`",
                        estimated_cost=0.20,
                        risk_score=0.08,
                    )
                )

        # Always consider bolstering test harness
        if state.test_pass_rate < 0.98:
            actions.append(
                RefactoringAction(
                    action_type=ActionType.ADD_REGRESSION_TEST,
                    target_symbol="TestSuite",
                    file_path="tests/test_regression.py",
                    description="Synthesize regression edge harness protecting against refactoring defects",
                    estimated_cost=0.10,
                    risk_score=0.02,
                )
            )

        # Error handling standardization
        if ActionType.STANDARDIZE_ERROR_HANDLING not in applied_types:
            actions.append(
                RefactoringAction(
                    action_type=ActionType.STANDARDIZE_ERROR_HANDLING,
                    target_symbol="ErrorSupervisor",
                    file_path="src/errors.py",
                    description="Unify zero-panic Result error propagation pattern",
                    estimated_cost=0.18,
                    risk_score=0.05,
                )
            )

        return actions

    async def search(
        self,
        initial_state: CodeState,
        max_iterations: int = 120,
        timeout_seconds: float = 8.0,
    ) -> MCTSRefactoringPlan:
        """
        Executes MCTS search over the refactoring state tree.
        """
        start_time = time.perf_counter()
        deadline = start_time + timeout_seconds

        root = MCTSNode(state=initial_state, depth=0)
        total_nodes = 1
        iterations_done = 0

        for iteration in range(max_iterations):
            if time.perf_counter() > deadline:
                break

            # 1. Selection
            node = root
            while node.children and not node.is_terminal and node.depth < self.max_depth:
                node = node.select_best_child(self.c_puct)

            # 2. Expansion
            if not node.is_terminal and node.depth < self.max_depth and not node.children:
                candidates = self.generate_candidate_actions(node.state)
                if candidates:
                    prob_per_child = 1.0 / len(candidates)
                    for act in candidates:
                        child_state = node.state.apply_action(act)
                        child_node = MCTSNode(
                            state=child_state,
                            action=act,
                            parent=node,
                            prior_prob=prob_per_child,
                            depth=node.depth + 1,
                        )
                        node.children.append(child_node)
                        total_nodes += 1

                    # Pick a newly created child for rollout
                    if node.children:
                        node = random.choice(node.children)
                else:
                    node.is_terminal = True

            # 3. Rollout / Simulation
            sim_state = copy.deepcopy(node.state)
            sim_depth = node.depth
            while sim_depth < self.max_depth:
                sim_actions = self.generate_candidate_actions(sim_state)
                if not sim_actions:
                    break
                # Light policy: choose action with lowest risk
                chosen = min(sim_actions, key=lambda a: a.risk_score + a.estimated_cost)
                sim_state = sim_state.apply_action(chosen)
                sim_depth += 1

            rollout_fitness = sim_state.calculate_fitness()

            # 4. Backpropagation
            curr: Optional[MCTSNode] = node
            while curr is not None:
                curr.visits += 1
                curr.total_value += rollout_fitness
                curr = curr.parent

            iterations_done += 1
            # Periodically yield control to asyncio event loop
            if iteration % 15 == 0:
                await asyncio.sleep(0)

        # Extract optimal trajectory by following most visited nodes
        optimal_trajectory: List[RefactoringAction] = []
        curr_step = root
        while curr_step.children:
            best_child = max(curr_step.children, key=lambda c: c.visits)
            if best_child.action:
                optimal_trajectory.append(best_child.action)
            curr_step = best_child

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        init_fit = initial_state.calculate_fitness()
        proj_fit = curr_step.state.calculate_fitness()
        gain = proj_fit - init_fit

        narrative = (
            f"MCTS Planner discovered {len(optimal_trajectory)}-step refactoring sequence "
            f"improving composite fitness from {init_fit:.3f} to {proj_fit:.3f} (+{gain:.3f}) "
            f"across {iterations_done} simulations ({total_nodes} nodes explored in {duration_ms:.1f}ms)."
        )

        return MCTSRefactoringPlan(
            optimal_actions=optimal_trajectory,
            initial_fitness=init_fit,
            projected_fitness=proj_fit,
            fitness_gain=gain,
            total_nodes_explored=total_nodes,
            iterations_completed=iterations_done,
            search_duration_ms=duration_ms,
            narrative=narrative,
        )
