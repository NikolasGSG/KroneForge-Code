"""
Deliberation Council for KroneForge Autonomous Cognitive Orchestration.
Coordinates Tree of Thoughts, Reflexion, Self-Consistency, Sandboxed Execution,
and Compliance Auditing with resilient consensus parsing and non-blocking event streaming.
"""

import asyncio
import logging
import re
from typing import Any, List, Optional

from krone.council.factory import SwarmFactory
from krone.models.continuous_lora import ContinuousLearningDaemon
from krone.reasoning.consistency import SelfConsistencyVerifier
from krone.reasoning.reflexion import ReflexionEngine
from krone.reasoning.tree_of_thoughts import TreeOfThoughts
from krone.security.compliance import ComplianceAuditor
from krone.tools.sandbox import CleanRoomSandbox

logger = logging.getLogger(__name__)


class DeliberationCouncil:
    """
    Advanced Multi-Agent Debate Loop with state-of-the-art cognitive architectures.
    Implements Tree of Thoughts, Reflexion, Self-Consistency, and Sandboxed Execution.
    """

    def __init__(self, max_rounds: int = 3, hub=None, room: str = "default"):
        self.architect = SwarmFactory.create_architect()
        self.coder = SwarmFactory.create_coder()
        self.critic = SwarmFactory.create_critic()
        self.max_rounds = max(1, min(max_rounds, 10))
        self.learning_daemon = ContinuousLearningDaemon.get_instance()
        self.hub = hub
        self.room = room

        # Advanced Reasoning Modules
        self.tot = TreeOfThoughts(self.architect, self.critic)
        self.reflexion = ReflexionEngine(self.coder)
        self.consistency = SelfConsistencyVerifier(self.coder, self.critic)
        self.sandbox = CleanRoomSandbox()
        self.compliance = ComplianceAuditor()

    def _log(self, agent: str, message: str) -> None:
        """Logs to standard logger and safely emits WebSocket event without event loop thrashing."""
        logger.info("[%s] %s", agent, message)
        if self.hub:
            try:
                loop = asyncio.get_running_loop()
                if loop.is_running():
                    loop.create_task(self.hub.broadcast_swarm_event(self.room, agent, message))
            except RuntimeError:
                # No running event loop in this thread; avoid expensive asyncio.run() thrashing
                pass

    def _is_consensus_approved(self, critique: str) -> bool:
        """
        Evaluates critic feedback for explicit approval without false-positive substring matches
        (e.g., 'NOT APPROVED' or 'REJECTED' must never register as approved).
        """
        has_approved = bool(re.search(r"\bAPPROVED\b", critique, re.IGNORECASE))
        has_rejection = bool(
            re.search(r"\b(?:NOT\s+APPROVED|DISAPPROVED|UNAPPROVED|REJECTED|FAILED|DISAPPROVAL)\b", critique, re.IGNORECASE)
        )
        return has_approved and not has_rejection

    def _safe_sandbox_execute(self, code: str) -> str:
        """Executes code within sandbox with exception containment."""
        try:
            return self.sandbox.execute_python(code)
        except Exception as e:
            logger.warning("Sandbox execution error: %s", e)
            return f"Execution Error: {str(e)}"

    def resolve_task(self, goal: str) -> str:
        """Synchronous council orchestration entrypoint."""
        self._log("System", f"--- Advanced Council Session Started: {goal[:100]} ---")
        failed_attempts: List[str] = []

        # Phase 1: Tree of Thoughts Architecture
        self._log("Architect", "Generating technical plan via Tree of Thoughts...")
        plan = self.tot.generate_and_select_best_path(goal)
        self._log("Architect", f"Selected Plan:\n{plan[:300]}...")

        # Phase 2: Implementation (with Self-Consistency for algorithmic/math tasks)
        self._log("Coder", "Generating initial implementation...")
        prompt = f"Implement this plan strictly:\n{plan}"

        if "algorithm" in goal.lower() or "math" in goal.lower():
            current_code = self.consistency.generate_consistent_answer(prompt)
        else:
            current_code = self.coder.invoke(prompt)

        # Phase 3: Debate, Reflexion, and Sandbox Loop
        self._log("System", "Council Debate & Sandboxed Execution...")
        for round_num in range(1, self.max_rounds + 1):
            self._log("System", f"Council Round {round_num}/{self.max_rounds}")

            # 1. Sandboxed Execution Trace
            self._log("Sandbox", "Executing code in isolated runtime...")
            execution_trace = self._safe_sandbox_execute(current_code)
            self._log("Sandbox", f"Trace:\n{execution_trace[:200]}...")

            # 2. Critic Evaluation
            critique = self.critic.invoke(
                f"Review this code and its Execution Trace.\n"
                f"Execution Trace:\n{execution_trace}\n\n"
                f"Code:\n{current_code}\n\n"
                f"If the trace shows a crash or there are logical errors, provide constructive feedback. "
                f"If the execution succeeded AND the code perfectly matches the plan, reply strictly with 'APPROVED'."
            )
            self._log("Critic", f"{critique[:300]}...")

            # Strict word-boundary consensus check (Remediating Blocker 16)
            if self._is_consensus_approved(critique):
                self._log("System", "Consensus and Execution Success achieved!")

                # Compliance Auditor Check
                is_compliant, compliance_msg = self.compliance.audit_code(current_code)
                if not is_compliant:
                    self._log("Council", f"COMPLIANCE REJECTION: {compliance_msg}. Forcing Reflexion...")
                    failed_attempts.append(current_code)
                    current_code = self.reflexion.generate_reflexion_and_fix(plan, current_code, compliance_msg)
                    continue

                # Capture successful interaction for continuous LoRA training
                rejected_sample = "\n---\n".join(failed_attempts) if failed_attempts else "None"
                self.learning_daemon.capture_interaction(
                    system_prompt=self.coder.system_prompt,
                    user_prompt=plan,
                    chosen_response=current_code,
                    rejected_response=rejected_sample,
                )
                return current_code

            # 3. Reflexion Protocol on failure
            failed_attempts.append(current_code)
            self._log("Council", "Objection or failure detected. Forcing Reflexion Protocol...")
            current_code = self.reflexion.generate_reflexion_and_fix(plan, current_code, critique)

        self._log("System", "WARNING: Maximum debate rounds reached without consensus.")
        self._log("Architect", "Resolving based on latest iteration.")
        return current_code

    async def resolve_task_async(self, goal: str) -> str:
        """Asynchronous council orchestration entrypoint offloading CPU/LLM loop to worker thread."""
        return await asyncio.to_thread(self.resolve_task, goal)


if __name__ == "__main__":
    council = DeliberationCouncil(max_rounds=2)
    # council.resolve_task("Write a secure encryption wrapper algorithm in Python.")
