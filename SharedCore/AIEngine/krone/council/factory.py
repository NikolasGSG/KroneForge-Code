"""
Council & Swarm Factory for KroneForge.
Instantiates specialized AI engineering roles with dynamic tool forging,
per-workspace shadow memory daemons, and test-time compute reasoning loops.
"""

import asyncio
import logging
from pathlib import Path
import re
from typing import Any, Dict, Generator, List, Optional

from krone.memory.vector_daemon import ShadowContextDaemon
from krone.reasoning.engine import KroneEngine
from krone.tools.dynamic import DynamicToolForge
from krone.users.preferences import prefs_instance

logger = logging.getLogger(__name__)

# Initialize global tool forge
forge = DynamicToolForge()

# Multi-workspace daemon registry preventing context crossover leaks
_daemons: Dict[str, ShadowContextDaemon] = {}


def get_daemon(workspace: Optional[str] = None) -> Optional[ShadowContextDaemon]:
    """Retrieves or creates a dedicated context daemon for the specified workspace path."""
    if not workspace:
        return None
    canonical = str(Path(workspace).resolve())
    if canonical not in _daemons:
        try:
            d = ShadowContextDaemon(canonical)
            d.start()
            _daemons[canonical] = d
            logger.info("Initialized ShadowContextDaemon for workspace: %s", canonical)
        except Exception as e:
            logger.warning("Failed to start ShadowContextDaemon for %s: %s", canonical, e)
            return None
    return _daemons.get(canonical)


class Agent:
    """Specialized AI agent role backed by the native KroneEngine."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        mcps: Optional[List[str]] = None,
        skills: Optional[List[str]] = None,
        target_directory: Optional[str] = None,
    ):
        self.name = name
        self.mcps = mcps or []
        self.skills = skills or []
        self.target_directory = target_directory

        # Load persistent user directives
        directives = prefs_instance.get_engineering_directives()
        directive_text = "\n\nCRITICAL USER DIRECTIVES:\n" + "\n".join(f"- {d}" for d in directives) if directives else ""

        # Dynamic tool prompts
        forged_tools = forge.get_dynamic_tool_prompt()

        guidelines = """
CRITICAL FORMATTING GUIDELINES:
Use <thought> for reasoning.
Use <tool_call>{"name": "tool_name", "args": {...}}</tool_call> to execute tools.
Wrap your completed response in <final_answer>...</final_answer>.
"""
        self.system_prompt = f"{system_prompt}\n{directive_text}\n{forged_tools}\n{guidelines}"
        self.engine = KroneEngine(self.target_directory)

    def invoke_stream(self, prompt: str, temperature: float = 0.2) -> Generator[Dict[str, Any], None, None]:
        context_str = ""
        if self.target_directory:
            d = get_daemon(self.target_directory)
            if d:
                context_str = d.get_context_for_prompt(prompt)

        final_prompt = f"{context_str}\n\nUSER PROMPT:\n{prompt}" if context_str else prompt
        for chunk in self.engine.stream_run(self.system_prompt, final_prompt, temperature=temperature):
            yield chunk

    def invoke(self, prompt: str, temperature: float = 0.2) -> str:
        last_answer = ""
        for chunk in self.invoke_stream(prompt, temperature):
            if chunk.get("type") == "content":
                last_answer = chunk.get("content", "")
        return last_answer

    async def invoke_async(self, prompt: str, temperature: float = 0.2) -> str:
        return await asyncio.to_thread(self.invoke, prompt, temperature)


class ExecuteLogicGraph:
    """
    Test-Time Compute (MCTS) Reasoning Loop.
    Generates multiple candidate solutions, executes them in the sandbox,
    and prompts the Critic to score and select the optimal implementation.
    """

    def __init__(self, context_daemon, sandbox):
        self.architect = Agent("Architect", "You break down requests into discrete, mathematically sound steps.")
        self.coder = Agent("Coder", "You write clean, optimized, production-ready code based on the Architect plan.")
        self.critic = Agent("Critic", "You rigorously grade code based on execution results. Return only an integer 0-100.")
        self.context = context_daemon
        self.sandbox = sandbox

    def _extract_code(self, raw: str) -> str:
        """Robustly extracts code block without destroying internal backticks."""
        match = re.search(r"```(?:python|[a-zA-Z0-9_\-]+)?\n(.*?)\n```", raw, re.DOTALL)
        return match.group(1).strip() if match else raw.strip()

    def _parse_score(self, critic_response: str) -> int:
        """Extracts integer score (0-100) defensively from Critic response."""
        match = re.search(r"\b(100|[1-9]?[0-9])\b", critic_response)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                return 0
        return 0

    def execute_stream(self, task: str) -> Generator[Dict[str, Any], None, None]:
        yield {"status": "Injecting Context...", "progress": 10, "agent": "System"}
        shadow_context = self.context.get_context_for_prompt(task) if self.context else ""

        yield {"status": "Architect designing solution...", "progress": 20, "agent": "Architect"}
        plan = self.architect.invoke(f"{shadow_context}\nTask: {task}")

        candidates = []
        yield {"status": "Coder generating candidate implementations...", "progress": 30, "agent": "Coder"}
        for i in range(3):
            prompt = f"Plan:\n{plan}\n\nGenerate implementation variant #{i+1} focusing on optimization and safety."
            yield {"status": f"Generating variant #{i+1}/3...", "progress": 30 + (i * 10), "agent": "Coder"}
            code = self.coder.invoke(prompt)
            candidates.append(code)

        best_code = None
        highest_score = -1

        yield {"status": "Sandboxing candidates for runtime verification...", "progress": 60, "agent": "System"}
        for idx, code in enumerate(candidates):
            clean_code = self._extract_code(code)
            yield {"status": f"Executing variant #{idx+1} in sandbox...", "progress": 60 + (idx * 5), "agent": "System"}
            try:
                execution_result = self.sandbox.execute_python(clean_code)
            except Exception as e:
                execution_result = f"Sandbox Exception: {e}"

            yield {"status": f"Critic analyzing logs for variant #{idx+1}...", "progress": 65 + (idx * 5), "agent": "Critic"}
            critic_prompt = (
                f"Code:\n{clean_code}\n\nExecution Logs:\n{execution_result}\n\n"
                "Rate this implementation from 0 to 100 on correctness and lack of errors. Return only the integer score."
            )
            critic_raw = self.critic.invoke(critic_prompt)
            score = self._parse_score(critic_raw)

            if score > highest_score:
                highest_score = score
                best_code = code

            if highest_score >= 95:
                break

        if highest_score < 50:
            yield {"status": "All candidates scored below threshold. Flagging for review.", "progress": 90, "agent": "System"}

        final_msg = f"### Verified Implementation (Score: {highest_score}/100)\n\n{best_code or 'No viable implementation found.'}"
        yield {"status": "Execution finished.", "progress": 100, "agent": "System", "final_output": final_msg}


class CouncilFactory:
    """Instantiates specialized agent roles with configured engineering directives."""

    @staticmethod
    def create_architect(mcps: Optional[List[str]] = None, skills: Optional[List[str]] = None, target_directory: Optional[str] = None) -> Agent:
        return Agent(
            name="Architect",
            system_prompt="You are the Council Architect. Break down user requests into clean, actionable, modular design steps.",
            mcps=mcps, skills=skills, target_directory=target_directory
        )

    @staticmethod
    def create_coder(mcps: Optional[List[str]] = None, skills: Optional[List[str]] = None, target_directory: Optional[str] = None) -> Agent:
        return Agent(
            name="Coder",
            system_prompt="You are the Council Coder. Write robust, typed, bug-free production code. Comply strictly with design plans.",
            mcps=mcps, skills=skills, target_directory=target_directory
        )

    @staticmethod
    def create_critic(mcps: Optional[List[str]] = None, skills: Optional[List[str]] = None, target_directory: Optional[str] = None) -> Agent:
        return Agent(
            name="Critic",
            system_prompt="You are the Council Critic. Review code for security flaws, concurrency races, and logic bugs. If flawless, output 'APPROVED'.",
            mcps=mcps, skills=skills, target_directory=target_directory
        )

    @staticmethod
    def create_healer(mcps: Optional[List[str]] = None, skills: Optional[List[str]] = None, target_directory: Optional[str] = None) -> Agent:
        return Agent(
            name="Healer",
            system_prompt="You are the Council Healer. Analyze stack traces and compile errors to generate precise AST patches.",
            mcps=mcps, skills=skills, target_directory=target_directory
        )

    @staticmethod
    def create_security_auditor(mcps: Optional[List[str]] = None, skills: Optional[List[str]] = None, target_directory: Optional[str] = None) -> Agent:
        return Agent(
            name="Security Auditor",
            system_prompt="You are the Council Security Auditor. Hunt for injection flaws, authentication bypasses, and privilege escalations.",
            mcps=mcps, skills=skills, target_directory=target_directory
        )


SwarmFactory = CouncilFactory

if __name__ == "__main__":
    architect = CouncilFactory.create_architect()
    print(architect.name, "created with Native Krone Engine.")
