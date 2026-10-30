"""Full-Duplex Spoken Dialogue Session Manager for Kyutai Moshi / Mimi.

Coordinates real-time user voice interaction, Moshi inner-monologue reasoning traces,
and asynchronous intent routing to MCP tool orchestrators and sampling guards.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import re
import time
from typing import Any, Final, Sequence


class DialogueTurnState(str, Enum):
    """Conversational turns and conversational state transitions."""

    IDLE = "idle"
    USER_SPEAKING = "user_speaking"
    COPILOT_THINKING = "copilot_thinking"
    COPILOT_SPEAKING = "copilot_speaking"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class SpokenIntent:
    """Actionable intent extracted from Moshi's inner-monologue reasoning trace."""

    intent_id: str
    intent_type: str  # "tool_execution", "elicit_clarification", "workspace_action"
    target_tool: str | None
    tool_arguments: dict[str, Any]
    confidence: float
    raw_monologue_segment: str


@dataclass(frozen=True)
class DialogueTurn:
    """Synchronous representation of an end-to-end spoken conversational turn."""

    turn_id: int
    user_speech_transcript: str
    inner_monologue_text: str
    copilot_speech_transcript: str
    dispatched_intents: list[SpokenIntent]
    tool_results: list[dict[str, Any]]
    turn_duration_ms: float


@dataclass
class DialogueSessionConfig:
    """Session configuration for the Moshi dialogue coordinator."""

    session_id: str = "default_moshi_dialogue_session"
    max_history_turns: int = 50
    enable_speculative_tool_dispatch: bool = True
    barge_in_mute_delay_ms: float = 15.0


class MoshiDialogueCoordinator:
    """Autonomous coordinator managing multi-stream full-duplex spoken dialogue."""

    TOOL_TAG_REGEX: Final[re.Pattern[str]] = re.compile(
        r'<tool_call\s+name="(?P<tool>[^"]+)">\s*(?P<args>\{.*?\})\s*</tool_call>',
        re.DOTALL | re.IGNORECASE,
    )

    def __init__(
        self,
        config: DialogueSessionConfig | None = None,
        tool_orchestrator: Any | None = None,
        sampling_guard: Any | None = None,
    ) -> None:
        self.config: Final[DialogueSessionConfig] = config or DialogueSessionConfig()
        self._tool_orchestrator: Any | None = tool_orchestrator
        self._sampling_guard: Any | None = sampling_guard
        self._state: DialogueTurnState = DialogueTurnState.IDLE
        self._history: list[DialogueTurn] = []
        self._turn_counter: int = 0
        self._active_monologue_buffer: list[str] = []
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    @property
    def current_state(self) -> DialogueTurnState:
        """Returns the active conversational duplex state."""
        return self._state

    def handle_user_barge_in(self, timestamp_ms: int) -> dict[str, Any]:
        """Instantly handles a user speech interruption, muting audio and cancelling tasks."""
        self._state = DialogueTurnState.INTERRUPTED
        cancelled_count = 0

        # Cancel non-critical pending speculative tool calls
        for t in list(self._pending_tasks):
            if not t.done():
                t.cancel()
                cancelled_count += 1
        self._pending_tasks.clear()

        return {
            "barge_in_handled": True,
            "timestamp_ms": timestamp_ms,
            "cancelled_speculative_tasks": cancelled_count,
            "new_state": self._state.value,
        }

    def extract_intents_from_monologue(self, monologue_text: str) -> list[SpokenIntent]:
        """Extracts formal tool calls or semantic intentions embedded in the inner monologue."""
        intents: list[SpokenIntent] = []

        # 1. Structured XML-style tool calls
        for match in self.TOOL_TAG_REGEX.finditer(monologue_text):
            tool_name = match.group("tool")
            args_str = match.group("args")
            try:
                args = json.loads(args_str)
            except json.JSONDecodeError:
                args = {"raw_arguments": args_str}

            h = hashlib.sha256(f"{tool_name}:{args_str}".encode("utf-8")).hexdigest()[:10]
            intents.append(
                SpokenIntent(
                    intent_id=f"intent_{h}",
                    intent_type="tool_execution",
                    target_tool=tool_name,
                    tool_arguments=args,
                    confidence=0.98,
                    raw_monologue_segment=match.group(0),
                )
            )

        # 2. Heuristic fast-path patterns in inner-monologue reasoning
        lower_mono = monologue_text.lower()
        if "need to run tests" in lower_mono or "execute cargo test" in lower_mono:
            if not any(i.target_tool == "cargo_test" for i in intents):
                intents.append(
                    SpokenIntent(
                        intent_id="intent_test_runner",
                        intent_type="workspace_action",
                        target_tool="cargo_test",
                        tool_arguments={"package": "all"},
                        confidence=0.85,
                        raw_monologue_segment="heuristic: cargo test intent",
                    )
                )

        if "inspect flamegraph" in lower_mono or "open profiler" in lower_mono:
            if not any(i.target_tool == "profiler_view" for i in intents):
                intents.append(
                    SpokenIntent(
                        intent_id="intent_profiler_inspect",
                        intent_type="workspace_action",
                        target_tool="profiler_view",
                        tool_arguments={"mode": "diff"},
                        confidence=0.90,
                        raw_monologue_segment="heuristic: profiler view intent",
                    )
                )

        return intents

    async def process_dialogue_turn(
        self,
        user_transcript: str,
        monologue_stream: Sequence[str],
        copilot_response: str,
    ) -> DialogueTurn:
        """Processes a complete dialogue turn, executing extracted intents and updating history."""
        self._turn_counter += 1
        self._state = DialogueTurnState.COPILOT_THINKING
        start_time = time.perf_counter()

        full_monologue = "".join(monologue_stream)
        intents = await asyncio.to_thread(self.extract_intents_from_monologue, full_monologue)

        tool_results: list[dict[str, Any]] = []
        if intents and self.config.enable_speculative_tool_dispatch:
            tool_results = await self._dispatch_intents(intents)

        self._state = DialogueTurnState.COPILOT_SPEAKING
        turn_duration = (time.perf_counter() - start_time) * 1000.0

        turn = DialogueTurn(
            turn_id=self._turn_counter,
            user_speech_transcript=user_transcript,
            inner_monologue_text=full_monologue,
            copilot_speech_transcript=copilot_response,
            dispatched_intents=intents,
            tool_results=tool_results,
            turn_duration_ms=round(turn_duration, 2),
        )

        self._history.append(turn)
        if len(self._history) > self.config.max_history_turns:
            self._history.pop(0)

        self._state = DialogueTurnState.IDLE
        return turn

    async def _dispatch_intents(self, intents: Sequence[SpokenIntent]) -> list[dict[str, Any]]:
        """Asynchronously dispatches extracted tool intents to available orchestrators."""
        results: list[dict[str, Any]] = []

        for intent in intents:
            if self._tool_orchestrator and hasattr(self._tool_orchestrator, "invoke_tool"):
                try:
                    res = await self._tool_orchestrator.invoke_tool(
                        server_id="local_workspace",
                        tool_name=intent.target_tool or "default_tool",
                        arguments=intent.tool_arguments,
                    )
                    results.append({
                        "intent_id": intent.intent_id,
                        "status": "success",
                        "output": getattr(res, "output_text", str(res)),
                    })
                except Exception as exc:
                    results.append({
                        "intent_id": intent.intent_id,
                        "status": "error",
                        "error": str(exc),
                    })
            else:
                # Simulated dispatch when running headless or in test harness
                results.append({
                    "intent_id": intent.intent_id,
                    "target_tool": intent.target_tool,
                    "status": "dispatched_speculatively",
                    "arguments": intent.tool_arguments,
                })

        return results

    def get_history(self) -> list[DialogueTurn]:
        """Returns the immutable conversational turn history."""
        return list(self._history)
