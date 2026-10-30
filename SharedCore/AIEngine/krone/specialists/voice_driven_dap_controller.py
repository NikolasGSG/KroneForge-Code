"""Voice-Driven DAP Controller for Hands-Free Time-Travel Debugging.

Translates natural language voice utterances into deterministic Debug Adapter Protocol (DAP)
and Record-and-Replay (rr) commands, including reverse stepping and flame-graph navigation.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Final, Sequence


class DapActionType(str, Enum):
    """Categorization of DAP and time-travel debugging actions."""

    STEP_OVER = "step_over"
    STEP_INTO = "step_into"
    STEP_OUT = "step_out"
    CONTINUE = "continue"
    PAUSE = "pause"
    REVERSE_STEP = "reverse_step"
    REVERSE_CONTINUE = "reverse_continue"
    SET_WATCHPOINT = "set_watchpoint"
    INSPECT_VARIABLE = "inspect_variable"
    OPEN_FLAMEGRAPH_HOTSPOT = "open_flamegraph_hotspot"
    RESTART = "restart"
    TERMINATE = "terminate"


@dataclass(frozen=True)
class DapVoiceCommand:
    """Resolved DAP command parsed from spoken speech."""

    raw_utterance: str
    action_type: DapActionType
    dap_method: str
    arguments: dict[str, Any]
    is_time_travel: bool
    requires_confirmation: bool
    confidence: float


class VoiceDrivenDapController:
    """Autonomous interpreter executing spoken debugging commands."""

    WATCHPOINT_REGEX: Final[re.Pattern[str]] = re.compile(
        r'(?:watch|set watchpoint on|break on change of)\s+([a-zA-Z_][a-zA-Z0-9_]*)',
        re.IGNORECASE,
    )
    INSPECT_REGEX: Final[re.Pattern[str]] = re.compile(
        r'(?:inspect|print|value of|what is)\s+([a-zA-Z_][a-zA-Z0-9_]*)',
        re.IGNORECASE,
    )

    async def parse_command(self, utterance: str) -> DapVoiceCommand:
        """Asynchronously parses a spoken audio utterance into a DAP command."""
        return await asyncio.to_thread(self._parse_sync, utterance)

    def _parse_sync(self, utterance: str) -> DapVoiceCommand:
        u = utterance.strip().lower()

        # 1. Reverse debugging commands (Record-and-Replay time-travel)
        if any(p in u for p in ("reverse step", "step back", "step backward")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.REVERSE_STEP,
                dap_method="reverseContinue",
                arguments={"singleStep": True},
                is_time_travel=True,
                requires_confirmation=False,
                confidence=0.98,
            )

        if any(p in u for p in ("rewind", "run backward", "reverse continue")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.REVERSE_CONTINUE,
                dap_method="reverseContinue",
                arguments={"singleStep": False},
                is_time_travel=True,
                requires_confirmation=False,
                confidence=0.96,
            )

        # 2. Forward stepping commands
        if any(p in u for p in ("step over", "next line", "step forward")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.STEP_OVER,
                dap_method="next",
                arguments={"granularity": "statement"},
                is_time_travel=False,
                requires_confirmation=False,
                confidence=0.99,
            )

        if any(p in u for p in ("step into", "step in", "enter function")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.STEP_INTO,
                dap_method="stepIn",
                arguments={"targetId": 0},
                is_time_travel=False,
                requires_confirmation=False,
                confidence=0.97,
            )

        if any(p in u for p in ("step out", "finish function", "step upward")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.STEP_OUT,
                dap_method="stepOut",
                arguments={},
                is_time_travel=False,
                requires_confirmation=False,
                confidence=0.95,
            )

        # 3. Execution state commands
        if any(p in u for p in ("continue", "resume", "play")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.CONTINUE,
                dap_method="continue",
                arguments={},
                is_time_travel=False,
                requires_confirmation=False,
                confidence=0.95,
            )

        if any(p in u for p in ("pause", "halt", "break", "suspend")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.PAUSE,
                dap_method="pause",
                arguments={},
                is_time_travel=False,
                requires_confirmation=False,
                confidence=0.94,
            )

        # 4. Watchpoints and Variable Inspection
        watch_match = self.WATCHPOINT_REGEX.search(u)
        if watch_match:
            var_name = watch_match.group(1)
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.SET_WATCHPOINT,
                dap_method="setDataBreakpoints",
                arguments={"variable": var_name, "accessType": "write"},
                is_time_travel=True,
                requires_confirmation=False,
                confidence=0.92,
            )

        inspect_match = self.INSPECT_REGEX.search(u)
        if inspect_match:
            var_name = inspect_match.group(1)
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.INSPECT_VARIABLE,
                dap_method="evaluate",
                arguments={"expression": var_name, "context": "hover"},
                is_time_travel=False,
                requires_confirmation=False,
                confidence=0.90,
            )

        # 5. Profiling navigation
        if any(p in u for p in ("flamegraph", "hotspot", "profile")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.OPEN_FLAMEGRAPH_HOTSPOT,
                dap_method="custom_profiler/openHotspot",
                arguments={"view": "differential_flamegraph"},
                is_time_travel=False,
                requires_confirmation=False,
                confidence=0.91,
            )

        # 6. Destructive actions requiring confirmation
        if any(p in u for p in ("terminate", "kill session", "stop debugging")):
            return DapVoiceCommand(
                raw_utterance=utterance,
                action_type=DapActionType.TERMINATE,
                dap_method="terminate",
                arguments={"restart": False},
                is_time_travel=False,
                requires_confirmation=True,
                confidence=0.97,
            )

        # Default fallback: evaluate utterance expression
        return DapVoiceCommand(
            raw_utterance=utterance,
            action_type=DapActionType.INSPECT_VARIABLE,
            dap_method="evaluate",
            arguments={"expression": utterance},
            is_time_travel=False,
            requires_confirmation=False,
            confidence=0.70,
        )

    async def execute_command(
        self,
        cmd: DapVoiceCommand,
        dap_client: Any | None = None,
    ) -> dict[str, Any]:
        """Executes the DAP command on the active debugger session."""
        if cmd.requires_confirmation:
            return {
                "executed": False,
                "status": "confirmation_required",
                "message": f"Action '{cmd.action_type.value}' requires verbal or interactive user confirmation.",
                "command": cmd.dap_method,
            }

        if dap_client and hasattr(dap_client, "send_request"):
            try:
                res = await dap_client.send_request(cmd.dap_method, cmd.arguments)
                return {
                    "executed": True,
                    "status": "success",
                    "result": res,
                    "method": cmd.dap_method,
                }
            except Exception as exc:
                return {
                    "executed": False,
                    "status": "dap_error",
                    "error": str(exc),
                    "method": cmd.dap_method,
                }

        # Simulated execution for headless/testing
        return {
            "executed": True,
            "status": "simulated_success",
            "action": cmd.action_type.value,
            "dap_method": cmd.dap_method,
            "arguments": cmd.arguments,
            "is_time_travel": cmd.is_time_travel,
        }
