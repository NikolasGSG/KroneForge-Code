"""
Terminal Interceptor & Autonomous Diagnostic Engine for KroneForge.
Monitors IDE stderr output, applies fast-path error signature matching,
and leverages local LLMs for context-aware shell remediation with safety grading.
"""

import asyncio
import logging
import platform
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MAX_STDERR_CHARS = 4096
MAX_CONTEXT_CHARS = 4096


class TerminalInterceptor:
    """
    Monitors stderr output from the IDE terminal and provides actionable fixes.
    Evaluates regex error signatures first (fast path) before offloading to local LLM.
    """

    # Structured fast-path signatures mapping error patterns to cross-platform fixes
    ERROR_SIGNATURES: List[Dict[str, Any]] = [
        {
            "pattern": re.compile(r"(?:ModuleNotFoundError|No module named)\s+['\"]?([a-zA-Z0-9_\-]+)['\"]?", re.IGNORECASE),
            "command_posix": "pip install {0}",
            "command_win": "pip install {0}",
            "explanation": "Python module '{0}' is not installed in the active environment.",
            "safety": "mutating",
        },
        {
            "pattern": re.compile(r"(?:Cannot find module|MODULE_NOT_FOUND)\s+['\"]?([a-zA-Z0-9_\-@/]+)['\"]?", re.IGNORECASE),
            "command_posix": "npm install {0}",
            "command_win": "npm install {0}",
            "explanation": "Node.js dependency '{0}' is missing from package.json/node_modules.",
            "safety": "mutating",
        },
        {
            "pattern": re.compile(r"permission denied.*?['\"]?([^'\"\s\n]+)['\"]?", re.IGNORECASE),
            "command_posix": "chmod +x {0}",
            "command_win": "icacls \"{0}\" /grant \"%USERNAME%\":F",
            "explanation": "Execution permission denied for '{0}'.",
            "safety": "mutating",
        },
        {
            "pattern": re.compile(r"port\s+(\d+)\s+is already in use", re.IGNORECASE),
            "command_posix": "kill -9 $(lsof -t -i:{0})",
            "command_win": "Stop-Process -Id (Get-NetTCPConnection -LocalPort {0}).OwningProcess -Force",
            "explanation": "Network port {0} is currently blocked by an active process.",
            "safety": "destructive",
        },
    ]

    def _classify_safety(self, command: str) -> str:
        """Categorizes command risk based on potential side effects."""
        cmd_lower = command.lower()
        destructive_patterns = [
            r"\brm\s+-rf\b",
            r"\bdrop\s+database\b",
            r"\bformat\b",
            r"\bkill\s+-9\b",
            r"\bstop-process\b",
            r"\bdel\s+/[fqs]\b",
            r"\bshred\b",
        ]
        for pattern in destructive_patterns:
            if re.search(pattern, cmd_lower):
                return "destructive"

        mutating_patterns = [r"\binstall\b", r"\badd\b", r"\bupdate\b", r"\bchmod\b", r"\bicacls\b", r"\bmkdir\b"]
        for pattern in mutating_patterns:
            if re.search(pattern, cmd_lower):
                return "mutating"

        return "safe"

    def _fast_path_match(self, error_output: str) -> Optional[Dict[str, Any]]:
        """Checks predefined error signatures for sub-millisecond diagnosis."""
        is_windows = platform.system() == "Windows"
        for sig in self.ERROR_SIGNATURES:
            match = sig["pattern"].search(error_output)
            if match:
                matched_arg = match.group(1) if match.groups() else ""
                template = sig["command_win"] if is_windows else sig["command_posix"]
                cmd = template.format(matched_arg)
                explanation = sig["explanation"].format(matched_arg)
                return {
                    "error_summary": f"Detected: {explanation[:80]}",
                    "explanation": explanation,
                    "suggested_command": cmd,
                    "safety": sig.get("safety", "mutating"),
                    "confidence": 0.95,
                    "source": "signature_match",
                }
        return None

    async def analyze_stderr(self, error_output: str, context: str) -> Dict[str, Any]:
        """
        Parses stack traces and compiler errors, then formulates a platform-appropriate command to fix them.
        """
        bounded_error = (error_output or "")[:MAX_STDERR_CHARS].strip()
        bounded_context = (context or "")[:MAX_CONTEXT_CHARS].strip()

        if not bounded_error:
            return {
                "error_summary": "Empty stderr",
                "explanation": "No error output provided for analysis.",
                "suggested_command": "echo 'No error to diagnose'",
                "safety": "safe",
                "confidence": 0.0,
                "source": "noop",
            }

        # 1. Fast path: Signature regex match
        fast_result = self._fast_path_match(bounded_error)
        if fast_result:
            logger.info("Terminal error resolved via fast-path signature match: %s", fast_result["error_summary"])
            return fast_result

        # 2. Local LLM diagnostic completion
        is_windows = platform.system() == "Windows"
        shell_type = "PowerShell / cmd.exe" if is_windows else "Bash / Zsh"

        logger.info("Analyzing terminal error output via LLM (Shell target: %s)...", shell_type)
        from krone.models.local_llm import LocalSwarmLLM

        llm = LocalSwarmLLM.get_instance()

        prompt = (
            f"You are a terminal copilot. Analyze the following developer terminal error and provide a concise fix.\n"
            f"Target Operating System Shell: {shell_type}\n\n"
            f"Error Context:\n{bounded_context}\n\n"
            f"Error Output:\n{bounded_error}\n\n"
            f"Provide a clear error summary, explanation, and a single executable {shell_type} command."
        )

        schema = {
            "type": "object",
            "properties": {
                "error_summary": {"type": "string"},
                "explanation": {"type": "string"},
                "suggested_command": {"type": "string"},
            },
            "required": ["error_summary", "explanation", "suggested_command"],
        }

        try:
            # Offload LLM completion to worker thread to prevent event-loop freeze
            data = await asyncio.to_thread(
                llm.structured_completion,
                [{"role": "user", "content": prompt}],
                schema,
            )
        except Exception as e:
            logger.error("Structured completion failed during terminal diagnosis: %s", e, exc_info=True)
            data = {
                "error_summary": "Diagnostic Inference Unavailable",
                "explanation": "Could not automatically determine an actionable quick-fix.",
                "suggested_command": "echo 'Inspect error output manually'",
            }

        suggested_cmd = data.get("suggested_command", "echo 'Error'").strip()
        safety = self._classify_safety(suggested_cmd)

        return {
            "error_summary": data.get("error_summary", "Diagnostic Failed"),
            "explanation": data.get("explanation", "No explanation available."),
            "suggested_command": suggested_cmd,
            "safety": safety,
            "confidence": 0.85 if data.get("error_summary") != "Diagnostic Inference Unavailable" else 0.20,
            "source": "llm_completion",
        }


terminal_instance = TerminalInterceptor()
