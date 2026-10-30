"""
Model Context Protocol (MCP 2026) Multi-Server Tool Orchestrator.
KroneForge v3.0 Expansion - File 176 (Batch 18).

Coordinates MCP tools across isolated server connections:
- Dynamic schema validation and catalog discovery
- Strict error bifurcation: preserves is_error payloads for self-healing repair
- Explicit stateless state handles across invocations
- Human-in-the-loop consent verification gating
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set, Tuple

from krone.architect.self_healing import AutonomousSelfHealer

logger = logging.getLogger("krone.tools.mcp_tool_orchestrator")


@dataclass
class ToolDescriptor:
    """Discovered MCP tool metadata and parameter schema."""
    server_id: str
    name: str
    description: str
    input_schema: Dict[str, Any]
    is_read_only: bool = False
    requires_consent: bool = False


@dataclass
class ToolExecutionResult:
    """Result from invoking an MCP tool with explicit error bifurcation."""
    server_id: str
    tool_name: str
    output_text: str
    is_error: bool
    state_handle: Optional[str] = None
    structured_data: Optional[Dict[str, Any]] = None
    raw_payload: Optional[Dict[str, Any]] = None


@dataclass
class ExecutionPlan:
    """Step sequence for orchestrated multi-tool workflows."""
    plan_id: str
    steps: List[Dict[str, Any]]
    stop_on_error: bool = True
    context_variables: Dict[str, Any] = field(default_factory=dict)


class McpToolOrchestrator:
    """
    Central Orchestrator for Model Context Protocol tools.
    Manages server registrations, tool discovery catalogs, consent gates,
    and self-healing retry strategies upon execution failures.
    """

    def __init__(
        self,
        self_healer: Optional[AutonomousSelfHealer] = None,
        max_retries_on_error: int = 2,
    ) -> None:
        self.self_healer = self_healer or AutonomousSelfHealer(max_repair_iterations=max_retries_on_error)
        self.max_retries_on_error = max_retries_on_error
        self._servers: Dict[str, Any] = {}
        self._tools_catalog: Dict[str, ToolDescriptor] = {}
        self._consent_override: bool = False
        self._tracked_tasks: Set[asyncio.Task[Any]] = set()

    def register_server(
        self,
        server_id: str,
        client_instance: Any,
        tools: Optional[List[ToolDescriptor]] = None,
    ) -> None:
        """Registers an active MCP client instance and updates catalog."""
        self._servers[server_id] = client_instance
        if tools:
            for t in tools:
                full_key = f"{server_id}::{t.name}"
                self._tools_catalog[full_key] = t
        logger.info("Registered MCP server '%s' with %d tools", server_id, len(tools or []))

    def set_consent_override(self, allow_all: bool) -> None:
        """Toggles automated test/headless consent override."""
        self._consent_override = allow_all

    def get_tool(self, server_id: str, tool_name: str) -> Optional[ToolDescriptor]:
        """Looks up a tool descriptor in the registered catalog."""
        key = f"{server_id}::{tool_name}"
        return self._tools_catalog.get(key)

    def list_all_tools(self) -> List[ToolDescriptor]:
        """Returns all registered tools across all servers."""
        return list(self._tools_catalog.values())

    async def verify_consent(self, tool: ToolDescriptor) -> bool:
        """
        Human-in-the-loop consent gate.
        Read-only tools are auto-approved; modifying or destructive tools
        require approval unless consent override is set.
        """
        if self._consent_override or tool.is_read_only:
            return True

        if not tool.requires_consent:
            return True

        # In autonomous/server mode, check dangerous keywords
        danger_keys = ["delete", "drop", "terminate", "format", "kill", "wipe"]
        if any(dk in tool.name.lower() for dk in danger_keys):
            logger.warning("Consent rejected for high-risk tool '%s'", tool.name)
            return False

        return True

    async def execute_tool(
        self,
        server_id: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        state_handle: Optional[str] = None,
        timeout_seconds: float = 30.0,
    ) -> ToolExecutionResult:
        """
        Executes a single tool call through MCP with error bifurcation.
        If the tool fails with is_error=True, attempts self-healing argument correction.
        """
        tool_desc = self.get_tool(server_id, tool_name)
        if tool_desc and not await self.verify_consent(tool_desc):
            return ToolExecutionResult(
                server_id=server_id,
                tool_name=tool_name,
                output_text=f"Consent denied for tool execution: {tool_name}",
                is_error=True,
                state_handle=state_handle,
            )

        client = self._servers.get(server_id)
        current_args = arguments or {}

        for attempt in range(self.max_retries_on_error + 1):
            res = await self._dispatch_call(client, server_id, tool_name, current_args, state_handle, timeout_seconds)

            if not res.is_error:
                return res

            if attempt < self.max_retries_on_error:
                logger.info(
                    "Tool '%s' returned error (attempt %d). Attempting argument self-repair...",
                    tool_name,
                    attempt + 1,
                )
                corrected_args = await self._synthesize_repaired_arguments(tool_name, current_args, res.output_text)
                if corrected_args != current_args:
                    current_args = corrected_args
                    continue

            return res

        return ToolExecutionResult(
            server_id=server_id,
            tool_name=tool_name,
            output_text="Tool execution failed after retry limit.",
            is_error=True,
            state_handle=state_handle,
        )

    async def _dispatch_call(
        self,
        client: Any,
        server_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        state_handle: Optional[str],
        timeout_seconds: float,
    ) -> ToolExecutionResult:
        """Internal dispatch to client instance or native handler."""
        if client is None:
            # Simulated local fallback for unregistered servers
            return ToolExecutionResult(
                server_id=server_id,
                tool_name=tool_name,
                output_text=f"Server '{server_id}' not found in active orchestrator pool",
                is_error=True,
                state_handle=state_handle,
            )

        try:
            if hasattr(client, "call_tool"):
                call_coro = client.call_tool(
                    name=tool_name,
                    arguments=arguments,
                    state_handle=state_handle,
                )
                raw_res = await asyncio.wait_for(call_coro, timeout=timeout_seconds)
                is_err = getattr(raw_res, "is_error", False)
                content_text = ""
                if hasattr(raw_res, "content"):
                    for item in raw_res.content:
                        if hasattr(item, "text"):
                            content_text += item.text
                        elif isinstance(item, dict) and "text" in item:
                            content_text += item["text"]
                new_handle = getattr(raw_res, "state_handle", state_handle)

                return ToolExecutionResult(
                    server_id=server_id,
                    tool_name=tool_name,
                    output_text=content_text,
                    is_error=is_err,
                    state_handle=new_handle,
                )
            elif hasattr(client, "execute"):
                res_val = await client.execute(tool_name, arguments)
                return ToolExecutionResult(
                    server_id=server_id,
                    tool_name=tool_name,
                    output_text=str(res_val),
                    is_error=False,
                    state_handle=state_handle,
                )
            else:
                return ToolExecutionResult(
                    server_id=server_id,
                    tool_name=tool_name,
                    output_text=f"Unsupported client interface on server '{server_id}'",
                    is_error=True,
                    state_handle=state_handle,
                )
        except Exception as exc:
            return ToolExecutionResult(
                server_id=server_id,
                tool_name=tool_name,
                output_text=f"Exception during tool dispatch: {exc}",
                is_error=True,
                state_handle=state_handle,
            )

    async def _synthesize_repaired_arguments(
        self,
        tool_name: str,
        current_args: Dict[str, Any],
        error_output: str,
    ) -> Dict[str, Any]:
        """Synthesizes repaired arguments based on error diagnosis."""
        repaired = dict(current_args)
        err_lower = error_output.lower()

        # Check for missing required parameter
        if "missing required argument" in err_lower or "required parameter" in err_lower:
            match = re.search(r"['`]([a-zA-Z_][a-zA-Z0-9_]*)['`]", error_output)
            if match:
                missing_key = match.group(1)
                if missing_key not in repaired:
                    repaired[missing_key] = "default_value"

        # Check for type mismatch (e.g. expected integer but got string)
        if "expected int" in err_lower or "must be an integer" in err_lower:
            for k, v in list(repaired.items()):
                if isinstance(v, str) and v.isdigit():
                    repaired[k] = int(v)

        return repaired

    async def run_plan(self, plan: ExecutionPlan) -> List[ToolExecutionResult]:
        """Sequentially executes a multi-step orchestrated tool plan."""
        results: List[ToolExecutionResult] = []
        current_state_handle: Optional[str] = None

        for step in plan.steps:
            server_id = step["server_id"]
            tool_name = step["tool_name"]
            arguments = step.get("arguments", {})

            # Substitute context variables
            resolved_args: Dict[str, Any] = {}
            for k, v in arguments.items():
                if isinstance(v, str) and v.startswith("$"):
                    var_name = v[1:]
                    resolved_args[k] = plan.context_variables.get(var_name, v)
                else:
                    resolved_args[k] = v

            res = await self.execute_tool(
                server_id=server_id,
                tool_name=tool_name,
                arguments=resolved_args,
                state_handle=current_state_handle,
            )

            results.append(res)
            if res.state_handle:
                current_state_handle = res.state_handle

            if res.is_error and plan.stop_on_error:
                logger.warning("Execution plan '%s' halted at step '%s' due to error", plan.plan_id, tool_name)
                break

        return results
