"""
Model Context Protocol (MCP) Tool Registry.
Manages tool schemas, input validation, and execution across all 10 domain packs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("krone.tools.mcp.registry")


@dataclass
class McpTool:
    name: str
    pack: str
    description: str
    parameters_schema: Dict[str, Any]
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]
    is_read_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "pack": self.pack,
            "description": self.description,
            "parameters_schema": self.parameters_schema,
            "is_read_only": self.is_read_only,
        }


@dataclass
class McpCallResult:
    tool_name: str
    success: bool
    data: Any
    error: Optional[str] = None
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class McpToolRegistry:
    """
    Central local-first MCP Tool Registry.
    Validates arguments and coordinates execution across all registered domain packs.
    """

    def __init__(self) -> None:
        self.tools: Dict[str, McpTool] = {}

    def register_tool(self, tool: McpTool) -> None:
        self.tools[tool.name] = tool
        logger.debug(f"Registered MCP tool: {tool.name} in pack: {tool.pack}")

    def get_tool(self, name: str) -> Optional[McpTool]:
        return self.tools.get(name)

    def list_tools(self, pack: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns schemas of registered tools, optionally filtered by pack."""
        return [
            t.to_dict()
            for t in self.tools.values()
            if pack is None or t.pack == pack
        ]

    def execute_tool(self, name: str, arguments: Dict[str, Any]) -> McpCallResult:
        """
        Executes an MCP tool with schema checking and timing instrumentation.
        """
        tool = self.tools.get(name)
        if not tool:
            return McpCallResult(
                tool_name=name,
                success=False,
                data=None,
                error=f"MCP tool '{name}' not found in registry.",
                duration_ms=0.0,
            )

        # Validate required parameters
        schema = tool.parameters_schema
        required = schema.get("required", [])
        for req in required:
            if req not in arguments:
                return McpCallResult(
                    tool_name=name,
                    success=False,
                    data=None,
                    error=f"Missing required parameter '{req}' for tool '{name}'.",
                    duration_ms=0.0,
                )

        start_t = time.perf_counter()
        try:
            output = tool.handler(arguments)
            duration = (time.perf_counter() - start_t) * 1000.0
            return McpCallResult(
                tool_name=name,
                success=True,
                data=output,
                error=None,
                duration_ms=round(duration, 2),
            )
        except Exception as e:
            duration = (time.perf_counter() - start_t) * 1000.0
            logger.error(f"Error executing MCP tool '{name}': {e}", exc_info=True)
            return McpCallResult(
                tool_name=name,
                success=False,
                data=None,
                error=str(e),
                duration_ms=round(duration, 2),
            )

    def export_openai_tools(self) -> List[Dict[str, Any]]:
        """Exports all tools in OpenAI function calling schema format."""
        openai_tools = []
        for t in self.tools.values():
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters_schema,
                },
            })
        return openai_tools
