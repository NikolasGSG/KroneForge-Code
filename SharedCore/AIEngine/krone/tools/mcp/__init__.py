"""
Model Context Protocol (MCP) Multi-Domain Tool Registry.
Comprehensive local-first registry across all 10 domain packs (65 tools).
"""

from __future__ import annotations

from krone.tools.mcp.registry import McpCallResult, McpTool, McpToolRegistry
from krone.tools.mcp.pack1_ast_refactor import register_pack1
from krone.tools.mcp.pack2_git_vcs import register_pack2
from krone.tools.mcp.pack3_lsp_compiler import register_pack3
from krone.tools.mcp.pack4_db_vector import register_pack4
from krone.tools.mcp.pack5_microvm_runtime import register_pack5
from krone.tools.mcp.pack6_testing_fuzzing import register_pack6
from krone.tools.mcp.pack7_web_docs import register_pack7
from krone.tools.mcp.pack8_frontend_ui import register_pack8
from krone.tools.mcp.pack9_observability_security import register_pack9
from krone.tools.mcp.pack10_project_architecture import register_pack10

_default_registry: McpToolRegistry | None = None


def get_default_registry() -> McpToolRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = McpToolRegistry()
        register_pack1(_default_registry)
        register_pack2(_default_registry)
        register_pack3(_default_registry)
        register_pack4(_default_registry)
        register_pack5(_default_registry)
        register_pack6(_default_registry)
        register_pack7(_default_registry)
        register_pack8(_default_registry)
        register_pack9(_default_registry)
        register_pack10(_default_registry)
    return _default_registry


def execute_mcp_tool(name: str, arguments: dict) -> McpCallResult:
    return get_default_registry().execute_tool(name, arguments)


def list_mcp_tools(pack: str | None = None) -> list[dict]:
    return get_default_registry().list_tools(pack=pack)
