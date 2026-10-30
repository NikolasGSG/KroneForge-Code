"""
FastAPI Router for Model Context Protocol (MCP) Multi-Domain Tool Registry.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from krone.tools.mcp import get_default_registry, McpCallResult

logger = logging.getLogger("krone.routers.mcp_router")

router = APIRouter(prefix="/api/mcp", tags=["Model Context Protocol (MCP)"])


class ExecuteToolRequest(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


@router.get("/tools")
def list_tools_endpoint(pack: Optional[str] = Query(None, description="Filter by domain pack")):
    """Returns schemas for all registered MCP tools or a specific domain pack."""
    reg = get_default_registry()
    tools = reg.list_tools(pack=pack)
    return {
        "total_tools": len(tools),
        "pack_filter": pack,
        "tools": tools,
    }


@router.get("/packs")
def list_packs_endpoint():
    """Lists all 10 domain packs with tool counts and capabilities."""
    reg = get_default_registry()
    pack_counts: Dict[str, int] = {}
    for tool in reg.tools.values():
        pack_counts[tool.pack] = pack_counts.get(tool.pack, 0) + 1

    return {
        "total_packs": len(pack_counts),
        "total_tools": len(reg.tools),
        "packs": [
            {"pack_id": pid, "tool_count": count}
            for pid, count in sorted(pack_counts.items())
        ],
    }


@router.post("/execute")
def execute_tool_endpoint(req: ExecuteToolRequest):
    """Executes an MCP tool by name with arguments."""
    reg = get_default_registry()
    result: McpCallResult = reg.execute_tool(req.tool_name, req.arguments)
    if not result.success and "not found" in (result.error or ""):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=result.error)
    return result.to_dict()


@router.get("/openai_schemas")
def get_openai_schemas_endpoint():
    """Exports all registered MCP tools formatted as OpenAI function definitions."""
    reg = get_default_registry()
    return {"tools": reg.export_openai_tools()}
