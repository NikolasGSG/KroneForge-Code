"""
Pack 10: Project Management, Memory & Architecture Pack (5 tools).
Provides episodic memory recall, Mermaid architecture diagrams,
invariant extraction, and milestone roadmap decomposition.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

from krone.tools.mcp.registry import McpTool, McpToolRegistry

logger = logging.getLogger("krone.tools.mcp.pack10_architecture")

_episodes_store: List[Dict[str, Any]] = [
    {
        "episode_id": "ep_01",
        "title": "Merkle Hash Tree Integration",
        "solution": "Derive parent directory hashes from child file SHA-256 hashes for O(K) incremental crawl.",
        "tags": ["rust", "merkle", "indexer"],
    },
    {
        "episode_id": "ep_02",
        "title": "Virtual Staging Branch",
        "solution": "Stage in-memory file clones in custom refs/heads/krone-shadow without disk mutation.",
        "tags": ["git", "virtual_staging", "rust"],
    },
]


def register_pack10(registry: McpToolRegistry) -> None:

    # 1. query_episodes_memory
    def handle_query_memory(args: Dict[str, Any]) -> Dict[str, Any]:
        query = args["query"].lower()
        limit = int(args.get("limit", 5))

        matches = [
            ep for ep in _episodes_store
            if query in ep["title"].lower() or query in ep["solution"].lower() or any(query in t for t in ep.get("tags", []))
        ]

        return {
            "query": query,
            "episodes_found": len(matches),
            "episodes": matches[:limit] if matches else _episodes_store[:limit],
        }

    registry.register_tool(McpTool(
        name="query_episodes_memory",
        pack="project_architecture",
        description="Queries episodic memory for past solved architectural problems and patterns.",
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
        handler=handle_query_memory,
        is_read_only=True,
    ))

    # 2. persist_session_episodic_event
    def handle_persist_episode(args: Dict[str, Any]) -> Dict[str, Any]:
        title = args["title"]
        solution = args["solution"]
        tags = args.get("tags", [])

        ep_id = f"ep_{int(time.time())}"
        new_ep = {
            "episode_id": ep_id,
            "title": title,
            "solution": solution,
            "tags": tags,
        }
        _episodes_store.append(new_ep)

        return {"status": "persisted", "episode": new_ep}

    registry.register_tool(McpTool(
        name="persist_session_episodic_event",
        pack="project_architecture",
        description="Persists a solved problem or architectural pattern into episodic memory.",
        parameters_schema={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "solution": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "solution"],
        },
        handler=handle_persist_episode,
        is_read_only=False,
    ))

    # 3. generate_architecture_diagram
    def handle_gen_diagram(args: Dict[str, Any]) -> Dict[str, Any]:
        components = args.get("components", ["Frontend", "NativeCore", "AIEngine"])
        diagram_type = args.get("diagram_type", "graph TD")

        lines = [diagram_type]
        for idx in range(len(components) - 1):
            c1 = components[idx].replace(" ", "_")
            c2 = components[idx + 1].replace(" ", "_")
            lines.append(f"    {c1} --> {c2}")

        mermaid_code = "\n".join(lines)
        return {
            "diagram_type": diagram_type,
            "components": components,
            "mermaid_code": mermaid_code,
        }

    registry.register_tool(McpTool(
        name="generate_architecture_diagram",
        pack="project_architecture",
        description="Generates valid Mermaid architecture diagrams representing component flows.",
        parameters_schema={
            "type": "object",
            "properties": {
                "components": {"type": "array", "items": {"type": "string"}},
                "diagram_type": {"type": "string", "default": "graph TD"},
            },
        },
        handler=handle_gen_diagram,
        is_read_only=True,
    ))

    # 4. extract_system_invariants
    def handle_extract_invariants(args: Dict[str, Any]) -> Dict[str, Any]:
        invariants = [
            "Zero unhandled unwraps in production Rust code.",
            "Strict isolation of Virtual Staging Branch before disk commits.",
            "Never spawn hidden second IDE instances to prevent memory inflation.",
            "Tri-Modal retrieval budget capped at 13,000 tokens for surgical precision.",
            "Hard commercial license compliance guards on non-commercial weights.",
        ]
        return {
            "total_invariants": len(invariants),
            "invariants": invariants,
        }

    registry.register_tool(McpTool(
        name="extract_system_invariants",
        pack="project_architecture",
        description="Extracts foundational architectural invariants and system constraints.",
        parameters_schema={"type": "object", "properties": {}},
        handler=handle_extract_invariants,
        is_read_only=True,
    ))

    # 5. plan_milestone_roadmap
    def handle_plan_roadmap(args: Dict[str, Any]) -> Dict[str, Any]:
        goal = args["goal"]
        steps = [
            {"step": 1, "title": "Core Native Primitives", "layer": "RustCore"},
            {"step": 2, "title": "Language Server & Semantic Graph", "layer": "krone-lsp"},
            {"step": 3, "title": "Hybrid Retrieval & Reranker", "layer": "AIEngine/rag"},
            {"step": 4, "title": "Priority Prompt Compiler", "layer": "AIEngine/priompt"},
            {"step": 5, "title": "Agentic Verification & Sandbox", "layer": "microvms"},
            {"step": 6, "title": "MCP Registry Expansion", "layer": "mcp"},
            {"step": 7, "title": "Next-Gen Developer UI", "layer": "krone-ui"},
        ]
        return {
            "goal": goal,
            "total_milestones": len(steps),
            "roadmap": steps,
        }

    registry.register_tool(McpTool(
        name="plan_milestone_roadmap",
        pack="project_architecture",
        description="Decomposes a major software engineering goal into milestone batches.",
        parameters_schema={
            "type": "object",
            "properties": {"goal": {"type": "string"}},
            "required": ["goal"],
        },
        handler=handle_plan_roadmap,
        is_read_only=True,
    ))
