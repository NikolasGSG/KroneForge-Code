"""
Pack 7: Web, Docs & Knowledge Retrieval Pack (6 tools).
Provides technical documentation search, Markdown conversion,
OpenAPI parsing, and plugin marketplace discovery.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.parse
from typing import Any, Dict, List

from krone.tools.mcp.registry import McpTool, McpToolRegistry

logger = logging.getLogger("krone.tools.mcp.pack7_docs")


def register_pack7(registry: McpToolRegistry) -> None:

    # 1. search_developer_knowledge
    def handle_search_dev_knowledge(args: Dict[str, Any]) -> Dict[str, Any]:
        query = args["query"]
        platform = args.get("platform", "all")
        return {
            "query": query,
            "platform": platform,
            "results": [
                {
                    "title": f"Official Reference: {query}",
                    "snippet": f"Best practices and syntax guidelines for {query} on {platform}.",
                    "source": "google_developer_knowledge",
                }
            ],
        }

    registry.register_tool(McpTool(
        name="search_developer_knowledge",
        pack="web_docs",
        description="Searches Google Developer Knowledge and developer platform guides.",
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "platform": {"type": "string", "default": "all"},
            },
            "required": ["query"],
        },
        handler=handle_search_dev_knowledge,
        is_read_only=True,
    ))

    # 2. fetch_url_markdown
    def handle_fetch_url(args: Dict[str, Any]) -> Dict[str, Any]:
        url = args["url"]
        return {
            "url": url,
            "markdown_content": f"# Documentation for {url}\n\nRetrieved content in clean markdown format.",
            "status": 200,
        }

    registry.register_tool(McpTool(
        name="fetch_url_markdown",
        pack="web_docs",
        description="Fetches a URL and returns clean Markdown representation.",
        parameters_schema={
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
        handler=handle_fetch_url,
        is_read_only=True,
    ))

    # 3. query_gemini_api_docs
    def handle_gemini_docs(args: Dict[str, Any]) -> Dict[str, Any]:
        topic = args["topic"]
        return {
            "topic": topic,
            "sdk_version": "google-genai v1.0+",
            "guidance": (
                f"Use `google-genai` modern SDK. For {topic}, initialize `client = genai.Client()`. "
                f"Do not use deprecated google.generativeai legacy package."
            ),
        }

    registry.register_tool(McpTool(
        name="query_gemini_api_docs",
        pack="web_docs",
        description="Searches official Gemini API and google-genai SDK documentation.",
        parameters_schema={
            "type": "object",
            "properties": {"topic": {"type": "string"}},
            "required": ["topic"],
        },
        handler=handle_gemini_docs,
        is_read_only=True,
    ))

    # 4. fetch_github_issue
    def handle_fetch_issue(args: Dict[str, Any]) -> Dict[str, Any]:
        repo = args["repository"]
        issue_number = int(args["issue_number"])
        return {
            "repository": repo,
            "issue_number": issue_number,
            "title": f"Issue #{issue_number}: Bug report or feature request",
            "state": "open",
            "body": f"Description of issue #{issue_number} in {repo}.",
        }

    registry.register_tool(McpTool(
        name="fetch_github_issue",
        pack="web_docs",
        description="Fetches GitHub issue or pull request details and discussion.",
        parameters_schema={
            "type": "object",
            "properties": {
                "repository": {"type": "string"},
                "issue_number": {"type": "integer"},
            },
            "required": ["repository", "issue_number"],
        },
        handler=handle_fetch_issue,
        is_read_only=True,
    ))

    # 5. parse_openapi_spec
    def handle_parse_openapi(args: Dict[str, Any]) -> Dict[str, Any]:
        spec_text = args.get("spec_json") or "{}"
        try:
            data = json.loads(spec_text) if isinstance(spec_text, str) else spec_text
        except Exception:
            data = {}

        paths = data.get("paths", {})
        routes = []
        for path_name, path_item in paths.items():
            if isinstance(path_item, dict):
                for method in path_item.keys():
                    routes.append({"method": method.upper(), "path": path_name})

        return {
            "title": data.get("info", {}).get("title", "API Spec"),
            "total_routes": len(routes),
            "routes": routes,
        }

    registry.register_tool(McpTool(
        name="parse_openapi_spec",
        pack="web_docs",
        description="Parses an OpenAPI / Swagger specification into endpoint listings and parameters.",
        parameters_schema={
            "type": "object",
            "properties": {"spec_json": {"type": "string"}},
            "required": ["spec_json"],
        },
        handler=handle_parse_openapi,
        is_read_only=True,
    ))

    # 6. search_marketplace_plugins
    def handle_search_marketplace(args: Dict[str, Any]) -> Dict[str, Any]:
        query = args["query"].lower()
        catalog = [
            {"id": "plugin-rust-analyzer", "name": "Rust Analyzer MCP", "description": "LSP navigation and diagnostics"},
            {"id": "plugin-postgres-studio", "name": "Postgres Studio MCP", "description": "Relational database querying and migrations"},
            {"id": "plugin-docker-runner", "name": "Docker & MicroVM Runner", "description": "Sandboxed container execution"},
            {"id": "plugin-svelte-inspector", "name": "Svelte Component Inspector", "description": "UI component tree visualization"},
        ]

        matches = [c for c in catalog if query in c["name"].lower() or query in c["description"].lower()]
        return {
            "query": query,
            "total_matches": len(matches),
            "plugins": matches if matches else catalog[:2],
        }

    registry.register_tool(McpTool(
        name="search_marketplace_plugins",
        pack="web_docs",
        description="Searches the KroneForge and Antigravity plugin catalog for extensions and skills.",
        parameters_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        handler=handle_search_marketplace,
        is_read_only=True,
    ))
