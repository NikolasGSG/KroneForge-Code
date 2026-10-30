"""
KroneForge v2.0 - Dynamic OpenAPI Spec Ingestion & Tool Client Generator
Feature Reference: Feature 104 (Dynamic OpenAPI Spec Ingestion & Tool Client Generator)

Parses OpenAPI 3.x and Swagger specifications, extracts endpoints, generates
JSON-schema tool declarations, and dispatches dynamic HTTP client calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("krone.tools.openapi_client")


class OpenApiParseError(Exception):
    """Raised when an OpenAPI document is invalid or unsupported."""
    pass


class ToolInvocationError(Exception):
    """Raised when a dynamic tool API call fails."""
    pass


@dataclass
class DynamicToolParameter:
    name: str
    in_location: str  # "path", "query", "header", "body"
    required: bool
    data_type: str
    description: str


@dataclass
class DynamicApiTool:
    tool_name: str
    description: str
    http_method: str
    path_template: str
    base_url: str
    parameters: List[DynamicToolParameter] = field(default_factory=list)
    request_body_schema: Optional[Dict[str, Any]] = None

    def to_tool_schema(self) -> Dict[str, Any]:
        """Converts to standard function declaration schema for LLM tool use."""
        properties: Dict[str, Any] = {}
        required: List[str] = []

        for p in self.parameters:
            properties[p.name] = {
                "type": p.data_type,
                "description": f"[{p.in_location}] {p.description}",
            }
            if p.required:
                required.append(p.name)

        if self.request_body_schema:
            properties["request_body"] = {
                "type": "object",
                "description": "Request body JSON payload",
                **self.request_body_schema,
            }

        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


class OpenApiClientGenerator:
    """
    Parses OpenAPI 3.x specifications and synthesizes dynamic agent tool clients.
    """

    def __init__(self, default_timeout_sec: float = 15.0) -> None:
        self.default_timeout_sec = default_timeout_sec

    def parse_spec(self, spec_content: str | Dict[str, Any]) -> List[DynamicApiTool]:
        """Parses an OpenAPI JSON specification string or dict into DynamicApiTool instances."""
        if isinstance(spec_content, str):
            try:
                spec = json.loads(spec_content)
            except json.JSONDecodeError as e:
                raise OpenApiParseError(f"Failed to decode OpenAPI JSON: {e}") from e
        else:
            spec = spec_content

        base_url = "http://localhost:8000"
        servers = spec.get("servers", [])
        if servers and isinstance(servers, list):
            base_url = servers[0].get("url", base_url)

        paths = spec.get("paths", {})
        tools: List[DynamicApiTool] = []

        for path, path_item in paths.items():
            if not isinstance(path_item, dict):
                continue

            for method in ("get", "post", "put", "delete", "patch"):
                if method not in path_item:
                    continue

                op = path_item[method]
                op_id = op.get("operationId")
                if not op_id:
                    # Synthesize name: e.g. get_api_v1_users
                    clean_path = re.sub(r"[\{\}/]", "_", path).strip("_")
                    op_id = f"{method}_{clean_path}"

                tool_name = re.sub(r"[^a-zA-Z0-9_]", "_", op_id)
                summary = op.get("summary") or op.get("description") or f"{method.upper()} {path}"

                params: List[DynamicToolParameter] = []
                for p_def in op.get("parameters", []):
                    schema = p_def.get("schema", {})
                    params.append(
                        DynamicToolParameter(
                            name=p_def["name"],
                            in_location=p_def.get("in", "query"),
                            required=p_def.get("required", False),
                            data_type=schema.get("type", "string"),
                            description=p_def.get("description", ""),
                        )
                    )

                body_schema = None
                req_body = op.get("requestBody", {})
                content = req_body.get("content", {})
                if "application/json" in content:
                    body_schema = content["application/json"].get("schema")

                tool = DynamicApiTool(
                    tool_name=tool_name,
                    description=summary,
                    http_method=method.upper(),
                    path_template=path,
                    base_url=base_url,
                    parameters=params,
                    request_body_schema=body_schema,
                )
                tools.append(tool)

        logger.info("Successfully synthesized %d dynamic API tools from OpenAPI spec", len(tools))
        return tools

    async def invoke_tool(
        self,
        tool: DynamicApiTool,
        arguments: Dict[str, Any],
        custom_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Dispatches dynamic HTTP call based on tool definition and arguments."""
        def _invoke_sync() -> Dict[str, Any]:
            resolved_path = tool.path_template
            query_params: Dict[str, str] = {}
            headers = {"Accept": "application/json", **(custom_headers or {})}

            # Populate path and query parameters
            for p in tool.parameters:
                val = arguments.get(p.name)
                if val is None:
                    continue

                if p.in_location == "path":
                    resolved_path = resolved_path.replace(f"{{{p.name}}}", str(val))
                elif p.in_location == "query":
                    query_params[p.name] = str(val)
                elif p.in_location == "header":
                    headers[p.name] = str(val)

            full_url = urllib.parse.urljoin(tool.base_url, resolved_path)
            if query_params:
                full_url += "?" + urllib.parse.urlencode(query_params)

            req_body_bytes = None
            if "request_body" in arguments:
                req_body_bytes = json.dumps(arguments["request_body"]).encode("utf-8")
                headers["Content-Type"] = "application/json"

            req = urllib.request.Request(
                full_url,
                data=req_body_bytes,
                headers=headers,
                method=tool.http_method,
            )

            try:
                with urllib.request.urlopen(req, timeout=self.default_timeout_sec) as resp:
                    status_code = resp.status
                    resp_bytes = resp.read()

                try:
                    data = json.loads(resp_bytes.decode("utf-8"))
                except Exception:
                    data = {"raw_response": resp_bytes.decode("utf-8", errors="replace")}

                return {"status": status_code, "data": data}
            except Exception as e:
                raise ToolInvocationError(f"HTTP call to {full_url} failed: {e}") from e

        return await asyncio.to_thread(_invoke_sync)
