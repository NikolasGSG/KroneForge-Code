"""
Unit Tests for MCP Domain Packs 6–10 (29 tools) & MCP Router.
"""

import pytest

from krone.tools.mcp import (
    get_default_registry,
    execute_mcp_tool,
    list_mcp_tools,
)
from routers.mcp_router import (
    list_tools_endpoint,
    list_packs_endpoint,
    execute_tool_endpoint,
    get_openai_schemas_endpoint,
    ExecuteToolRequest,
)


def test_full_registry_scale():
    reg = get_default_registry()
    tools = reg.list_tools()
    # 10 packs: 8 + 8 + 7 + 7 + 6 + 6 + 6 + 5 + 5 + 5 = 63 tools (>60 specialized tools)!
    assert len(tools) == 63

    # Check pack list endpoint
    packs_res = list_packs_endpoint()
    assert packs_res["total_packs"] == 10
    assert packs_res["total_tools"] == 63


def test_pack6_testing_fuzzing():
    # 1. generate_unit_tests
    res_gen = execute_mcp_tool("generate_unit_tests", {
        "file_path": "src/math.rs",
        "target_symbol": "calculate_hash",
    })
    assert res_gen.success is True
    assert "test_calculate_hash_nominal" in res_gen.data["generated_test_code"]

    # 2. fuzz_function_inputs
    res_fuzz = execute_mcp_tool("fuzz_function_inputs", {
        "parameter_types": ["int", "string"],
    })
    assert res_fuzz.success is True
    assert res_fuzz.data["total_fuzz_vectors"] > 5

    # 3. mutation_test_hunk
    res_mut = execute_mcp_tool("mutation_test_hunk", {
        "code_snippet": "if count == 0 { return false; }",
    })
    assert res_mut.success is True
    assert res_mut.data["total_mutants"] >= 1

    # 4. verify_invariants_smt
    res_smt = execute_mcp_tool("verify_invariants_smt", {
        "code_snippet": "let y = 100 / 0;",
    })
    assert res_smt.success is True
    assert any(f["status"] == "VIOLATED" for f in res_smt.data["findings"])


def test_pack7_web_docs():
    # 1. search_developer_knowledge
    res_dev = execute_mcp_tool("search_developer_knowledge", {"query": "gcloud run deploy"})
    assert res_dev.success is True
    assert len(res_dev.data["results"]) >= 1

    # 2. parse_openapi_spec
    sample_spec = '{"info": {"title": "Test API"}, "paths": {"/api/items": {"get": {}}}}'
    res_spec = execute_mcp_tool("parse_openapi_spec", {"spec_json": sample_spec})
    assert res_spec.success is True
    assert res_spec.data["total_routes"] == 1
    assert res_spec.data["routes"][0]["method"] == "GET"

    # 3. search_marketplace_plugins
    res_mkt = execute_mcp_tool("search_marketplace_plugins", {"query": "rust"})
    assert res_mkt.success is True
    assert len(res_mkt.data["plugins"]) >= 1


def test_pack8_frontend_ui():
    # 1. inspect_dom_snapshot
    sample_html = '<div id="app" class="flex p-4"><button id="btn-submit">Submit</button></div>'
    res_dom = execute_mcp_tool("inspect_dom_snapshot", {"html_content": sample_html})
    assert res_dom.success is True
    assert "app" in res_dom.data["ids_found"]
    assert "button" in res_dom.data["unique_tags"]

    # 2. measure_cwv_metrics
    res_cwv = execute_mcp_tool("measure_cwv_metrics", {"device": "desktop"})
    assert res_cwv.success is True
    assert res_cwv.data["lcp_rating"] == "GOOD"
    assert res_cwv.data["inp_ms"] < 200.0

    # 3. audit_accessibility_a11y
    bad_html = '<img src="hero.jpg"><button></button>'
    res_a11y = execute_mcp_tool("audit_accessibility_a11y", {"html_content": bad_html})
    assert res_a11y.success is True
    assert res_a11y.data["compliant"] is False
    assert res_a11y.data["total_issues"] == 2


def test_pack9_observability_security():
    # 1. audit_secret_leakage
    leaky_code = 'const AWS_KEY = "AKIA1234567890ABCDEF";\nconst GITHUB = "ghp_1234567890abcdef1234567890abcdef1234";'
    res_sec = execute_mcp_tool("audit_secret_leakage", {"content": leaky_code})
    assert res_sec.success is True
    assert res_sec.data["has_leaks"] is True
    assert res_sec.data["findings_count"] >= 2

    # 2. profile_cpu_flamegraph
    res_prof = execute_mcp_tool("profile_cpu_flamegraph", {})
    assert res_prof.success is True
    assert len(res_prof.data["top_hotspots"]) >= 1

    # 3. trace_execution_span
    res_tr = execute_mcp_tool("trace_execution_span", {"span_name": "ast_parse_operation"})
    assert res_tr.success is True
    assert res_tr.data["span_name"] == "ast_parse_operation"


def test_pack10_project_architecture():
    # 1. query and persist episodic memory
    res_q = execute_mcp_tool("query_episodes_memory", {"query": "merkle"})
    assert res_q.success is True
    assert len(res_q.data["episodes"]) >= 1

    res_p = execute_mcp_tool("persist_session_episodic_event", {
        "title": "Tri-Model Concurrent Slot Architecture",
        "solution": "Split VRAM into slot 1 (FIM), slot 2 (primary), slot 3 (agent heavy).",
        "tags": ["vram", "llm", "slots"],
    })
    assert res_p.success is True
    assert res_p.data["status"] == "persisted"

    # 2. generate_architecture_diagram
    res_diag = execute_mcp_tool("generate_architecture_diagram", {
        "components": ["Frontend", "RustCore", "AIEngine"],
    })
    assert res_diag.success is True
    assert "Frontend --> RustCore" in res_diag.data["mermaid_code"]

    # 3. extract_system_invariants
    res_inv = execute_mcp_tool("extract_system_invariants", {})
    assert res_inv.success is True
    assert res_inv.data["total_invariants"] >= 4

    # 4. plan_milestone_roadmap
    res_road = execute_mcp_tool("plan_milestone_roadmap", {"goal": "Next-Gen AI IDE"})
    assert res_road.success is True
    assert res_road.data["total_milestones"] == 7


def test_mcp_router_endpoints():
    # 1. List tools endpoint
    tools_res = list_tools_endpoint(pack="core_file_ast")
    assert tools_res["total_tools"] == 8

    # 2. Execute tool endpoint
    exec_res = execute_tool_endpoint(
        ExecuteToolRequest(
            tool_name="measure_cwv_metrics",
            arguments={"device": "mobile"},
        )
    )
    assert exec_res["success"] is True
    assert exec_res["data"]["target_device"] == "mobile"

    # 3. OpenAI schemas endpoint
    schema_res = get_openai_schemas_endpoint()
    assert len(schema_res["tools"]) == 63
