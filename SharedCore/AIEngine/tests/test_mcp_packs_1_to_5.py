"""
Unit Tests for MCP Domain Packs 1–5 (36 tools).
"""

import os
import tempfile
import pytest

from krone.tools.mcp import (
    get_default_registry,
    execute_mcp_tool,
    list_mcp_tools,
    McpToolRegistry,
)


def test_mcp_registry_initialization():
    reg = get_default_registry()
    tools = reg.list_tools()
    # Packs 1 to 5 contain 36 tools; total registry contains all 10 packs (63 tools)
    assert len(tools) >= 36

    # Verify all first 5 packs exist
    packs = {t["pack"] for t in tools}
    for p in ["core_file_ast", "git_vcs", "lsp_compiler", "db_vector", "microvm_runtime"]:
        assert p in packs

    # Verify OpenAI tool schema export
    openai_schemas = reg.export_openai_tools()
    assert len(openai_schemas) >= 36
    assert openai_schemas[0]["type"] == "function"
    assert "name" in openai_schemas[0]["function"]


def test_pack1_ast_refactor_tools():
    # Create temporary file for testing
    with tempfile.NamedTemporaryFile("w+", suffix=".py", delete=False) as f:
        f.write("def calculate_total(x: int, y: int) -> int:\n    result = x + y\n    return result\n")
        temp_path = f.name

    try:
        # 1. read_file_range
        res = execute_mcp_tool("read_file_range", {"file_path": temp_path, "start_line": 1, "end_line": 2})
        assert res.success is True
        assert "def calculate_total" in res.data["content"]
        assert res.data["total_lines"] == 3

        # 2. semantic_symbol_rename
        res_ren = execute_mcp_tool("semantic_symbol_rename", {
            "file_path": temp_path,
            "old_name": "result",
            "new_name": "total_sum",
        })
        assert res_ren.success is True
        assert res_ren.data["occurrences_replaced"] == 2

        # 3. find_references_structural
        res_ref = execute_mcp_tool("find_references_structural", {
            "file_path": temp_path,
            "symbol": "total_sum",
        })
        assert res_ref.success is True
        assert res_ref.data["total_references"] == 2

        # 4. inspect_ast_node
        res_ast = execute_mcp_tool("inspect_ast_node", {"file_path": temp_path})
        assert res_ast.success is True
        assert res_ast.data["total_declarations"] == 1
        assert res_ast.data["declarations"][0]["name"] == "calculate_total"

        # 5. format_source_file
        res_fmt = execute_mcp_tool("format_source_file", {"file_path": temp_path})
        assert res_fmt.success is True

        # 6. compute_structural_diff
        res_diff = execute_mcp_tool("compute_structural_diff", {
            "text_a": "let a = 1;\n",
            "text_b": "let a = 2;\n",
        })
        assert res_diff.success is True
        assert res_diff.data["has_changes"] is True
        assert "-let a = 1;" in res_diff.data["diff_text"]
        assert "+let a = 2;" in res_diff.data["diff_text"]

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def test_pack2_git_tools():
    # 1. git_status_json
    res_st = execute_mcp_tool("git_status_json", {})
    assert res_st.success is True
    assert "clean" in res_st.data
    assert "staged" in res_st.data

    # 2. git_stage_virtual_hunk
    res_hunk = execute_mcp_tool("git_stage_virtual_hunk", {
        "file_path": "src/main.rs",
        "hunk_index": 0,
        "enabled": True,
    })
    assert res_hunk.success is True
    assert res_hunk.data["status"] == "staged_in_memory"

    # 3. git_diff_shadow_branch
    res_shadow = execute_mcp_tool("git_diff_shadow_branch", {})
    assert res_shadow.success is True
    assert "shadow_branch" in res_shadow.data


def test_pack3_lsp_compiler_tools():
    # 1. lsp_goto_definition
    res_def = execute_mcp_tool("lsp_goto_definition", {"symbol": "KroneRule"})
    assert res_def.success is True
    assert "definitions_found" in res_def.data

    # 2. lsp_type_hierarchy
    res_th = execute_mcp_tool("lsp_type_hierarchy", {"type_name": "KroneRule"})
    assert res_th.success is True
    assert res_th.data["status"] == "resolved"


def test_pack4_db_vector_tools():
    # 1. bm25_lexical_search
    res_bm25 = execute_mcp_tool("bm25_lexical_search", {"query": "calculate_total"})
    assert res_bm25.success is True
    assert "matches" in res_bm25.data

    # 2. cache_reranker_stats
    res_stats = execute_mcp_tool("cache_reranker_stats", {})
    assert res_stats.success is True
    assert res_stats.data["status"] == "operational"

    # 3. hybrid_search_fusion
    res_fusion = execute_mcp_tool("hybrid_search_fusion", {"query": "compiler error", "token_budget": 2000})
    assert res_fusion.success is True
    assert "total_tokens_assembled" in res_fusion.data


def test_pack5_microvm_runtime_tools():
    # 1. detect_hardware_capabilities
    res_hw = execute_mcp_tool("detect_hardware_capabilities", {})
    assert res_hw.success is True
    assert res_hw.data["cpu_cores"] >= 1
    assert "hardware_tier" in res_hw.data

    # 2. profile_vram_allocation
    res_vram = execute_mcp_tool("profile_vram_allocation", {})
    assert res_vram.success is True
    assert "allocated_slots" in res_vram.data

    # 3. microvm_launch_sandbox & terminate
    res_sbx = execute_mcp_tool("microvm_launch_sandbox", {"memory_mb": 512, "cpu_count": 1})
    assert res_sbx.success is True
    sbx_id = res_sbx.data["sandbox_id"]

    res_term = execute_mcp_tool("microvm_terminate_sandbox", {"sandbox_id": sbx_id})
    assert res_term.success is True
    assert res_term.data["status"] == "terminated"
