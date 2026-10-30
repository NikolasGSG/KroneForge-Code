"""Integration and unit tests for Batch 30: Generative Layout Solvers, Slides & Specialists."""

from __future__ import annotations

import pytest

from krone.specialists.semantic_doc_refactorer import (
    DocRefactoringReport,
    RefactoringSeverity,
    SemanticDocRefactorer,
)
from krone.specialists.nl_to_ironcalc_synthesizer import (
    NlToIroncalcSynthesizer,
    SynthesisRequest,
    SynthesizedFormula,
)
from krone.specialists.visual_rhetoric_critic import (
    SlideCriticReport,
    SlideVisualElement,
    VisualRhetoricCritic,
)
from krone.specialists.cross_suite_macro_recorder import (
    CompiledMcpTool,
    CrossSuiteMacroRecorder,
    RbacPermission,
    UserActionEvent,
)


@pytest.mark.asyncio
async def test_semantic_doc_refactorer_terminology_and_changelog() -> None:
    """Verifies automated terminology enforcement, code fence auditing, and changelog synthesis."""
    refactorer = SemanticDocRefactorer()

    sample_doc = """# Architectural Overview
This service adds support for distributed tracing.
The kernel hook intercepts syscalls and streams data to the slave node.
```
fn main() {}
```
We also implements real-time telemetry.
"""

    report: DocRefactoringReport = await refactorer.refactor_document(
        document_uri="krone://docs/arch_spec",
        content=sample_doc,
        base_version_tag="v3.0.0",
        head_version_tag="v4.0.0",
    )

    assert report.total_violations >= 3
    rule_names = [v.rule_name for v in report.violations]
    assert "canonical_terminology" in rule_names
    assert "tagged_code_fence" in rule_names

    # Check replacements in refactored content
    assert "eBPF probe" in report.refactored_content
    assert "worker agent" in report.refactored_content
    assert "kernel hook" not in report.refactored_content
    assert "slave node" not in report.refactored_content

    # Check synthesized changelog
    changelog = report.synthesized_changelog
    assert changelog.version_tag == "v4.0.0"
    assert len(changelog.modified_sections) > 0
    assert any("kernel hook -> eBPF probe" in item for item in changelog.deprecated_terms_fixed)


@pytest.mark.asyncio
async def test_nl_to_ironcalc_synthesizer_weighted_average_and_growth() -> None:
    """Verifies natural language compilation into unit-verified and zero-division guarded IronCalc formulas."""
    synthesizer = NlToIroncalcSynthesizer()

    # 1. Test Weighted Average
    req_wa = SynthesisRequest(
        query="Calculate weighted gross margin weighted by revenue",
        target_cell="C12",
        available_columns={"revenue": "B2:B10", "margin": "C2:C10"},
        column_units={"revenue": "USD", "margin": "Ratio"},
    )
    result_wa: SynthesizedFormula = await synthesizer.synthesize(req_wa)
    assert result_wa.target_cell == "C12"
    assert "=SUMPRODUCT(B2:B10, C2:C10)" in result_wa.formula_string
    assert "MAX(1e-9, SUM(B2:B10))" in result_wa.formula_string
    assert result_wa.boundary_test_passed is True
    assert result_wa.inferred_unit == "Ratio"

    # 2. Test Percentage Growth
    req_growth = SynthesisRequest(
        query="What is the revenue growth rate from Q3 to Q4",
        target_cell="D5",
        available_columns={"q3_revenue": "B5", "q4_revenue": "C5"},
        column_units={"q3_revenue": "USD", "q4_revenue": "USD"},
    )
    result_growth: SynthesizedFormula = await synthesizer.synthesize(req_growth)
    assert result_growth.target_cell == "D5"
    assert "=IF(B5 = 0, 0, (C5 - B5) / B5)" in result_growth.formula_string
    assert result_growth.inferred_unit == "Percentage"
    assert result_growth.boundary_test_passed is True


@pytest.mark.asyncio
async def test_visual_rhetoric_critic_wcag_and_typography() -> None:
    """Verifies multimodal vision critic contrast ratio auditing and typography hierarchy analysis."""
    critic = VisualRhetoricCritic()

    elements = [
        SlideVisualElement(
            element_id="title_header",
            text_content="KroneForge Autonomous Expansion",
            font_size_pt=40.0,
            fg_rgb=(10, 10, 10),
            bg_rgb=(255, 255, 255),
            bbox_xywh=(100.0, 50.0, 1200.0, 80.0),
            measured_text_width=800.0,
        ),
        SlideVisualElement(
            element_id="body_low_contrast",
            text_content="Faint subtitle with illegible contrast",
            font_size_pt=14.0,
            fg_rgb=(200, 200, 200),
            bg_rgb=(255, 255, 255),
            bbox_xywh=(100.0, 150.0, 800.0, 40.0),
            measured_text_width=400.0,
        ),
        SlideVisualElement(
            element_id="clipped_box",
            text_content="This text overflows significantly beyond container boundary",
            font_size_pt=16.0,
            fg_rgb=(0, 0, 0),
            bg_rgb=(240, 240, 240),
            bbox_xywh=(100.0, 220.0, 150.0, 30.0),
            measured_text_width=450.0,
        ),
    ]

    report: SlideCriticReport = await critic.critique_slide("slide_01", elements)

    assert len(report.contrast_evaluations) == 3
    # Check title contrast
    title_eval = next(e for e in report.contrast_evaluations if e.element_id == "title_header")
    assert title_eval.wcag_aa_passed is True
    assert title_eval.wcag_aaa_passed is True
    assert title_eval.contrast_ratio > 10.0

    # Check low contrast element
    low_contrast_eval = next(e for e in report.contrast_evaluations if e.element_id == "body_low_contrast")
    assert low_contrast_eval.wcag_aa_passed is False
    assert any("Low contrast" in issue for issue in report.critical_issues)

    # Check clipped element finding
    clipped_finding = next(f for f in report.typography_findings if f.element_id == "clipped_box")
    assert clipped_finding.is_clipped is True
    assert any("clipped" in issue.lower() for issue in report.critical_issues)


@pytest.mark.asyncio
async def test_cross_suite_macro_recorder_compilation() -> None:
    """Verifies programming-by-demonstration trace parameterization, MCP compilation, and RBAC execution."""
    recorder = CrossSuiteMacroRecorder()

    recorder.record_action(
        UserActionEvent(
            action_id="act_01",
            suite="sheets",
            action_type="set_formula",
            target_element="cell:B20",
            parameters={"formula": "=SUM(B2:B19)"},
        )
    )
    recorder.record_action(
        UserActionEvent(
            action_id="act_02",
            suite="docs",
            action_type="insert_table",
            target_element="doc:section:2",
            parameters={"title": "Q4 Results", "source_range": "B2:B19"},
        )
    )
    recorder.record_action(
        UserActionEvent(
            action_id="act_03",
            suite="slides",
            action_type="create_slide",
            target_element="slide:summary",
            parameters={"layout": "executive_summary"},
        )
    )

    # Compile with variable substitution for cell range
    tool: CompiledMcpTool = await recorder.compile_to_mcp_tool(
        tool_name="sync_sheets_to_board_deck",
        description="Transcludes Q4 sheets calculation into docs summary table and executive slide",
        variable_bindings={"data_range": "B2:B19"},
    )

    assert tool.tool_name == "sync_sheets_to_board_deck"
    assert len(tool.execution_steps) == 3

    # Check permissions inferred
    perms = set(tool.required_permissions)
    assert RbacPermission.SHEETS_CALCULATE in perms
    assert RbacPermission.DOCS_WRITE in perms
    assert RbacPermission.SLIDES_EDIT in perms

    # Check MCP JSON-RPC schema
    mcp_schema = tool.to_mcp_json_schema()
    assert mcp_schema["name"] == "sync_sheets_to_board_deck"
    assert "data_range" in mcp_schema["inputSchema"]["properties"]

    # Test permission validation helper
    granted: set[RbacPermission] = {
        RbacPermission.SHEETS_CALCULATE,
        RbacPermission.DOCS_WRITE,
        RbacPermission.SLIDES_EDIT,
    }
    is_valid, missing = recorder.validate_permissions(tool, granted)
    assert is_valid is True
    assert len(missing) == 0

    # Dry-run execution with missing permissions
    failed_run = tool.execute_dry_run(
        arguments={"data_range": "C2:C19"},
        granted_permissions={RbacPermission.DOCS_READ},
    )
    assert failed_run["success"] is False
    assert "Missing required RBAC permissions" in failed_run["error"]

    # Dry-run execution with proper permissions and arguments
    successful_run = tool.execute_dry_run(
        arguments={"data_range": "C2:C19"},
        granted_permissions=granted,
    )
    assert successful_run["success"] is True
    assert successful_run["completed_steps"] == 3
    # Check interpolation in step 1
    step1 = successful_run["trace"][0]
    assert step1["parameters"]["formula"] == "=SUM(C2:C19)"
