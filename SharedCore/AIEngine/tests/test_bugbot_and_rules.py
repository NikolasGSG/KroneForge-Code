"""
Unit Tests for KroneForge Rules Engine, Runner Bridge, Bugbot Reviewer,
and Agentic Verifier Loop (Layer 4 & Utility 2).
"""

import pytest

from Verticals.Code.Individual.App.core.microvms.runner_bridge import (
    CompilerDiagnostic,
    CompilerType,
    DiagnosticSeverity,
    IsolatedRunnerBridge,
)
from krone.reasoning.rules_engine import (
    KroneRule,
    KroneRulesEngine,
    RuleSeverity,
    RuleViolation,
)
from krone.reasoning.bugbot import (
    BugbotComment,
    BugbotReviewReport,
    BugbotReviewer,
    BugbotSeverity,
)
from krone.reasoning.agentic_verifier import (
    AgenticVerificationResult,
    AgenticVerifier,
    VerificationStatus,
)
from routers.bugbot_router import (
    review_diff_endpoint,
    apply_fix_endpoint,
    list_rules_endpoint,
    evaluate_rules_endpoint,
    validate_staged_changes_endpoint,
    ReviewDiffRequest,
    ApplyFixRequest,
    EvaluateRulesRequest,
    ValidateStagedRequest,
)


def test_rules_engine_discovery_and_eval():
    engine = KroneRulesEngine()
    assert len(engine.rules) >= 4

    # 1. Test glob matching
    assert KroneRulesEngine.matches_globs("src/main.rs", ["*.rs"], ["*tests/*"]) is True
    assert KroneRulesEngine.matches_globs("tests/test.rs", ["*.rs"], ["*tests/*"]) is False
    assert KroneRulesEngine.matches_globs("src/app.ts", ["*.ts"], []) is True

    # 2. Test Rust unwrap violation
    rs_code = "fn run() {\n    let val = compute().unwrap();\n}"
    violations = engine.evaluate_content("src/worker.rs", rs_code)
    assert len(violations) == 1
    assert violations[0].rule_id == "rust-no-unwrap"
    assert violations[0].severity == RuleSeverity.CRITICAL

    # 3. Test TypeScript explicit any violation
    ts_code = "function parseData(input: any): void {\n    console.log(input);\n}"
    violations_ts = engine.evaluate_content("src/parser.ts", ts_code)
    assert len(violations_ts) == 1
    assert violations_ts[0].rule_id == "ts-no-explicit-any"

    # 4. Test Priompt export
    priompt_text = engine.export_rules_for_priompt("src/main.rs")
    assert "Active KroneForge Rules:" in priompt_text
    assert "No Production Unwraps in Rust" in priompt_text


def test_runner_bridge_parsers():
    # 1. Rustc diagnostics parser
    raw_rustc = """
error[E0308]: mismatched types
 --> src/engine/core.rs:45:18
  |
45 |     let val: u32 = "string";
  |                    ^^^^^^^^ expected `u32`, found `&str`
"""
    diags_rust = IsolatedRunnerBridge.parse_rust_output(raw_rustc)
    assert len(diags_rust) == 1
    assert diags_rust[0].file_path == "src/engine/core.rs"
    assert diags_rust[0].line == 45
    assert diags_rust[0].col == 18
    assert diags_rust[0].code == "E0308"
    assert diags_rust[0].severity == DiagnosticSeverity.ERROR

    # 2. TypeScript diagnostics parser
    raw_tsc = "src/components/Editor.svelte(102,15): error TS2339: Property 'render' does not exist on type 'Editor'."
    diags_tsc = IsolatedRunnerBridge.parse_tsc_output(raw_tsc)
    assert len(diags_tsc) == 1
    assert diags_tsc[0].file_path == "src/components/Editor.svelte"
    assert diags_tsc[0].line == 102
    assert diags_tsc[0].col == 15
    assert diags_tsc[0].code == "TS2339"

    # 3. Python Ruff parser
    raw_python = "SharedCore/AIEngine/krone/rag/bm25.py:14:1: F401 `sys` imported but unused"
    diags_py = IsolatedRunnerBridge.parse_python_output(raw_python)
    assert len(diags_py) == 1
    assert diags_py[0].line == 14
    assert diags_py[0].code == "F401"

    # 4. Go vet parser
    raw_go = "main.go:88:2: unreachable code"
    diags_go = IsolatedRunnerBridge.parse_go_output(raw_go)
    assert len(diags_go) == 1
    assert diags_go[0].line == 88


def test_bugbot_reviewer_and_breaking_contract():
    reviewer = BugbotReviewer()

    sample_diff = """diff --git a/src/network.rs b/src/network.rs
index 1111111..2222222 100644
--- a/src/network.rs
+++ b/src/network.rs
@@ -10,3 +10,4 @@
-pub fn connect_client(endpoint: &str) -> Result<Client, Error> {
+pub fn connect_client(endpoint: &str, timeout_ms: u64, tls: bool) -> Result<Client, Error> {
+    let connection = raw_connect().unwrap();
     Ok(connection)
 }
"""

    call_graph_mock = {
        "connect_client": ["handle_incoming_connection", "dispatch_rpc_sync"]
    }

    report = reviewer.run_review(sample_diff, call_graph_data={"callers": call_graph_mock})

    assert report.files_reviewed == 1
    assert report.total_comments >= 2
    assert report.passed is False
    assert report.has_critical_or_high is True

    # 1. Must catch the .unwrap() violation
    unwrap_comments = [c for c in report.comments if c.rule_id == "rust-no-unwrap"]
    assert len(unwrap_comments) == 1
    assert unwrap_comments[0].severity == BugbotSeverity.CRITICAL

    # 2. Must catch the breaking contract on connect_client
    breaking_comments = [c for c in report.comments if c.rule_id == "lsp-breaking-contract"]
    assert len(breaking_comments) == 1
    assert breaking_comments[0].breaking_change is True
    assert "handle_incoming_connection" in breaking_comments[0].downstream_callers_affected

    # 3. Virtual staging fix formatting
    fix_payload = BugbotReviewer.generate_virtual_staging_fix(unwrap_comments[0])
    assert fix_payload["auto_apply_ready"] is True
    assert fix_payload["file_path"] == "src/network.rs"


def test_agentic_verifier_self_healing_prompt():
    verifier = AgenticVerifier()

    # Test compiler detection
    compilers = verifier.detect_applicable_compilers(["src/main.rs", "app/main.py", "ui/App.svelte"])
    assert CompilerType.CARGO_CHECK in compilers
    assert CompilerType.RUFF in compilers
    assert CompilerType.TSC in compilers

    # Test self-healing prompt generation
    diags = [
        CompilerDiagnostic(
            file_path="src/lib.rs",
            line=20,
            col=5,
            message="expected struct `Config`, found `()`",
            code="E0308",
            severity=DiagnosticSeverity.ERROR,
        )
    ]
    bugbot_comments = [
        BugbotComment(
            id="c1",
            file_path="src/lib.rs",
            line_start=20,
            line_end=20,
            severity=BugbotSeverity.CRITICAL,
            rule_id="rust-no-unwrap",
            title="Unwrap violation",
            message="Do not unwrap",
            suggested_fix="Use ? operator",
            diff_hunk="@@ -20 +20 @@",
        )
    ]

    prompt = verifier.build_self_healing_prompt(diags, bugbot_comments, "let x = foo.unwrap();")
    assert "Self-Healing Feedback Directive" in prompt
    assert "E0308" in prompt
    assert "rust-no-unwrap" in prompt
    assert "Use ? operator" in prompt


def test_bugbot_router_endpoints():
    # 1. Review diff endpoint
    sample_diff = """diff --git a/app.ts b/app.ts
--- a/app.ts
+++ b/app.ts
@@ -1,2 +1,3 @@
+const data: any = JSON.parse(raw);
"""
    rev_res = review_diff_endpoint(ReviewDiffRequest(unified_diff=sample_diff))
    assert rev_res["files_reviewed"] == 1
    assert len(rev_res["comments"]) >= 1

    # 2. Apply fix endpoint
    fix_res = apply_fix_endpoint(
        ApplyFixRequest(
            comment_id="c_123",
            file_path="app.ts",
            line_start=1,
            line_end=1,
            suggested_fix="const data: unknown = JSON.parse(raw);",
            rule_id="ts-no-explicit-any",
        )
    )
    assert fix_res["status"] == "ready_for_virtual_staging"
    assert fix_res["staging_payload"]["auto_apply_ready"] is True

    # 3. List rules endpoint
    list_res = list_rules_endpoint()
    assert list_res["total_rules"] >= 4

    # 4. Evaluate rules endpoint
    eval_res = evaluate_rules_endpoint(
        EvaluateRulesRequest(
            file_path="src/secret.py",
            content='api_key = "sk_live_1234567890abcdef123456"',
        )
    )
    assert eval_res["total_violations"] >= 1

    # 5. Validate staged changes endpoint
    val_res = validate_staged_changes_endpoint(
        ValidateStagedRequest(
            file_paths=["src/sample.rs"],
            staged_diff=sample_diff,
            execute_compilers=False,
        )
    )
    assert val_res["status"] in ("VERIFIED_CLEAN", "ERRORS_DETECTED")
