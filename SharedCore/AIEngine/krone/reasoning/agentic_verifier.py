"""
Agentic Verification & Self-Healing Loop (Layer 4).
Validates proposed changes staged in the Virtual Staging Branch by running
isolated compilers (cargo check, tsc, pyright/ruff, go vet) and Bugbot reviews,
automatically feeding compiler errors, stack traces, and LSP diagnostics back
into the reasoning loop for self-correction before presenting to the developer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

try:
    from Verticals.Code.Individual.App.core.microvms.runner_bridge import (
        CompilerDiagnostic,
        CompilerType,
        DiagnosticSeverity,
        IsolatedRunnerBridge,
        ValidationReport,
    )
except ImportError:
    import sys
    from pathlib import Path
    _ws_root = str(Path(__file__).resolve().parents[4])
    if _ws_root not in sys.path:
        sys.path.insert(0, _ws_root)
    from Verticals.Code.Individual.App.core.microvms.runner_bridge import (
        CompilerDiagnostic,
        CompilerType,
        DiagnosticSeverity,
        IsolatedRunnerBridge,
        ValidationReport,
    )
from krone.reasoning.bugbot import BugbotComment, BugbotReviewReport, BugbotReviewer

logger = logging.getLogger("krone.reasoning.agentic_verifier")


class VerificationStatus(str, Enum):
    VERIFIED_CLEAN = "VERIFIED_CLEAN"
    SELF_HEALED = "SELF_HEALED"
    ERRORS_DETECTED = "ERRORS_DETECTED"
    SKIPPED = "SKIPPED"


@dataclass
class AgenticVerificationResult:
    status: VerificationStatus
    iterations_run: int
    initial_error_count: int
    remaining_error_count: int
    compiler_reports: List[Dict[str, Any]] = field(default_factory=list)
    bugbot_report: Optional[Dict[str, Any]] = None
    repair_prompts_generated: List[str] = field(default_factory=list)
    is_deployable: bool = False
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "iterations_run": self.iterations_run,
            "initial_error_count": self.initial_error_count,
            "remaining_error_count": self.remaining_error_count,
            "compiler_reports": self.compiler_reports,
            "bugbot_report": self.bugbot_report,
            "repair_prompts_generated": self.repair_prompts_generated,
            "is_deployable": self.is_deployable,
            "duration_ms": self.duration_ms,
        }


class AgenticVerifier:
    """
    Coordinates isolated sandboxed compiler checks and Bugbot diff reviews,
    constructing deterministic repair prompts when errors occur.
    """

    def __init__(
        self,
        workspace_root: Optional[str] = None,
        runner_bridge: Optional[IsolatedRunnerBridge] = None,
        bugbot: Optional[BugbotReviewer] = None,
    ) -> None:
        self.workspace_root = workspace_root or os.getcwd()
        self.runner_bridge = runner_bridge or IsolatedRunnerBridge()
        self.bugbot = bugbot or BugbotReviewer()

    @classmethod
    def detect_applicable_compilers(cls, file_paths: List[str]) -> List[CompilerType]:
        """Detects which compiler suites are required based on modified file extensions."""
        compilers = set()
        for fp in file_paths:
            fp_lower = fp.lower()
            if fp_lower.endswith(".rs"):
                compilers.add(CompilerType.CARGO_CHECK)
            elif fp_lower.endswith((".ts", ".tsx", ".svelte")):
                compilers.add(CompilerType.TSC)
            elif fp_lower.endswith(".py"):
                compilers.add(CompilerType.RUFF)
            elif fp_lower.endswith(".go"):
                compilers.add(CompilerType.GO_VET)
        return list(compilers)

    @classmethod
    def build_self_healing_prompt(
        cls,
        diagnostics: List[CompilerDiagnostic],
        bugbot_comments: List[BugbotComment],
        code_context: Optional[str] = None,
    ) -> str:
        """
        Formats compiler errors and Bugbot findings into a surgical repair prompt
        for the reasoning loop.
        """
        sections: List[str] = [
            "### Self-Healing Feedback Directive",
            "The compiler and Bugbot review identified errors in your staged changes.",
            "Fix the following errors precisely without breaking existing invariants:",
            "",
        ]

        if diagnostics:
            sections.append("#### Compiler Diagnostics:")
            for d in diagnostics:
                loc = f"{d.file_path}:{d.line}:{d.col}" if d.line > 0 else d.file_path
                code_str = f" [{d.code}]" if d.code else ""
                sections.append(f"- **{d.severity.value.upper()}{code_str}** at `{loc}`: {d.message}")
            sections.append("")

        if bugbot_comments:
            sections.append("#### Bugbot Invariant Violations:")
            for b in bugbot_comments:
                sections.append(
                    f"- **{b.severity.value}** `{b.file_path}:{b.line_start}` [{b.rule_id}]: {b.message}"
                )
                if b.suggested_fix:
                    sections.append(f"  Suggested fix: {b.suggested_fix}")
            sections.append("")

        if code_context:
            sections.append("#### Relevant Code Context:")
            sections.append(f"```\n{code_context[:2000]}\n```")

        sections.append("\nReturn ONLY the corrected code diff addressing these issues.")
        return "\n".join(sections)

    def run_verification(
        self,
        file_paths: List[str],
        staged_diff: str,
        code_context: Optional[str] = None,
        call_graph_data: Optional[Dict[str, Any]] = None,
        execute_compilers: bool = True,
    ) -> AgenticVerificationResult:
        """
        Runs one verification pass combining isolated compilers and Bugbot diff review.
        """
        start_t = time.perf_counter()

        compiler_reports: List[Dict[str, Any]] = []
        collected_diagnostics: List[CompilerDiagnostic] = []

        # 1. Run isolated compilers if requested
        if execute_compilers:
            compilers = self.detect_applicable_compilers(file_paths)
            for c in compilers:
                report: ValidationReport = self.runner_bridge.execute_check(
                    compiler=c,
                    cwd=self.workspace_root,
                    timeout_sec=20.0,
                )
                compiler_reports.append(report.to_dict())
                collected_diagnostics.extend(
                    [d for d in report.diagnostics if d.severity == DiagnosticSeverity.ERROR]
                )

        # 2. Run Bugbot review on staged diff
        bugbot_report: BugbotReviewReport = self.bugbot.run_review(
            unified_diff=staged_diff,
            call_graph_data=call_graph_data,
        )

        critical_bugbot = [
            c for c in bugbot_report.comments if c.severity in ("CRITICAL", "HIGH")
        ]

        total_errors = len(collected_diagnostics) + len(critical_bugbot)

        # 3. Generate repair prompt if errors detected
        repair_prompts = []
        if total_errors > 0:
            prompt = self.build_self_healing_prompt(
                diagnostics=collected_diagnostics,
                bugbot_comments=critical_bugbot,
                code_context=code_context,
            )
            repair_prompts.append(prompt)

        duration = (time.perf_counter() - start_t) * 1000.0
        status = VerificationStatus.VERIFIED_CLEAN if total_errors == 0 else VerificationStatus.ERRORS_DETECTED

        return AgenticVerificationResult(
            status=status,
            iterations_run=1,
            initial_error_count=total_errors,
            remaining_error_count=total_errors,
            compiler_reports=compiler_reports,
            bugbot_report=bugbot_report.to_dict(),
            repair_prompts_generated=repair_prompts,
            is_deployable=(total_errors == 0),
            duration_ms=round(duration, 2),
        )
