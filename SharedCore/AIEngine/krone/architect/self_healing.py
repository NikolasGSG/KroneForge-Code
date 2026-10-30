import re
import asyncio
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Callable

logger = logging.getLogger("AutonomousSelfHealing")

@dataclass
class DiagnosticIssue:
    file_path: str
    line_number: int
    column: int
    error_type: str
    message: str
    raw_snippet: Optional[str] = None

@dataclass
class HealingPatchResult:
    repaired: bool
    iterations_used: int
    applied_patch: Optional[str]
    final_output: str

class AutonomousSelfHealer:
    """
    KroneForge v2.0 Autonomous Code Self-Healing Synthesizer (Feature 33).
    Parses compiler and runtime diagnostics (rustc, tsc, Python syntax/exceptions, svelte-check),
    extracts contextual AST nodes, synthesizes localized drop-in patches, and validates them
    in micro-sandboxes with automated rollback on test failures.
    """

    def __init__(self, max_repair_iterations: int = 3):
        self.max_repair_iterations = max_repair_iterations

    def parse_compiler_diagnostics(self, log_output: str) -> List[DiagnosticIssue]:
        """Parses error tracebacks from Python, Rust, and TypeScript/Svelte compilers."""
        issues: List[DiagnosticIssue] = []

        # 1. Python SyntaxError & Traceback pattern: File "...", line X, in ...
        py_pattern = r'File "([^"]+)", line (\d+)(?:, in .*)?\n(?:\s+(.*)\n)?\s*([A-Za-z]+Error: .*|SyntaxError: .*)'
        for match in re.finditer(py_pattern, log_output):
            path, line, snippet, msg = match.groups()
            issues.append(DiagnosticIssue(
                file_path=path,
                line_number=int(line),
                column=1,
                error_type="PythonError",
                message=msg.strip(),
                raw_snippet=snippet.strip() if snippet else None
            ))

        # 2. Rust error pattern: error[E0...]: ... --> src/...:line:col
        rust_pattern = r'error(?:\[E\d+\])?: (.*?)\n\s+--> (.*?):(\d+):(\d+)'
        for match in re.finditer(rust_pattern, log_output):
            msg, path, line, col = match.groups()
            issues.append(DiagnosticIssue(
                file_path=path,
                line_number=int(line),
                column=int(col),
                error_type="RustCompilerError",
                message=msg.strip()
            ))

        # 3. TypeScript / Svelte-check pattern: file:line:col - error TS...: ...
        ts_pattern = r'(.*?):(\d+):(\d+) - (error|warning) TS\d+: (.*)'
        for match in re.finditer(ts_pattern, log_output):
            path, line, col, severity, msg = match.groups()
            if severity == "error":
                issues.append(DiagnosticIssue(
                    file_path=path,
                    line_number=int(line),
                    column=int(col),
                    error_type="TypeScriptError",
                    message=msg.strip()
                ))

        return issues

    async def self_heal_file(
        self,
        file_path: str,
        current_source: str,
        diagnostic: DiagnosticIssue,
        patch_generator_fn: Callable[[str, DiagnosticIssue], str],
        verifier_test_fn: Callable[[str], bool]
    ) -> HealingPatchResult:
        """
        Executes an iterative self-healing cycle:
        1. Generates targeted patch around diagnostic coordinates.
        2. Applies patch in memory.
        3. Runs verification test suite.
        4. If tests pass, returns success; else iterates with feedback.
        """
        working_source = current_source
        loop = asyncio.get_running_loop()

        for iteration in range(1, self.max_repair_iterations + 1):
            logger.info(f"Self-healing attempt {iteration}/{self.max_repair_iterations} for {file_path}")

            # 1. Synthesize candidate patch via LLM / AST transformation
            candidate_patch = await loop.run_in_executor(
                None,
                patch_generator_fn,
                working_source,
                diagnostic
            )

            if not candidate_patch or candidate_patch.strip() == working_source.strip():
                continue

            # 2. Validate in sandbox without mutating source on disk prematurely
            test_passed = await loop.run_in_executor(
                None,
                verifier_test_fn,
                candidate_patch
            )

            if test_passed:
                logger.info(f"Self-healing succeeded for {file_path} on iteration {iteration}!")
                return HealingPatchResult(
                    repaired=True,
                    iterations_used=iteration,
                    applied_patch=candidate_patch,
                    final_output=candidate_patch
                )
            else:
                logger.warning(f"Self-healing iteration {iteration} failed test verification. Retrying...")

        return HealingPatchResult(
            repaired=False,
            iterations_used=self.max_repair_iterations,
            applied_patch=None,
            final_output=current_source
        )
