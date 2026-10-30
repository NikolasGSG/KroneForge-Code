"""
Isolated Runner Bridge & Compiler Validator (Avoiding Shadow Workspace RAM Trap).
Provides non-invasive execution of incremental compilers (cargo check, tsc --noEmit,
pyright/ruff, go vet) and test runners without spawning secondary IDE windows or
corrupting live language server text models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import logging
import os
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("krone.microvms.runner_bridge")


class CompilerType(str, Enum):
    CARGO_CHECK = "cargo_check"
    CARGO_TEST = "cargo_test"
    TSC = "tsc"
    RUFF = "ruff"
    PYRIGHT = "pyright"
    GO_VET = "go_vet"
    PYTEST = "pytest"


class DiagnosticSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"
    HINT = "hint"


@dataclass
class CompilerDiagnostic:
    file_path: str
    line: int
    col: int
    message: str
    code: Optional[str] = None
    severity: DiagnosticSeverity = DiagnosticSeverity.ERROR
    raw_line: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_path": self.file_path,
            "line": self.line,
            "col": self.col,
            "message": self.message,
            "code": self.code,
            "severity": self.severity.value,
            "raw_line": self.raw_line,
        }


@dataclass
class ValidationReport:
    compiler: CompilerType
    exit_code: int
    has_errors: bool
    diagnostics: List[CompilerDiagnostic] = field(default_factory=list)
    duration_ms: float = 0.0
    stdout: str = ""
    stderr: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compiler": self.compiler.value,
            "exit_code": self.exit_code,
            "has_errors": self.has_errors,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "duration_ms": self.duration_ms,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


class IsolatedRunnerBridge:
    """
    Executes isolated verification tools with zero IDE overhead.
    Parses outputs across Rust, TypeScript, Python, and Go into standardized diagnostics.
    """

    # Rust error format: error[E0425]: cannot find value `foo` in this scope --> src/main.rs:14:9
    RUST_LOCATION_PATTERN = re.compile(r"-->\s+([^:]+):(\d+):(\d+)")
    RUST_HEADER_PATTERN = re.compile(r"^(error|warning)(?:\[([A-Z0-9]+)\])?:\s+(.*)$")

    # TypeScript format: src/app.ts(15,22): error TS2339: Property 'foo' does not exist on type 'Bar'.
    TSC_PATTERN = re.compile(r"^([^(]+)\((\d+),(\d+)\):\s+(error|warning)\s+([A-Z0-9]+):\s+(.*)$")

    # Python Ruff/Flake8 format: src/app.py:12:5: F401 `os` imported but unused
    PYTHON_PATTERN = re.compile(r"^([^:]+):(\d+):(\d+):\s+([A-Z0-9]+)\s+(.*)$")

    # Go vet format: ./main.go:15:2: unreachable code
    GO_PATTERN = re.compile(r"^([^:]+):(\d+):(\d+):\s+(.*)$")

    @classmethod
    def parse_rust_output(cls, raw: str) -> List[CompilerDiagnostic]:
        diagnostics: List[CompilerDiagnostic] = []
        lines = raw.splitlines()

        current_sev = DiagnosticSeverity.ERROR
        current_code: Optional[str] = None
        current_msg = ""

        for line in lines:
            line_str = line.strip()
            # Try to match json cargo output first if structured
            if line_str.startswith("{") and line_str.endswith("}"):
                try:
                    payload = json.loads(line_str)
                    if payload.get("reason") == "compiler-message":
                        msg_obj = payload.get("message", {})
                        spans = msg_obj.get("spans", [])
                        primary_span = next((s for s in spans if s.get("is_primary")), spans[0] if spans else None)
                        if primary_span:
                            diagnostics.append(CompilerDiagnostic(
                                file_path=primary_span.get("file_name", ""),
                                line=primary_span.get("line_start", 1),
                                col=primary_span.get("column_start", 1),
                                message=msg_obj.get("message", ""),
                                code=msg_obj.get("code", {}).get("code") if msg_obj.get("code") else None,
                                severity=DiagnosticSeverity.ERROR if msg_obj.get("level") == "error" else DiagnosticSeverity.WARNING,
                                raw_line=line_str,
                            ))
                            continue
                except Exception:
                    pass

            # Match human-readable rustc output
            h_match = cls.RUST_HEADER_PATTERN.match(line_str)
            if h_match:
                level_str, code_str, msg_str = h_match.groups()
                current_sev = DiagnosticSeverity.ERROR if level_str == "error" else DiagnosticSeverity.WARNING
                current_code = code_str
                current_msg = msg_str
                continue

            loc_match = cls.RUST_LOCATION_PATTERN.search(line_str)
            if loc_match and current_msg:
                file_p, l_str, c_str = loc_match.groups()
                diagnostics.append(CompilerDiagnostic(
                    file_path=file_p.strip(),
                    line=int(l_str),
                    col=int(c_str),
                    message=current_msg,
                    code=current_code,
                    severity=current_sev,
                    raw_line=line_str,
                ))
                current_msg = ""
                current_code = None

        return diagnostics

    @classmethod
    def parse_tsc_output(cls, raw: str) -> List[CompilerDiagnostic]:
        diagnostics: List[CompilerDiagnostic] = []
        for line in raw.splitlines():
            line_str = line.strip()
            m = cls.TSC_PATTERN.match(line_str)
            if m:
                f_path, l_num, c_num, sev, code, msg = m.groups()
                diagnostics.append(CompilerDiagnostic(
                    file_path=f_path.strip(),
                    line=int(l_num),
                    col=int(c_num),
                    message=msg.strip(),
                    code=code.strip(),
                    severity=DiagnosticSeverity.ERROR if sev == "error" else DiagnosticSeverity.WARNING,
                    raw_line=line_str,
                ))
        return diagnostics

    @classmethod
    def parse_python_output(cls, raw: str) -> List[CompilerDiagnostic]:
        diagnostics: List[CompilerDiagnostic] = []
        for line in raw.splitlines():
            line_str = line.strip()
            m = cls.PYTHON_PATTERN.match(line_str)
            if m:
                f_path, l_num, c_num, code, msg = m.groups()
                is_err = code.startswith("E") or code.startswith("F") or "error" in msg.lower()
                diagnostics.append(CompilerDiagnostic(
                    file_path=f_path.strip(),
                    line=int(l_num),
                    col=int(c_num),
                    message=msg.strip(),
                    code=code.strip(),
                    severity=DiagnosticSeverity.ERROR if is_err else DiagnosticSeverity.WARNING,
                    raw_line=line_str,
                ))
        return diagnostics

    @classmethod
    def parse_go_output(cls, raw: str) -> List[CompilerDiagnostic]:
        diagnostics: List[CompilerDiagnostic] = []
        for line in raw.splitlines():
            line_str = line.strip()
            m = cls.GO_PATTERN.match(line_str)
            if m:
                f_path, l_num, c_num, msg = m.groups()
                diagnostics.append(CompilerDiagnostic(
                    file_path=f_path.strip(),
                    line=int(l_num),
                    col=int(c_num),
                    message=msg.strip(),
                    code=None,
                    severity=DiagnosticSeverity.ERROR,
                    raw_line=line_str,
                ))
        return diagnostics

    @classmethod
    def execute_check(
        cls,
        compiler: CompilerType,
        cwd: str,
        target_path: Optional[str] = None,
        timeout_sec: float = 30.0,
    ) -> ValidationReport:
        """
        Executes an incremental compiler or linter in a subprocess sandbox.
        """
        start_t = time.perf_counter()
        cmd: List[str] = []

        if compiler == CompilerType.CARGO_CHECK:
            cmd = ["cargo", "check", "--message-format=json"]
        elif compiler == CompilerType.CARGO_TEST:
            cmd = ["cargo", "test", "--no-run", "--message-format=json"]
        elif compiler == CompilerType.TSC:
            cmd = ["npx", "tsc", "--noEmit"]
        elif compiler == CompilerType.RUFF:
            target = target_path or "."
            cmd = ["ruff", "check", target]
        elif compiler == CompilerType.PYRIGHT:
            target = target_path or "."
            cmd = ["pyright", target]
        elif compiler == CompilerType.GO_VET:
            cmd = ["go", "vet", "./..."]
        elif compiler == CompilerType.PYTEST:
            target = target_path or "."
            cmd = ["pytest", target, "--collect-only"]
        else:
            raise ValueError(f"Unsupported compiler check: {compiler}")

        # Check binary availability
        bin_name = cmd[0]
        if not shutil.which(bin_name):
            return ValidationReport(
                compiler=compiler,
                exit_code=127,
                has_errors=False,
                diagnostics=[
                    CompilerDiagnostic(
                        file_path=cwd,
                        line=0,
                        col=0,
                        message=f"Executable '{bin_name}' not found on system PATH. Skipping check.",
                        code="MISSING_BINARY",
                        severity=DiagnosticSeverity.INFO,
                    )
                ],
                duration_ms=(time.perf_counter() - start_t) * 1000.0,
                stderr=f"Executable '{bin_name}' not found",
            )

        try:
            res = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                shell=(os.name == "nt"),
            )
            raw_output = (res.stdout or "") + "\n" + (res.stderr or "")

            # Dispatch parsing
            if compiler in (CompilerType.CARGO_CHECK, CompilerType.CARGO_TEST):
                diags = cls.parse_rust_output(raw_output)
            elif compiler == CompilerType.TSC:
                diags = cls.parse_tsc_output(raw_output)
            elif compiler in (CompilerType.RUFF, CompilerType.PYRIGHT, CompilerType.PYTEST):
                diags = cls.parse_python_output(raw_output)
            elif compiler == CompilerType.GO_VET:
                diags = cls.parse_go_output(raw_output)
            else:
                diags = []

            has_errors = res.returncode != 0 or any(d.severity == DiagnosticSeverity.ERROR for d in diags)

            return ValidationReport(
                compiler=compiler,
                exit_code=res.returncode,
                has_errors=has_errors,
                diagnostics=diags,
                duration_ms=(time.perf_counter() - start_t) * 1000.0,
                stdout=res.stdout or "",
                stderr=res.stderr or "",
            )

        except subprocess.TimeoutExpired:
            return ValidationReport(
                compiler=compiler,
                exit_code=-1,
                has_errors=True,
                diagnostics=[
                    CompilerDiagnostic(
                        file_path=cwd,
                        line=0,
                        col=0,
                        message=f"Compiler check timed out after {timeout_sec}s.",
                        code="TIMEOUT",
                        severity=DiagnosticSeverity.ERROR,
                    )
                ],
                duration_ms=(time.perf_counter() - start_t) * 1000.0,
                stderr="Timeout",
            )
        except Exception as e:
            return ValidationReport(
                compiler=compiler,
                exit_code=-1,
                has_errors=True,
                diagnostics=[
                    CompilerDiagnostic(
                        file_path=cwd,
                        line=0,
                        col=0,
                        message=f"Failed to execute compiler check: {e}",
                        code="EXECUTION_ERROR",
                        severity=DiagnosticSeverity.ERROR,
                    )
                ],
                duration_ms=(time.perf_counter() - start_t) * 1000.0,
                stderr=str(e),
            )
