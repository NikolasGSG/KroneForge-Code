"""
Adversarial Red-Team Council and Exploit Verification Engine.
Feature 40: Pre-execution static and AST vulnerability scanning protecting against
command injection, path traversal, deserialization exploits, and credential leakage.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.council.adversarial_verifier")


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


@dataclass
class VulnerabilityFinding:
    finding_id: str
    severity: Severity
    category: str
    line_number: int
    code_snippet: str
    description: str
    remediation_advice: str
    cwe_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class AdversarialAuditResult:
    passed: bool
    risk_score: float  # 0.0 (clean) to 10.0 (critical)
    findings: List[VulnerabilityFinding]
    verdict: str       # APPROVED, CONDITIONAL_APPROVAL, REJECTED_SECURITY_RISK
    target_file: str
    audit_duration_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "risk_score": round(self.risk_score, 2),
            "verdict": self.verdict,
            "target_file": self.target_file,
            "audit_duration_ms": round(self.audit_duration_ms, 2),
            "total_findings": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


class PythonAstSecurityVisitor(ast.NodeVisitor):
    """Deep AST inspector identifying dangerous constructs in Python source code."""

    def __init__(self) -> None:
        self.findings: List[VulnerabilityFinding] = []
        self._count = 0

    def visit_Call(self, node: ast.Call) -> None:
        call_name = ""
        if isinstance(node.func, ast.Name):
            call_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            val_id = node.func.value.id if isinstance(node.func.value, ast.Name) else ""
            call_name = f"{val_id}.{node.func.attr}" if val_id else node.func.attr

        # 1. eval / exec
        if call_name in ("eval", "exec"):
            self._count += 1
            self.findings.append(
                VulnerabilityFinding(
                    finding_id=f"AST-VULN-{self._count:03d}",
                    severity=Severity.CRITICAL,
                    category="Arbitrary Code Execution",
                    line_number=node.lineno,
                    code_snippet=f"{call_name}(...)",
                    description=f"Direct invocation of dynamic code interpreter `{call_name}`.",
                    remediation_advice="Replace dynamic code execution with structured AST parsing or typed handlers.",
                    cwe_id="CWE-95",
                )
            )

        # 2. subprocess with shell=True
        if "subprocess" in call_name or call_name in ("Popen", "run", "call", "check_call", "check_output"):
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    self._count += 1
                    self.findings.append(
                        VulnerabilityFinding(
                            finding_id=f"AST-VULN-{self._count:03d}",
                            severity=Severity.CRITICAL,
                            category="Command Injection",
                            line_number=node.lineno,
                            code_snippet=f"{call_name}(..., shell=True)",
                            description="Shell command execution with `shell=True` allows arbitrary command chaining.",
                            remediation_advice="Pass command as a list of arguments and set `shell=False`.",
                            cwe_id="CWE-78",
                        )
                    )

        # 3. pickle.loads / pickle.load
        if "pickle.load" in call_name:
            self._count += 1
            self.findings.append(
                VulnerabilityFinding(
                    finding_id=f"AST-VULN-{self._count:03d}",
                    severity=Severity.HIGH,
                    category="Insecure Deserialization",
                    line_number=node.lineno,
                    code_snippet=f"{call_name}(...)",
                    description="Unpickling untrusted byte streams enables arbitrary code execution via __reduce__.",
                    remediation_advice="Use safe serialization formats like JSON, MessagePack, or Protocol Buffers.",
                    cwe_id="CWE-502",
                )
            )

        # 4. os.system
        if call_name in ("os.system", "os.popen"):
            self._count += 1
            self.findings.append(
                VulnerabilityFinding(
                    finding_id=f"AST-VULN-{self._count:03d}",
                    severity=Severity.CRITICAL,
                    category="Command Injection",
                    line_number=node.lineno,
                    code_snippet=f"{call_name}(...)",
                    description=f"Legacy `{call_name}` spawns an unescaped subshell vulnerable to argument injection.",
                    remediation_advice="Use `asyncio.create_subprocess_exec` or `subprocess.run` with list parameters.",
                    cwe_id="CWE-78",
                )
            )

        self.generic_visit(node)


class AdversarialVerifier:
    """
    Red-team adversarial security analyzer that evaluates code patches and
    entire files against high-severity exploit patterns before deployment.
    """

    PATTERNS: List[Tuple[str, re.Pattern[str], Severity, str, str, str]] = [
        # (Category, Compiled Regex, Severity, Description, Remediation, CWE)
        (
            "Hardcoded Secret",
            re.compile(r"""(?i)(?:api_key|secret_key|private_key|auth_token|bearer)\s*=\s*['\"][A-Za-z0-9_\-]{24,}['\"]"""),
            Severity.CRITICAL,
            "Potential hardcoded private key, token, or secret credential detected.",
            "Load sensitive secrets from environment variables or secure key vaults.",
            "CWE-798",
        ),
        (
            "AWS Credential",
            re.compile(r"""AKIA[0-9A-Z]{16}"""),
            Severity.CRITICAL,
            "Exposed AWS Access Key ID detected.",
            "Revoke key immediately and utilize IAM roles or environment secrets.",
            "CWE-798",
        ),
        (
            "Path Traversal",
            re.compile(r"""(?:open|read_file|Path)\s*\([^)]*['\"]\.\./"""),
            Severity.HIGH,
            "Relative directory traversal sequence ('../') inside file access call.",
            "Resolve path strictly against a trusted root directory using `path.resolve()` and bounds checking.",
            "CWE-22",
        ),
        (
            "SQL Injection",
            re.compile(r"""(?i)\.execute\s*\(\s*f['\"][^'\"]*SELECT[^'\"]*\{"""),
            Severity.HIGH,
            "Formatted string interpolation directly inside SQL execute method.",
            "Use parameterized queries with bind variables (`execute(sql, (param,))`).",
            "CWE-89",
        ),
        (
            "ReDoS Vulnerability",
            re.compile(r"""\((?:[a-zA-Z0-9_\.]\+)\+\)"""),
            Severity.MEDIUM,
            "Nested quantifier in regular expression creates exponential catastrophic backtracking.",
            "Refactor regex to eliminate nested plus/star quantifiers.",
            "CWE-1333",
        ),
        (
            "Unsafe Rust Block",
            re.compile(r"""unsafe\s*\{[^}]*transmute\s*<"""),
            Severity.HIGH,
            "Unchecked `std::mem::transmute` usage inside unsafe block.",
            "Use safe conversion traits (`From`, `TryFrom`) or explicit byte reinterpretation checks.",
            "CWE-119",
        ),
        (
            "Infinite Loop ReDoS",
            re.compile(r"""while\s+True\s*:\s*(?:#.*)?\n\s*(?:pass|continue)\s*\n"""),
            Severity.MEDIUM,
            "Busy infinite loop with no yield, sleep, or exit condition blocks thread.",
            "Incorporate exit conditions or `await asyncio.sleep(0.01)` inside infinite loops.",
            "CWE-834",
        ),
    ]

    def _calculate_risk_score(self, findings: List[VulnerabilityFinding]) -> float:
        """Computes aggregate risk score on a 0.0 to 10.0 scale."""
        if not findings:
            return 0.0

        weights = {
            Severity.CRITICAL: 4.0,
            Severity.HIGH: 2.5,
            Severity.MEDIUM: 1.0,
            Severity.LOW: 0.4,
            Severity.INFO: 0.1,
        }

        raw_score = sum(weights.get(f.severity, 0.5) for f in findings)
        return min(10.0, raw_score)

    def _determine_verdict(self, findings: List[VulnerabilityFinding]) -> Tuple[bool, str]:
        """Determines approval status based on severity thresholds."""
        has_critical = any(f.severity == Severity.CRITICAL for f in findings)
        has_high = any(f.severity == Severity.HIGH for f in findings)

        if has_critical or has_high:
            return False, "REJECTED_SECURITY_RISK"
        elif any(f.severity == Severity.MEDIUM for f in findings):
            return True, "CONDITIONAL_APPROVAL"
        else:
            return True, "APPROVED"

    def audit_code_sync(self, file_path: str, content: str) -> AdversarialAuditResult:
        """Synchronously audits source code lines and AST for security vulnerabilities."""
        start = time.perf_counter()
        findings: List[VulnerabilityFinding] = []
        counter = 0

        # 1. Regex Pattern Matching
        lines = content.splitlines()
        for line_idx, line in enumerate(lines):
            line_no = line_idx + 1
            trimmed = line.strip()

            # Skip comments
            if trimmed.startswith("#") or trimmed.startswith("//") or trimmed.startswith("/*"):
                continue

            for category, pattern, severity, desc, remed, cwe in self.PATTERNS:
                if pattern.search(line):
                    counter += 1
                    findings.append(
                        VulnerabilityFinding(
                            finding_id=f"SEC-{counter:03d}",
                            severity=severity,
                            category=category,
                            line_number=line_no,
                            code_snippet=trimmed[:120],
                            description=desc,
                            remediation_advice=remed,
                            cwe_id=cwe,
                        )
                    )

        # 2. Python AST Analysis (if Python file)
        if file_path.endswith(".py"):
            try:
                tree = ast.parse(content)
                visitor = PythonAstSecurityVisitor()
                visitor.visit(tree)
                findings.extend(visitor.findings)
            except SyntaxError:
                # Syntax errors handled upstream by compiler checks
                pass

        duration_ms = (time.perf_counter() - start) * 1000.0
        risk_score = self._calculate_risk_score(findings)
        passed, verdict = self._determine_verdict(findings)

        return AdversarialAuditResult(
            passed=passed,
            risk_score=risk_score,
            findings=findings,
            verdict=verdict,
            target_file=file_path,
            audit_duration_ms=duration_ms,
        )

    async def audit_code(self, file_path: str, content: str) -> AdversarialAuditResult:
        """Asynchronously audits source code without blocking the event loop."""
        return await asyncio.to_thread(self.audit_code_sync, file_path, content)
