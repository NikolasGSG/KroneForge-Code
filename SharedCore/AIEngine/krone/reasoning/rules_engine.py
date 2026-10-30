"""
KroneForge Rules Engine.
Discovers and parses .kroneforge/rules/*.yaml, *.json, *.md files,
injects active rules into Priompt compiler, and evaluates code changes
and diffs for compliance violations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import fnmatch
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("krone.reasoning.rules_engine")


class RuleSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class KroneRule:
    id: str
    name: str
    description: str
    severity: RuleSeverity = RuleSeverity.HIGH
    include_globs: List[str] = field(default_factory=lambda: ["*"])
    exclude_globs: List[str] = field(default_factory=list)
    pattern_regex: Optional[str] = None
    forbidden_tokens: List[str] = field(default_factory=list)
    recommended_fix: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "severity": self.severity.value,
            "include_globs": self.include_globs,
            "exclude_globs": self.exclude_globs,
            "pattern_regex": self.pattern_regex,
            "forbidden_tokens": self.forbidden_tokens,
            "recommended_fix": self.recommended_fix,
        }


@dataclass
class RuleViolation:
    rule_id: str
    rule_name: str
    file_path: str
    line_number: int
    severity: RuleSeverity
    message: str
    matched_text: str = ""
    recommended_fix: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "severity": self.severity.value,
            "message": self.message,
            "matched_text": self.matched_text,
            "recommended_fix": self.recommended_fix,
        }


class KroneRulesEngine:
    """
    Parses and evaluates KroneForge workspace rules against file contents and diff hunks.
    """

    DEFAULT_BUILTIN_RULES = [
        KroneRule(
            id="rust-no-unwrap",
            name="No Production Unwraps in Rust",
            description="Production Rust code must use `?`, `ok_or_else`, or explicit error handling instead of `.unwrap()`.",
            severity=RuleSeverity.CRITICAL,
            include_globs=["*.rs"],
            exclude_globs=["*test*", "*tests/*"],
            pattern_regex=r"\.unwrap\(\)",
            recommended_fix="Replace with `?` or `.ok_or_else(...)` to propagate errors safely.",
        ),
        KroneRule(
            id="ts-no-explicit-any",
            name="No Explicit Any in TypeScript",
            description="TypeScript types must be explicitly defined; avoid `any` in favor of `unknown` or specific interfaces.",
            severity=RuleSeverity.HIGH,
            include_globs=["*.ts", "*.tsx", "*.svelte"],
            pattern_regex=r":\s*any\b",
            recommended_fix="Use `unknown` with a type-guard or declare a concrete interface.",
        ),
        KroneRule(
            id="no-hardcoded-secrets",
            name="No Hardcoded Secrets or API Keys",
            description="API tokens, private keys, and passwords must never be committed in plain text.",
            severity=RuleSeverity.CRITICAL,
            include_globs=["*"],
            pattern_regex=r"(?i)(api[_-]?key|secret|password|private[_-]?key)\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]",
            recommended_fix="Move secret to environment variables or Krone Vault.",
        ),
        KroneRule(
            id="python-type-hints",
            name="Require Function Return Type Hints in Python",
            description="All public functions in Python should declare explicit return type annotations.",
            severity=RuleSeverity.MEDIUM,
            include_globs=["*.py"],
            exclude_globs=["*test*"],
            pattern_regex=r"^def\s+[a-zA-Z0-9_]+\([^)]*\):",
            recommended_fix="Add return type annotation: `def func(...) -> ReturnType:`",
        ),
    ]

    def __init__(self, workspace_root: Optional[str] = None) -> None:
        self.workspace_root = workspace_root or os.getcwd()
        self.rules: Dict[str, KroneRule] = {r.id: r for r in self.DEFAULT_BUILTIN_RULES}
        self.compiled_regexes: Dict[str, re.Pattern] = {}
        self._compile_regexes()
        if self.workspace_root and os.path.exists(self.workspace_root):
            self.load_rules_from_workspace(self.workspace_root)

    def _compile_regexes(self) -> None:
        for r_id, rule in self.rules.items():
            if rule.pattern_regex:
                try:
                    self.compiled_regexes[r_id] = re.compile(rule.pattern_regex)
                except Exception as e:
                    logger.warning(f"Failed to compile regex for rule {r_id}: {e}")

    def add_rule(self, rule: KroneRule) -> None:
        self.rules[rule.id] = rule
        if rule.pattern_regex:
            try:
                self.compiled_regexes[rule.id] = re.compile(rule.pattern_regex)
            except Exception as e:
                logger.warning(f"Failed to compile regex for rule {rule.id}: {e}")

    def load_rules_from_workspace(self, workspace_root: str) -> int:
        """
        Loads user-defined rules from .kroneforge/rules/ (*.yaml, *.json, *.md).
        """
        rules_dir = os.path.join(workspace_root, ".kroneforge", "rules")
        if not os.path.exists(rules_dir):
            return 0

        loaded = 0
        for root, _, files in os.walk(rules_dir):
            for file in files:
                fpath = os.path.join(root, file)
                try:
                    if file.endswith(".json"):
                        with open(fpath, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            if isinstance(data, list):
                                for item in data:
                                    self._parse_rule_dict(item)
                                    loaded += 1
                            elif isinstance(data, dict):
                                self._parse_rule_dict(data)
                                loaded += 1
                    elif file.endswith(".md"):
                        # Parse simple Markdown frontmatter / rules
                        with open(fpath, "r", encoding="utf-8") as f:
                            text = f.read()
                            rule_id = os.path.splitext(file)[0]
                            self.add_rule(KroneRule(
                                id=rule_id,
                                name=f"Markdown Rule: {rule_id}",
                                description=text[:200],
                                severity=RuleSeverity.MEDIUM,
                            ))
                            loaded += 1
                except Exception as e:
                    logger.warning(f"Error loading rule file {fpath}: {e}")

        return loaded

    def _parse_rule_dict(self, data: Dict[str, Any]) -> None:
        sev = RuleSeverity.HIGH
        if "severity" in data:
            try:
                sev = RuleSeverity(data["severity"].upper())
            except ValueError:
                pass

        rule = KroneRule(
            id=data.get("id", f"rule_{len(self.rules)+1}"),
            name=data.get("name", "Custom Rule"),
            description=data.get("description", ""),
            severity=sev,
            include_globs=data.get("include_globs", ["*"]),
            exclude_globs=data.get("exclude_globs", []),
            pattern_regex=data.get("pattern_regex"),
            forbidden_tokens=data.get("forbidden_tokens", []),
            recommended_fix=data.get("recommended_fix", ""),
        )
        self.add_rule(rule)

    @classmethod
    def matches_globs(cls, file_path: str, include_globs: List[str], exclude_globs: List[str]) -> bool:
        normalized = file_path.replace("\\", "/")
        base_name = os.path.basename(normalized)

        # 1. Check excludes
        for ex in exclude_globs:
            if fnmatch.fnmatch(normalized, ex) or fnmatch.fnmatch(base_name, ex):
                return False

        # 2. Check includes
        for inc in include_globs:
            if inc == "*" or fnmatch.fnmatch(normalized, inc) or fnmatch.fnmatch(base_name, inc):
                return True

        return False

    def evaluate_content(self, file_path: str, content: str) -> List[RuleViolation]:
        """Evaluates whole file content against all active rules."""
        violations: List[RuleViolation] = []
        lines = content.splitlines()

        for r_id, rule in self.rules.items():
            if not self.matches_globs(file_path, rule.include_globs, rule.exclude_globs):
                continue

            rgx = self.compiled_regexes.get(r_id)

            for line_idx, line in enumerate(lines, start=1):
                # Regex check
                if rgx and rgx.search(line):
                    m = rgx.search(line)
                    violations.append(RuleViolation(
                        rule_id=rule.id,
                        rule_name=rule.name,
                        file_path=file_path,
                        line_number=line_idx,
                        severity=rule.severity,
                        message=rule.description,
                        matched_text=m.group(0) if m else "",
                        recommended_fix=rule.recommended_fix,
                    ))

                # Forbidden tokens check
                for token in rule.forbidden_tokens:
                    if token in line:
                        violations.append(RuleViolation(
                            rule_id=rule.id,
                            rule_name=rule.name,
                            file_path=file_path,
                            line_number=line_idx,
                            severity=rule.severity,
                            message=f"Forbidden token found: `{token}`",
                            matched_text=token,
                            recommended_fix=rule.recommended_fix,
                        ))

        return violations

    def evaluate_diff_hunks(
        self,
        file_path: str,
        added_lines: List[Tuple[int, str]],
    ) -> List[RuleViolation]:
        """Evaluates only newly added or modified lines from a diff."""
        violations: List[RuleViolation] = []

        for r_id, rule in self.rules.items():
            if not self.matches_globs(file_path, rule.include_globs, rule.exclude_globs):
                continue

            rgx = self.compiled_regexes.get(r_id)

            for line_no, line_content in added_lines:
                if rgx and rgx.search(line_content):
                    m = rgx.search(line_content)
                    violations.append(RuleViolation(
                        rule_id=rule.id,
                        rule_name=rule.name,
                        file_path=file_path,
                        line_number=line_no,
                        severity=rule.severity,
                        message=rule.description,
                        matched_text=m.group(0) if m else "",
                        recommended_fix=rule.recommended_fix,
                    ))

                for token in rule.forbidden_tokens:
                    if token in line_content:
                        violations.append(RuleViolation(
                            rule_id=rule.id,
                            rule_name=rule.name,
                            file_path=file_path,
                            line_number=line_no,
                            severity=rule.severity,
                            message=f"Forbidden token in diff: `{token}`",
                            matched_text=token,
                            recommended_fix=rule.recommended_fix,
                        ))

        return violations

    def export_rules_for_priompt(self, file_path: Optional[str] = None) -> str:
        """
        Formats active rules as concise prompt instructions for Priompt compiler.
        """
        relevant_rules = []
        for rule in self.rules.values():
            if file_path is None or self.matches_globs(file_path, rule.include_globs, rule.exclude_globs):
                relevant_rules.append(rule)

        if not relevant_rules:
            return ""

        lines = ["# Active KroneForge Rules:"]
        for r in relevant_rules:
            lines.append(f"- [{r.severity.value}] {r.name}: {r.description}")
            if r.recommended_fix:
                lines.append(f"  Fix: {r.recommended_fix}")
        return "\n".join(lines)
