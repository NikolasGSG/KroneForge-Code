"""
Utility 2: Autonomous Bugbot Reviewer (PR & Working Tree Diff).
Multi-step agentic review loop operating over arbitrary git diffs,
traversing LSP call graph for breaking contract changes,
verifying KroneForge rules, and generating atomic one-click fixes
routed directly to the Virtual Staging Branch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from krone.reasoning.rules_engine import KroneRulesEngine, RuleSeverity, RuleViolation

logger = logging.getLogger("krone.reasoning.bugbot")


class BugbotSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class BugbotComment:
    id: str
    file_path: str
    line_start: int
    line_end: int
    severity: BugbotSeverity
    rule_id: str
    title: str
    message: str
    suggested_fix: str
    diff_hunk: str
    breaking_change: bool = False
    downstream_callers_affected: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "file_path": self.file_path,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "severity": self.severity.value,
            "rule_id": self.rule_id,
            "title": self.title,
            "message": self.message,
            "suggested_fix": self.suggested_fix,
            "diff_hunk": self.diff_hunk,
            "breaking_change": self.breaking_change,
            "downstream_callers_affected": self.downstream_callers_affected,
        }


@dataclass
class BugbotReviewReport:
    review_id: str
    timestamp: float
    files_reviewed: int
    total_comments: int
    has_critical_or_high: bool
    passed: bool
    summary: str
    comments: List[BugbotComment] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "review_id": self.review_id,
            "timestamp": self.timestamp,
            "files_reviewed": self.files_reviewed,
            "total_comments": self.total_comments,
            "has_critical_or_high": self.has_critical_or_high,
            "passed": self.passed,
            "summary": self.summary,
            "comments": [c.to_dict() for c in self.comments],
        }


class BugbotReviewer:
    """
    Agentic review engine analyzing diffs for bugs, invariant violations,
    and downstream breaking changes via LSP call graph traversal.
    """

    DIFF_FILE_HEADER = re.compile(r"^diff --git a/(.*?) b/(.*?)$", re.MULTILINE)
    HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", re.MULTILINE)
    FN_SIGNATURE = re.compile(r"(?:pub\s+)?fn\s+([a-zA-Z0-9_]+)\s*\(([^)]*)\)\s*(?:->\s*([^{]+))?")

    def __init__(self, rules_engine: Optional[KroneRulesEngine] = None) -> None:
        self.rules_engine = rules_engine or KroneRulesEngine()

    @classmethod
    def parse_diff(cls, unified_diff: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Parses a unified diff into a per-file mapping of hunks and added/modified lines.
        """
        files: Dict[str, List[Dict[str, Any]]] = {}
        lines = unified_diff.splitlines()

        current_file: Optional[str] = None
        current_hunk: Optional[Dict[str, Any]] = None
        current_line_no = 0

        for line in lines:
            if line.startswith("diff --git "):
                match = cls.DIFF_FILE_HEADER.match(line)
                if match:
                    current_file = match.group(2)
                    files[current_file] = []
                    current_hunk = None
                continue

            if line.startswith("+++ b/"):
                current_file = line[6:].strip()
                if current_file not in files:
                    files[current_file] = []
                continue

            if line.startswith("@@"):
                hunk_match = cls.HUNK_HEADER.match(line)
                if hunk_match and current_file:
                    new_start = int(hunk_match.group(2))
                    current_line_no = new_start
                    current_hunk = {
                        "header": line,
                        "start_line": new_start,
                        "added_lines": [],  # (line_no, text)
                        "removed_lines": [],  # text
                        "raw_lines": [line],
                    }
                    files[current_file].append(current_hunk)
                continue

            if current_hunk is not None:
                current_hunk["raw_lines"].append(line)
                if line.startswith("+") and not line.startswith("+++"):
                    content = line[1:]
                    current_hunk["added_lines"].append((current_line_no, content))
                    current_line_no += 1
                elif line.startswith("-") and not line.startswith("---"):
                    current_hunk["removed_lines"].append(line[1:])
                else:
                    current_line_no += 1

        return files

    def detect_symbol_contract_changes(
        self,
        removed_lines: List[str],
        added_lines: List[Tuple[int, str]],
    ) -> List[Dict[str, Any]]:
        """
        Detects altered function or method signatures between removed and added lines.
        """
        contract_changes: List[Dict[str, Any]] = []

        old_fns: Dict[str, Tuple[str, str]] = {}
        for line in removed_lines:
            m = self.FN_SIGNATURE.search(line)
            if m:
                fn_name, params, ret = m.groups()
                old_fns[fn_name] = (params.strip(), (ret or "").strip())

        for line_no, line in added_lines:
            m = self.FN_SIGNATURE.search(line)
            if m:
                fn_name, params, ret = m.groups()
                params = params.strip()
                ret = (ret or "").strip()

                if fn_name in old_fns:
                    old_params, old_ret = old_fns[fn_name]
                    if old_params != params or old_ret != ret:
                        contract_changes.append({
                            "symbol": fn_name,
                            "line": line_no,
                            "old_signature": f"fn {fn_name}({old_params}) -> {old_ret}",
                            "new_signature": f"fn {fn_name}({params}) -> {ret}",
                            "params_changed": old_params != params,
                            "return_changed": old_ret != ret,
                        })

        return contract_changes

    def run_review(
        self,
        unified_diff: str,
        call_graph_data: Optional[Dict[str, Any]] = None,
    ) -> BugbotReviewReport:
        """
        Runs full multi-step agentic review over unified diff.
        """
        start_t = time.time()
        review_id = f"rev_{hashlib.sha256(unified_diff.encode()).hexdigest()[:12]}"
        parsed_files = self.parse_diff(unified_diff)

        comments: List[BugbotComment] = []

        # Call graph caller map: { symbol_name: [caller_symbols] }
        caller_map: Dict[str, List[str]] = {}
        if call_graph_data:
            caller_map = call_graph_data.get("callers", {})

        for file_path, hunks in parsed_files.items():
            for hunk in hunks:
                added = hunk["added_lines"]
                removed = hunk["removed_lines"]
                hunk_text = "\n".join(hunk["raw_lines"])

                # 1. Evaluate KroneForge Rules Engine
                violations = self.rules_engine.evaluate_diff_hunks(file_path, added)
                for v in violations:
                    comment_id = f"c_{hashlib.sha256(f'{file_path}:{v.line_number}:{v.rule_id}'.encode()).hexdigest()[:8]}"
                    # Map rule severity to Bugbot severity
                    sev = BugbotSeverity(v.severity.value)
                    comments.append(BugbotComment(
                        id=comment_id,
                        file_path=file_path,
                        line_start=v.line_number,
                        line_end=v.line_number,
                        severity=sev,
                        rule_id=v.rule_id,
                        title=f"Invariant Violation: {v.rule_name}",
                        message=f"{v.message} (matched: `{v.matched_text}`)",
                        suggested_fix=v.recommended_fix or f"Refactor `{v.matched_text}` to conform to {v.rule_id}.",
                        diff_hunk=hunk_text,
                        breaking_change=False,
                    ))

                # 2. Analyze Breaking Contract Changes via Call Graph
                changes = self.detect_symbol_contract_changes(removed, added)
                for ch in changes:
                    sym = ch["symbol"]
                    downstream = caller_map.get(sym, [])
                    is_breaking = len(downstream) > 0 or ch["params_changed"]

                    sev = BugbotSeverity.CRITICAL if len(downstream) > 0 else BugbotSeverity.HIGH
                    ch_line = ch["line"]
                    comment_id = f"c_break_{hashlib.sha256(f'{file_path}:{ch_line}:{sym}'.encode()).hexdigest()[:8]}"

                    downstream_msg = (
                        f" Downstream callers affected: {', '.join(downstream)}."
                        if downstream
                        else " Ensure all callers across workspace are updated."
                    )

                    comments.append(BugbotComment(
                        id=comment_id,
                        file_path=file_path,
                        line_start=ch["line"],
                        line_end=ch["line"],
                        severity=sev,
                        rule_id="lsp-breaking-contract",
                        title=f"Breaking API Contract: `{sym}`",
                        message=(
                            f"Signature changed from `{ch['old_signature']}` to `{ch['new_signature']}`.{downstream_msg}"
                        ),
                        suggested_fix=(
                            f"Update downstream callers {downstream} or provide backwards-compatible default parameters."
                        ),
                        diff_hunk=hunk_text,
                        breaking_change=is_breaking,
                        downstream_callers_affected=downstream,
                    ))

        has_critical_or_high = any(
            c.severity in (BugbotSeverity.CRITICAL, BugbotSeverity.HIGH) for c in comments
        )
        passed = not has_critical_or_high

        summary = (
            f"Bugbot Review: {len(parsed_files)} files reviewed, {len(comments)} findings."
            if comments
            else f"Bugbot Review: {len(parsed_files)} files reviewed, all invariant and contract checks passed cleanly."
        )

        return BugbotReviewReport(
            review_id=review_id,
            timestamp=start_t,
            files_reviewed=len(parsed_files),
            total_comments=len(comments),
            has_critical_or_high=has_critical_or_high,
            passed=passed,
            summary=summary,
            comments=comments,
        )

    @classmethod
    def generate_virtual_staging_fix(cls, comment: BugbotComment) -> Dict[str, Any]:
        """
        Translates a Bugbot finding fix into an atomic virtual staging payload
        compatible with krone_core's virtual staging area.
        """
        return {
            "file_path": comment.file_path,
            "line_start": comment.line_start,
            "line_end": comment.line_end,
            "patch_content": comment.suggested_fix,
            "source_comment_id": comment.id,
            "rule_id": comment.rule_id,
            "auto_apply_ready": True,
        }
