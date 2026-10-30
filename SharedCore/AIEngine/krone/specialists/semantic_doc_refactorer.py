"""KroneDocs Semantic Refactorer & Terminology Alignment Specialist.

Enforces documentation style guides, cross-document terminology consistency,
heading hierarchy, and automated semantic changelog synthesis over Yrs block trees.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Final, Sequence


class RefactoringSeverity(str, Enum):
    """Severity classification for documentation style and terminology violations."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class TerminologyRule:
    """Canonical terminology mapping rule."""

    deprecated_term: str
    preferred_term: str
    rationale: str
    severity: RefactoringSeverity = RefactoringSeverity.WARNING


@dataclass(frozen=True)
class StyleViolation:
    """Document style or terminology issue detected by the refactorer."""

    rule_name: str
    line_number: int
    matched_text: str
    suggested_replacement: str
    severity: RefactoringSeverity


@dataclass(frozen=True)
class ChangelogEntry:
    """Automated semantic release changelog synthesized from block tree mutations."""

    version_tag: str
    added_capabilities: list[str]
    modified_sections: list[str]
    deprecated_terms_fixed: list[str]


@dataclass(frozen=True)
class DocRefactoringReport:
    """Complete semantic refactoring evaluation and patched content."""

    document_uri: str
    total_violations: int
    violations: list[StyleViolation]
    refactored_content: str
    synthesized_changelog: ChangelogEntry


class SemanticDocRefactorer:
    """Autonomous specialist aligning engineering documentation with production style standards."""

    DEFAULT_TERMINOLOGY: Final[list[TerminologyRule]] = [
        TerminologyRule(
            deprecated_term="kernel hook",
            preferred_term="eBPF probe",
            rationale="Standardize on Linux eBPF observability primitives",
        ),
        TerminologyRule(
            deprecated_term="client",
            preferred_term="tenant",
            rationale="Align with multi-tenant workspace isolation architecture",
        ),
        TerminologyRule(
            deprecated_term="slave node",
            preferred_term="worker agent",
            rationale="Adopt inclusive and autonomous agent terminology",
        ),
        TerminologyRule(
            deprecated_term="fast memory",
            preferred_term="zero-copy shm ring buffer",
            rationale="Use explicit architectural subsystem names",
        ),
    ]

    def __init__(self, custom_rules: Sequence[TerminologyRule] | None = None) -> None:
        self._rules: list[TerminologyRule] = list(self.DEFAULT_TERMINOLOGY)
        if custom_rules:
            self._rules.extend(custom_rules)

    async def refactor_document(
        self,
        document_uri: str,
        content: str,
        base_version_tag: str = "v3.0.0",
        head_version_tag: str = "v4.0.0",
    ) -> DocRefactoringReport:
        """Asynchronously refactors documentation, fixes terminology, and synthesizes changelog."""
        return await asyncio.to_thread(
            self._refactor_sync,
            document_uri,
            content,
            base_version_tag,
            head_version_tag,
        )

    def _refactor_sync(
        self,
        document_uri: str,
        content: str,
        base_version_tag: str,
        head_version_tag: str,
    ) -> DocRefactoringReport:
        violations: list[StyleViolation] = []
        lines = content.splitlines()
        refactored_lines: list[str] = []
        fixed_terms: list[str] = []

        added_capabilities: list[str] = []
        modified_sections: list[str] = []

        for idx, line in enumerate(lines):
            line_num = idx + 1
            current_line = line

            # 1. Heading hierarchy tracking
            if current_line.startswith("#"):
                heading_text = current_line.lstrip("#").strip()
                modified_sections.append(heading_text)

            # 2. Untagged code fence rule
            if current_line.strip() == "```":
                violations.append(
                    StyleViolation(
                        rule_name="tagged_code_fence",
                        line_number=line_num,
                        matched_text="```",
                        suggested_replacement="```rust or ```python",
                        severity=RefactoringSeverity.WARNING,
                    )
                )

            # 3. Terminology alignment checks
            for rule in self._rules:
                pattern = re.compile(re.escape(rule.deprecated_term), re.IGNORECASE)
                if pattern.search(current_line):
                    matches = pattern.findall(current_line)
                    for m in matches:
                        violations.append(
                            StyleViolation(
                                rule_name="canonical_terminology",
                                line_number=line_num,
                                matched_text=m,
                                suggested_replacement=rule.preferred_term,
                                severity=rule.severity,
                            )
                        )
                        fixed_terms.append(f"{m} -> {rule.preferred_term}")

                    # Replace with preferred casing preserved or canonical
                    current_line = pattern.sub(rule.preferred_term, current_line)

            refactored_lines.append(current_line)

        # Detect new features/capabilities mentioned
        for l in refactored_lines:
            if re.search(r"\b(adds?|supports?|implements?|new feature)\b", l, re.IGNORECASE):
                added_capabilities.append(l.strip().lstrip("-*#").strip())

        changelog = ChangelogEntry(
            version_tag=head_version_tag,
            added_capabilities=added_capabilities[:5],
            modified_sections=modified_sections[:5],
            deprecated_terms_fixed=list(set(fixed_terms)),
        )

        return DocRefactoringReport(
            document_uri=document_uri,
            total_violations=len(violations),
            violations=violations,
            refactored_content="\n".join(refactored_lines),
            synthesized_changelog=changelog,
        )
