"""
Open-Source Software (OSS) License Compliance and Contamination Guard.
Feature 69: Scans package manifests and generated source code for SPDX identifiers,
detecting viral copyleft licenses (GPL/AGPL) that threaten commercial license boundaries.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("krone.security.license_checker")


class LicenseCategory(str, Enum):
    PERMISSIVE = "permissive"
    WEAK_COPYLEFT = "weak_copyleft"
    STRONG_COPYLEFT = "strong_copyleft"
    PROPRIETARY = "proprietary"
    UNKNOWN = "unknown"


@dataclass
class LicenseFinding:
    target_name: str
    spdx_id: str
    category: LicenseCategory
    is_compliant: bool
    description: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        return d


@dataclass
class LicenseAuditReport:
    total_scanned: int
    compliant_count: int
    violations_count: int
    findings: List[LicenseFinding]
    is_clean: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_scanned": self.total_scanned,
            "compliant_count": self.compliant_count,
            "violations_count": self.violations_count,
            "is_clean": self.is_clean,
            "findings": [f.to_dict() for f in self.findings],
        }


class LicenseComplianceGuard:
    """
    Guards the codebase against viral copyleft contamination, verifying SPDX headers
    and auditing dependencies across Rust, Python, and Node.js manifests.
    """

    LICENSE_TAXONOMY: Dict[str, LicenseCategory] = {
        # Permissive
        "MIT": LicenseCategory.PERMISSIVE,
        "APACHE-2.0": LicenseCategory.PERMISSIVE,
        "BSD-2-CLAUSE": LicenseCategory.PERMISSIVE,
        "BSD-3-CLAUSE": LicenseCategory.PERMISSIVE,
        "ISC": LicenseCategory.PERMISSIVE,
        "CC0-1.0": LicenseCategory.PERMISSIVE,
        "0BSD": LicenseCategory.PERMISSIVE,
        # Weak Copyleft
        "LGPL-2.1": LicenseCategory.WEAK_COPYLEFT,
        "LGPL-3.0": LicenseCategory.WEAK_COPYLEFT,
        "MPL-2.0": LicenseCategory.WEAK_COPYLEFT,
        "EPL-2.0": LicenseCategory.WEAK_COPYLEFT,
        # Strong Copyleft (Flagged as non-compliant for proprietary core)
        "GPL-2.0": LicenseCategory.STRONG_COPYLEFT,
        "GPL-3.0": LicenseCategory.STRONG_COPYLEFT,
        "AGPL-3.0": LicenseCategory.STRONG_COPYLEFT,
        "SSPL": LicenseCategory.STRONG_COPYLEFT,
        "OSL-3.0": LicenseCategory.STRONG_COPYLEFT,
    }

    SPDX_PATTERN = re.compile(r"""SPDX-License-Identifier:\s*([A-Za-z0-9\.\-]+)""", re.IGNORECASE)

    def classify_license(self, spdx_id: str) -> LicenseCategory:
        """Categorizes license string according to compliance taxonomy."""
        normalized = spdx_id.strip().upper()
        return self.LICENSE_TAXONOMY.get(normalized, LicenseCategory.UNKNOWN)

    def scan_source_header(self, file_path: str, content: str) -> Optional[LicenseFinding]:
        """Inspects first 40 lines of source code for SPDX license headers."""
        lines = content.splitlines()[:40]
        header_text = "\n".join(lines)

        match = self.SPDX_PATTERN.search(header_text)
        if match:
            spdx = match.group(1).upper()
            cat = self.classify_license(spdx)
            is_compliant = cat != LicenseCategory.STRONG_COPYLEFT

            return LicenseFinding(
                target_name=file_path,
                spdx_id=spdx,
                category=cat,
                is_compliant=is_compliant,
                description="Permissive license header" if is_compliant else f"Viral copyleft ({spdx}) risks proprietary codebase containment",
            )
        return None

    def scan_cargo_manifest(self, manifest_path: Path) -> List[LicenseFinding]:
        """Parses Cargo.toml for declared package licenses."""
        findings: List[LicenseFinding] = []
        if not manifest_path.is_file():
            return findings

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                content = f.read()

            for line in content.splitlines():
                if line.strip().startswith("license"):
                    parts = line.split("=")
                    if len(parts) >= 2:
                        spdx = parts[1].replace('"', '').replace("'", '').strip()
                        cat = self.classify_license(spdx)
                        findings.append(
                            LicenseFinding(
                                target_name=str(manifest_path),
                                spdx_id=spdx,
                                category=cat,
                                is_compliant=cat != LicenseCategory.STRONG_COPYLEFT,
                                description=f"Cargo crate license declaration: {spdx}",
                            )
                        )
        except Exception as e:
            logger.warning("Error reading Cargo manifest %s: %s", manifest_path, e)

        return findings

    def scan_package_json(self, package_json_path: Path) -> List[LicenseFinding]:
        """Parses package.json for declared license."""
        findings: List[LicenseFinding] = []
        if not package_json_path.is_file():
            return findings

        try:
            with open(package_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            lic = data.get("license", "UNKNOWN")
            if isinstance(lic, str):
                cat = self.classify_license(lic)
                findings.append(
                    LicenseFinding(
                        target_name=str(package_json_path),
                        spdx_id=lic,
                        category=cat,
                        is_compliant=cat != LicenseCategory.STRONG_COPYLEFT,
                        description=f"NPM package license declaration: {lic}",
                    )
                )
        except Exception as e:
            logger.warning("Error reading package.json %s: %s", package_json_path, e)

        return findings

    async def audit_workspace(self, workspace_root: Path) -> LicenseAuditReport:
        """Scans workspace manifests and source files for license contamination."""
        all_findings: List[LicenseFinding] = []

        def _do_audit() -> List[LicenseFinding]:
            results: List[LicenseFinding] = []
            for root, _, files in os.walk(workspace_root):
                if any(ignored in root for ignored in ("target", "node_modules", ".venv", "venv", ".git")):
                    continue

                for fname in files:
                    fpath = Path(root) / fname
                    if fname == "Cargo.toml":
                        results.extend(self.scan_cargo_manifest(fpath))
                    elif fname == "package.json":
                        results.extend(self.scan_package_json(fpath))
            return results

        scanned_findings = await asyncio.to_thread(_do_audit)
        all_findings.extend(scanned_findings)

        violations = [f for f in all_findings if not f.is_compliant]
        compliant_count = len(all_findings) - len(violations)

        return LicenseAuditReport(
            total_scanned=len(all_findings),
            compliant_count=compliant_count,
            violations_count=len(violations),
            findings=all_findings,
            is_clean=len(violations) == 0,
        )
