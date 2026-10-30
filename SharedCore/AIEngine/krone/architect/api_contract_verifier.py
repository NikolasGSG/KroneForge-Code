"""
KroneForge v2.0 - Schema-Driven API Contract & Breaking Change Verifier
Feature Reference: Feature 109 (Schema-Driven API Contract & Breaking Change Verifier)

Detects breaking changes across Tauri Rust commands, Python daemons, and OpenAPI
contracts by comparing input/output schemas and parameter constraints.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("krone.architect.contract_verifier")


class ChangeSeverity(str, Enum):
    NON_BREAKING = "non_breaking"
    DEPRECATION = "deprecation"
    BREAKING = "breaking"


class ChangeType(str, Enum):
    ENDPOINT_REMOVED = "endpoint_removed"
    REQUIRED_PARAMETER_ADDED = "required_parameter_added"
    PARAMETER_TYPE_CHANGED = "parameter_type_changed"
    RETURN_TYPE_CHANGED = "return_type_changed"
    PARAMETER_REMOVED = "parameter_removed"
    ENDPOINT_ADDED = "endpoint_added"


@dataclass
class ApiContractDiff:
    endpoint: str
    change_type: ChangeType
    severity: ChangeSeverity
    field_name: Optional[str] = None
    old_value: Optional[str] = None
    new_value: Optional[str] = None
    description: str = ""


@dataclass
class ContractVerificationReport:
    is_compatible: bool
    breaking_changes_count: int
    diffs: List[ApiContractDiff] = field(default_factory=list)
    suggested_semver_bump: str = "PATCH"  # "PATCH", "MINOR", "MAJOR"


class ApiContractVerifier:
    """
    Compares API endpoint schemas and Tauri command definitions to detect
    breaking changes and recommend SemVer version increments.
    """

    def __init__(self) -> None:
        pass

    async def verify_contracts(
        self,
        old_contract: Dict[str, Any],
        new_contract: Dict[str, Any],
    ) -> ContractVerificationReport:
        """Compares two JSON schema contracts for backward compatibility."""
        def _verify() -> ContractVerificationReport:
            diffs: List[ApiContractDiff] = []

            old_endpoints = old_contract.get("endpoints", {})
            new_endpoints = new_contract.get("endpoints", {})

            # 1. Check for removed endpoints (BREAKING)
            for ep_name, ep_data in old_endpoints.items():
                if ep_name not in new_endpoints:
                    diffs.append(
                        ApiContractDiff(
                            endpoint=ep_name,
                            change_type=ChangeType.ENDPOINT_REMOVED,
                            severity=ChangeSeverity.BREAKING,
                            description=f"Endpoint '{ep_name}' was removed from the API.",
                        )
                    )
                else:
                    # Compare endpoint parameters
                    new_ep_data = new_endpoints[ep_name]
                    diffs.extend(self._compare_parameters(ep_name, ep_data, new_ep_data))

            # 2. Check for newly added endpoints (NON_BREAKING)
            for ep_name in new_endpoints:
                if ep_name not in old_endpoints:
                    diffs.append(
                        ApiContractDiff(
                            endpoint=ep_name,
                            change_type=ChangeType.ENDPOINT_ADDED,
                            severity=ChangeSeverity.NON_BREAKING,
                            description=f"New endpoint '{ep_name}' added to API.",
                        )
                    )

            breaking_count = sum(1 for d in diffs if d.severity == ChangeSeverity.BREAKING)
            is_compat = (breaking_count == 0)

            if breaking_count > 0:
                semver_bump = "MAJOR"
            elif any(d.change_type == ChangeType.ENDPOINT_ADDED for d in diffs):
                semver_bump = "MINOR"
            else:
                semver_bump = "PATCH"

            return ContractVerificationReport(
                is_compatible=is_compat,
                breaking_changes_count=breaking_count,
                diffs=diffs,
                suggested_semver_bump=semver_bump,
            )

        return await asyncio.to_thread(_verify)

    def _compare_parameters(
        self,
        ep_name: str,
        old_data: Dict[str, Any],
        new_data: Dict[str, Any],
    ) -> List[ApiContractDiff]:
        diffs: List[ApiContractDiff] = []

        old_params = old_data.get("parameters", {})
        new_params = new_data.get("parameters", {})

        # Check newly added parameters
        for p_name, p_spec in new_params.items():
            if p_name not in old_params:
                is_req = p_spec.get("required", False)
                if is_req:
                    diffs.append(
                        ApiContractDiff(
                            endpoint=ep_name,
                            change_type=ChangeType.REQUIRED_PARAMETER_ADDED,
                            severity=ChangeSeverity.BREAKING,
                            field_name=p_name,
                            description=f"Required parameter '{p_name}' added to '{ep_name}'.",
                        )
                    )
                else:
                    diffs.append(
                        ApiContractDiff(
                            endpoint=ep_name,
                            change_type=ChangeType.NON_BREAKING,
                            severity=ChangeSeverity.NON_BREAKING,
                            field_name=p_name,
                            description=f"Optional parameter '{p_name}' added.",
                        )
                    )
            else:
                # Check type changes
                old_type = old_params[p_name].get("type")
                new_type = p_spec.get("type")
                if old_type != new_type:
                    diffs.append(
                        ApiContractDiff(
                            endpoint=ep_name,
                            change_type=ChangeType.PARAMETER_TYPE_CHANGED,
                            severity=ChangeSeverity.BREAKING,
                            field_name=p_name,
                            old_value=str(old_type),
                            new_value=str(new_type),
                            description=f"Parameter '{p_name}' type changed from {old_type} to {new_type}.",
                        )
                    )

        # Check removed parameters
        for p_name in old_params:
            if p_name not in new_params:
                diffs.append(
                    ApiContractDiff(
                        endpoint=ep_name,
                        change_type=ChangeType.PARAMETER_REMOVED,
                        severity=ChangeSeverity.DEPRECATION,
                        field_name=p_name,
                        description=f"Parameter '{p_name}' was removed from '{ep_name}'.",
                    )
                )

        return diffs
