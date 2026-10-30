"""
Commercial License Compliance Guard for Model Invocations.
Prevents non-commercial (e.g., Mistral MNPL / Codestral) models from processing
proprietary commercial codebases.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

logger = logging.getLogger("krone.llm.license_guard")


class LicenseType(str, Enum):
    APACHE_2_0 = "Apache 2.0"
    MIT = "MIT"
    MNPL_NON_COMMERCIAL = "Mistral Non-Production License (MNPL)"
    LLAMA_COMMUNITY = "Llama Community License"
    BIGCODE_OPENRAIL_M = "BigCode OpenRAIL-M v1"
    KIMI_CUSTOM = "Kimi Custom Commercial"
    DEEPSEEK_CUSTOM = "DeepSeek Open License"
    PROPRIETARY_CLOUD = "Proprietary Commercial Cloud API"
    UNKNOWN = "Unknown License"


@dataclass
class ModelLicenseInfo:
    model_id: str
    license_type: LicenseType
    commercial_use_allowed: bool
    requires_attribution: bool
    copyleft_hazard: bool
    description: str


# Canonical model license registry
MODEL_LICENSE_CATALOG: Dict[str, ModelLicenseInfo] = {
    # Slot 1: Edge & Next-Edit
    "sweepai/sweep-next-edit-1.5B": ModelLicenseInfo(
        model_id="sweepai/sweep-next-edit-1.5B",
        license_type=LicenseType.MIT,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Permissive MIT license. Safe for all commercial enterprise code.",
    ),
    "zeta-2.1": ModelLicenseInfo(
        model_id="zeta-2.1",
        license_type=LicenseType.APACHE_2_0,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Apache 2.0 permissive license.",
    ),
    "qwen2.5-coder-1.5b": ModelLicenseInfo(
        model_id="qwen2.5-coder-1.5b",
        license_type=LicenseType.APACHE_2_0,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Apache 2.0 full commercial rights.",
    ),
    "qwen3-coder-8b": ModelLicenseInfo(
        model_id="qwen3-coder-8b",
        license_type=LicenseType.APACHE_2_0,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Apache 2.0 full commercial rights.",
    ),
    "starcoder2-3b": ModelLicenseInfo(
        model_id="starcoder2-3b",
        license_type=LicenseType.BIGCODE_OPENRAIL_M,
        commercial_use_allowed=True,
        requires_attribution=True,
        copyleft_hazard=False,
        description="BigCode OpenRAIL-M permissive commercial use with responsible AI terms.",
    ),

    # Slot 2: Daily Driver
    "gemma-4-26b-a4b": ModelLicenseInfo(
        model_id="gemma-4-26b-a4b",
        license_type=LicenseType.APACHE_2_0,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Google Gemma Terms with Apache 2.0 commercial grant.",
    ),
    "qwen3-coder-30b": ModelLicenseInfo(
        model_id="qwen3-coder-30b",
        license_type=LicenseType.APACHE_2_0,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Apache 2.0 commercial license.",
    ),
    "codestral-22b": ModelLicenseInfo(
        model_id="codestral-22b",
        license_type=LicenseType.MNPL_NON_COMMERCIAL,
        commercial_use_allowed=False,
        requires_attribution=True,
        copyleft_hazard=True,
        description="Mistral Non-Production License (MNPL). Strictly non-commercial and research use only.",
    ),
    "deepseek-coder-33b": ModelLicenseInfo(
        model_id="deepseek-coder-33b",
        license_type=LicenseType.DEEPSEEK_CUSTOM,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="DeepSeek license granting full commercial modification and deployment.",
    ),

    # Slot 3: Heavy & Hybrid Cloud
    "qwen3-coder-80b-a3b": ModelLicenseInfo(
        model_id="qwen3-coder-80b-a3b",
        license_type=LicenseType.APACHE_2_0,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Apache 2.0 unrestricted commercial rights.",
    ),
    "deepseek-flash": ModelLicenseInfo(
        model_id="deepseek-flash",
        license_type=LicenseType.PROPRIETARY_CLOUD,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Commercial SaaS API endpoint. Data privacy subject to API terms.",
    ),
    "kimi-k3": ModelLicenseInfo(
        model_id="kimi-k3",
        license_type=LicenseType.KIMI_CUSTOM,
        commercial_use_allowed=True,
        requires_attribution=False,
        copyleft_hazard=False,
        description="Moonshot AI Commercial API terms.",
    ),
}


@dataclass
class ComplianceResult:
    is_compliant: bool
    status: str  # "APPROVED", "WARNING", "BLOCKED"
    model_id: str
    license_type: str
    message: str


class LicenseComplianceGuard:
    """
    Enforces organizational intellectual property policies on model selection.
    """

    @classmethod
    def get_license_info(cls, model_id: str) -> ModelLicenseInfo:
        clean = model_id.lower()
        for key, info in MODEL_LICENSE_CATALOG.items():
            if key.lower() in clean or clean in key.lower():
                return info

        return ModelLicenseInfo(
            model_id=model_id,
            license_type=LicenseType.UNKNOWN,
            commercial_use_allowed=False,
            requires_attribution=False,
            copyleft_hazard=True,
            description="Unverified license. Caution recommended for enterprise code.",
        )

    @classmethod
    def evaluate(cls, model_id: str, workspace_profile: str = "commercial") -> ComplianceResult:
        profile = workspace_profile.lower()
        info = cls.get_license_info(model_id)

        # Open source or research profiles permit all models
        if profile in ("research", "open_source", "academic"):
            return ComplianceResult(
                is_compliant=True,
                status="APPROVED",
                model_id=info.model_id,
                license_type=info.license_type.value,
                message=f"Model '{info.model_id}' permitted under {profile} workspace profile.",
            )

        # Commercial / Enterprise profile enforcement
        if not info.commercial_use_allowed:
            return ComplianceResult(
                is_compliant=False,
                status="BLOCKED",
                model_id=info.model_id,
                license_type=info.license_type.value,
                message=(
                    f"BLOCKED: Model '{info.model_id}' is licensed under {info.license_type.value}, "
                    "which strictly forbids commercial use. Route to an Apache 2.0 or commercial model instead."
                ),
            )

        if info.license_type == LicenseType.UNKNOWN:
            return ComplianceResult(
                is_compliant=True,
                status="WARNING",
                model_id=info.model_id,
                license_type=info.license_type.value,
                message=f"WARNING: Model '{info.model_id}' has an unverified license. Proceed with caution.",
            )

        return ComplianceResult(
            is_compliant=True,
            status="APPROVED",
            model_id=info.model_id,
            license_type=info.license_type.value,
            message=f"Model '{info.model_id}' is fully certified for commercial use ({info.license_type.value}).",
        )
