"""Attestation-Gated Confidential KV Cache Router for Mooncake Pools.

Guarantees that sensitive workspace KV cache prefixes and speculative draft tokens
only route to verified, hardware-attested AMD SEV-SNP, Intel TDX, or NVIDIA TEE nodes.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import time
from typing import Any, Final, Sequence


class WorkspaceConfidentialityTier(str, Enum):
    """Data classification tiers governing KV cache dispatch."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL_ENTERPRISE = "confidential_enterprise"
    CONFIDENTIAL_GOVERNMENT = "confidential_government"


class TeeHardwareEnclave(str, Enum):
    """Hardware TEE enclave platform of the processing node."""

    AMD_SEV_SNP = "amd_sev_snp"
    INTEL_TDX = "intel_tdx"
    NVIDIA_H100_TEE = "nvidia_h100_tee"
    STANDARD_UNTRUSTED = "standard_untrusted"


@dataclass(frozen=True)
class AttestedKvNode:
    """Discovered Mooncake node verified by hardware attestation."""

    node_id: str
    enclave_type: TeeHardwareEnclave
    measurement_digest: str
    quote_timestamp_ms: int
    is_attested: bool
    ip_endpoint: str
    available_vram_mb: int


@dataclass(frozen=True)
class KvRoutingDecision:
    """Routing resolution for a given prefix hash."""

    prefix_hash: str
    target_node_id: str
    endpoint: str
    enclave_type: TeeHardwareEnclave
    is_confidential_path: bool
    quote_freshness_seconds: float


class ConfidentialKvRouter:
    """Autonomous router dispatching KV cache operations based on attestation status."""

    def __init__(self, max_quote_age_seconds: float = 300.0) -> None:
        self.max_quote_age_s = max_quote_age_seconds
        self._nodes: dict[str, AttestedKvNode] = {}

    def register_node(self, node: AttestedKvNode) -> None:
        """Registers an attested Mooncake node."""
        self._nodes[node.node_id] = node

    def deregister_node(self, node_id: str) -> None:
        """Removes an offline or un-attested node."""
        self._nodes.pop(node_id, None)

    async def route_prefix(
        self,
        prefix_hash: str,
        confidentiality_tier: WorkspaceConfidentialityTier,
    ) -> KvRoutingDecision:
        """Asynchronously selects the most optimal and hardware-secure Mooncake node."""
        return await asyncio.to_thread(self._route_sync, prefix_hash, confidentiality_tier)

    def _route_sync(
        self,
        prefix_hash: str,
        tier: WorkspaceConfidentialityTier,
    ) -> KvRoutingDecision:
        current_time_ms = int(time.time() * 1000)
        is_confidential = tier in (
            WorkspaceConfidentialityTier.CONFIDENTIAL_ENTERPRISE,
            WorkspaceConfidentialityTier.CONFIDENTIAL_GOVERNMENT,
        )

        eligible_nodes: list[tuple[AttestedKvNode, float]] = []

        for node in self._nodes.values():
            age_s = (current_time_ms - node.quote_timestamp_ms) / 1000.0

            # Filter 1: Quote freshness
            if age_s > self.max_quote_age_s:
                continue

            # Filter 2: Attestation validity
            if not node.is_attested:
                continue

            # Filter 3: Confidential tier hardware enforcement
            if is_confidential:
                if node.enclave_type == TeeHardwareEnclave.STANDARD_UNTRUSTED:
                    continue
                if tier == WorkspaceConfidentialityTier.CONFIDENTIAL_GOVERNMENT:
                    # Government requires SEV-SNP or TDX CPU enclave
                    if node.enclave_type not in (TeeHardwareEnclave.AMD_SEV_SNP, TeeHardwareEnclave.INTEL_TDX):
                        continue

            eligible_nodes.append((node, age_s))

        if not eligible_nodes:
            raise PermissionError(
                f"No verified hardware TEE node available matching confidentiality tier '{tier.value}'."
            )

        # Consistent hashing selection over eligible nodes
        h_val = int(hashlib.sha256(prefix_hash.encode("utf-8")).hexdigest()[:8], 16)
        selected_idx = h_val % len(eligible_nodes)
        node, age_s = eligible_nodes[selected_idx]

        return KvRoutingDecision(
            prefix_hash=prefix_hash,
            target_node_id=node.node_id,
            endpoint=node.ip_endpoint,
            enclave_type=node.enclave_type,
            is_confidential_path=node.enclave_type != TeeHardwareEnclave.STANDARD_UNTRUSTED,
            quote_freshness_seconds=round(age_s, 2),
        )
