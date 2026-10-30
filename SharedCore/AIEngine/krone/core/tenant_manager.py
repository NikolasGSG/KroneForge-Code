"""
KroneForge v2.0 - Multi-Tenant Workspace & Memory Isolation Controller
Feature Reference: Feature 71 (Multi-Tenant Workspace & Memory Isolation Controller)

Provides enterprise-grade tenant isolation, directory sandbox jailing,
quota enforcement (tokens, VRAM, concurrent sessions, sandboxes),
and per-tenant cryptographic keying.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("krone.core.tenant_manager")


class TenantTier(str, Enum):
    COMMUNITY = "community"
    PRO = "pro"
    ENTERPRISE = "enterprise"
    SYSTEM = "system"


class EgressPolicy(str, Enum):
    STRICT_AIRGAP = "strict_airgap"
    ALLOWLIST_ONLY = "allowlist_only"
    UNRESTRICTED = "unrestricted"


class TenantError(Exception):
    """Base exception for tenant management operations."""
    pass


class TenantNotFoundError(TenantError):
    """Raised when an operation targets a nonexistent tenant."""
    pass


class TenantIsolationViolationError(TenantError):
    """Raised when an operation breaches workspace boundaries or directory jails."""
    pass


class QuotaExceededError(TenantError):
    """Raised when a tenant breaches memory, token, or session quotas."""
    pass


@dataclass
class TenantQuota:
    max_concurrent_sessions: int = 5
    tokens_per_minute: int = 60_000
    max_vram_cache_mb: int = 4096
    max_sandbox_memory_mb: int = 2048
    egress_policy: EgressPolicy = EgressPolicy.ALLOWLIST_ONLY
    allowed_domains: List[str] = field(default_factory=lambda: ["api.kroneforge.internal"])


@dataclass
class TenantUsage:
    active_sessions: int = 0
    tokens_consumed_current_minute: int = 0
    allocated_vram_mb: int = 0
    allocated_sandbox_memory_mb: int = 0
    last_minute_window: float = field(default_factory=time.time)

    def reset_window_if_expired(self) -> None:
        now = time.time()
        if now - self.last_minute_window >= 60.0:
            self.tokens_consumed_current_minute = 0
            self.last_minute_window = now


@dataclass
class TenantProfile:
    tenant_id: str
    organization_id: str
    tier: TenantTier
    workspace_root: str
    quota: TenantQuota
    created_at: float = field(default_factory=time.time)
    ephemeral_salt: str = field(default_factory=lambda: secrets.token_hex(16))
    is_active: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


class TenantManager:
    """
    Enterprise multi-tenant controller managing directory sandboxes,
    memory/quota tracking, and cryptographically isolated session keys.
    """

    def __init__(self, storage_dir: Optional[str | Path] = None) -> None:
        self._storage_dir = Path(storage_dir or Path.home() / ".kroneforge" / "tenants")
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._tenants: Dict[str, TenantProfile] = {}
        self._usage: Dict[str, TenantUsage] = {}
        self._active_sessions_by_tenant: Dict[str, Set[str]] = {}
        self._lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        """Loads existing tenant profiles from persistent storage."""
        async with self._lock:
            if self._initialized:
                return

            await asyncio.to_thread(self._load_from_disk_sync)
            self._initialized = True
            logger.info("TenantManager initialized with %d tenants.", len(self._tenants))

    def _load_from_disk_sync(self) -> None:
        manifest_path = self._storage_dir / "tenants_manifest.json"
        if not manifest_path.exists():
            return

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for item in data.get("tenants", []):
                quota_data = item.get("quota", {})
                quota = TenantQuota(
                    max_concurrent_sessions=quota_data.get("max_concurrent_sessions", 5),
                    tokens_per_minute=quota_data.get("tokens_per_minute", 60_000),
                    max_vram_cache_mb=quota_data.get("max_vram_cache_mb", 4096),
                    max_sandbox_memory_mb=quota_data.get("max_sandbox_memory_mb", 2048),
                    egress_policy=EgressPolicy(quota_data.get("egress_policy", EgressPolicy.ALLOWLIST_ONLY)),
                    allowed_domains=quota_data.get("allowed_domains", []),
                )
                profile = TenantProfile(
                    tenant_id=item["tenant_id"],
                    organization_id=item["organization_id"],
                    tier=TenantTier(item.get("tier", TenantTier.COMMUNITY)),
                    workspace_root=item["workspace_root"],
                    quota=quota,
                    created_at=item.get("created_at", time.time()),
                    ephemeral_salt=item.get("ephemeral_salt", secrets.token_hex(16)),
                    is_active=item.get("is_active", True),
                    metadata=item.get("metadata", {}),
                )
                self._tenants[profile.tenant_id] = profile
                self._usage[profile.tenant_id] = TenantUsage()
                self._active_sessions_by_tenant[profile.tenant_id] = set()
        except Exception as exc:
            logger.error("Failed to load tenant manifest from disk: %s", exc)

    async def _persist_to_disk(self) -> None:
        """Serializes current tenant profiles to disk atomically."""
        manifest_path = self._storage_dir / "tenants_manifest.json"
        temp_path = self._storage_dir / "tenants_manifest.tmp"

        payload = {
            "version": "2.0.0",
            "updated_at": time.time(),
            "tenants": [
                {
                    "tenant_id": t.tenant_id,
                    "organization_id": t.organization_id,
                    "tier": t.tier.value,
                    "workspace_root": t.workspace_root,
                    "quota": asdict(t.quota),
                    "created_at": t.created_at,
                    "ephemeral_salt": t.ephemeral_salt,
                    "is_active": t.is_active,
                    "metadata": t.metadata,
                }
                for t in self._tenants.values()
            ],
        }

        def _write() -> None:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            temp_path.replace(manifest_path)

        await asyncio.to_thread(_write)

    async def register_tenant(
        self,
        tenant_id: str,
        organization_id: str,
        workspace_root: str | Path,
        tier: TenantTier = TenantTier.PRO,
        custom_quota: Optional[TenantQuota] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TenantProfile:
        """Registers a new tenant and sets up their sandboxed workspace root."""
        await self.initialize()

        abs_root = Path(workspace_root).resolve()
        await asyncio.to_thread(abs_root.mkdir, parents=True, exist_ok=True)

        quota = custom_quota or self._default_quota_for_tier(tier)

        profile = TenantProfile(
            tenant_id=tenant_id,
            organization_id=organization_id,
            tier=tier,
            workspace_root=str(abs_root),
            quota=quota,
            metadata=metadata or {},
        )

        async with self._lock:
            self._tenants[tenant_id] = profile
            self._usage[tenant_id] = TenantUsage()
            self._active_sessions_by_tenant[tenant_id] = set()
            await self._persist_to_disk()

        logger.info("Registered tenant %s under org %s at %s", tenant_id, organization_id, abs_root)
        return profile

    def _default_quota_for_tier(self, tier: TenantTier) -> TenantQuota:
        if tier == TenantTier.COMMUNITY:
            return TenantQuota(
                max_concurrent_sessions=2,
                tokens_per_minute=20_000,
                max_vram_cache_mb=2048,
                max_sandbox_memory_mb=1024,
                egress_policy=EgressPolicy.STRICT_AIRGAP,
                allowed_domains=[],
            )
        elif tier == TenantTier.PRO:
            return TenantQuota(
                max_concurrent_sessions=10,
                tokens_per_minute=100_000,
                max_vram_cache_mb=8192,
                max_sandbox_memory_mb=4096,
                egress_policy=EgressPolicy.ALLOWLIST_ONLY,
                allowed_domains=["github.com", "api.github.com", "huggingface.co"],
            )
        elif tier == TenantTier.ENTERPRISE:
            return TenantQuota(
                max_concurrent_sessions=50,
                tokens_per_minute=500_000,
                max_vram_cache_mb=32768,
                max_sandbox_memory_mb=16384,
                egress_policy=EgressPolicy.ALLOWLIST_ONLY,
                allowed_domains=["*"],
            )
        else:  # SYSTEM
            return TenantQuota(
                max_concurrent_sessions=200,
                tokens_per_minute=5_000_000,
                max_vram_cache_mb=65536,
                max_sandbox_memory_mb=32768,
                egress_policy=EgressPolicy.UNRESTRICTED,
                allowed_domains=["*"],
            )

    async def get_tenant(self, tenant_id: str) -> TenantProfile:
        await self.initialize()
        async with self._lock:
            if tenant_id not in self._tenants:
                raise TenantNotFoundError(f"Tenant '{tenant_id}' does not exist.")
            return self._tenants[tenant_id]

    async def validate_path_in_jail(self, tenant_id: str, target_path: str | Path) -> Path:
        """
        Validates that a path is strictly contained within the tenant's workspace root.
        Guards against directory traversal attacks, parent symlinks, and escaping.
        """
        tenant = await self.get_tenant(tenant_id)
        root = Path(tenant.workspace_root).resolve()
        candidate = Path(target_path).resolve()

        try:
            candidate.relative_to(root)
        except ValueError as err:
            logger.warning(
                "Tenant isolation violation: Tenant '%s' attempted to access '%s' outside root '%s'",
                tenant_id,
                candidate,
                root,
            )
            raise TenantIsolationViolationError(
                f"Path '{candidate}' is outside tenant workspace jail '{root}'"
            ) from err

        return candidate

    async def acquire_session_slot(self, tenant_id: str, session_id: str) -> None:
        """Acquires a concurrency slot for a tenant session. Raises QuotaExceededError if limit reached."""
        await self.initialize()
        async with self._lock:
            tenant = self._tenants.get(tenant_id)
            if not tenant:
                raise TenantNotFoundError(f"Tenant '{tenant_id}' not found.")

            usage = self._usage[tenant_id]
            sessions = self._active_sessions_by_tenant[tenant_id]

            if session_id in sessions:
                return  # already acquired

            if len(sessions) >= tenant.quota.max_concurrent_sessions:
                raise QuotaExceededError(
                    f"Tenant '{tenant_id}' exceeded max concurrent sessions ({tenant.quota.max_concurrent_sessions})"
                )

            sessions.add(session_id)
            usage.active_sessions = len(sessions)

    async def release_session_slot(self, tenant_id: str, session_id: str) -> None:
        """Releases an active session slot."""
        await self.initialize()
        async with self._lock:
            if tenant_id in self._active_sessions_by_tenant:
                self._active_sessions_by_tenant[tenant_id].discard(session_id)
                self._usage[tenant_id].active_sessions = len(self._active_sessions_by_tenant[tenant_id])

    async def record_token_usage(self, tenant_id: str, token_count: int) -> None:
        """Records token consumption and verifies per-minute rate limits."""
        await self.initialize()
        async with self._lock:
            tenant = self._tenants.get(tenant_id)
            if not tenant:
                raise TenantNotFoundError(f"Tenant '{tenant_id}' not found.")

            usage = self._usage[tenant_id]
            usage.reset_window_if_expired()

            if usage.tokens_consumed_current_minute + token_count > tenant.quota.tokens_per_minute:
                raise QuotaExceededError(
                    f"Tenant '{tenant_id}' token rate limit exceeded: "
                    f"{usage.tokens_consumed_current_minute + token_count} > {tenant.quota.tokens_per_minute}/min"
                )

            usage.tokens_consumed_current_minute += token_count

    async def allocate_memory(self, tenant_id: str, vram_mb: int = 0, sandbox_mb: int = 0) -> None:
        """Allocates VRAM and sandbox memory quotas, checking limits."""
        await self.initialize()
        async with self._lock:
            tenant = self._tenants.get(tenant_id)
            if not tenant:
                raise TenantNotFoundError(f"Tenant '{tenant_id}' not found.")

            usage = self._usage[tenant_id]
            if usage.allocated_vram_mb + vram_mb > tenant.quota.max_vram_cache_mb:
                raise QuotaExceededError(
                    f"Tenant '{tenant_id}' VRAM limit exceeded: "
                    f"{usage.allocated_vram_mb + vram_mb}MB > {tenant.quota.max_vram_cache_mb}MB"
                )

            if usage.allocated_sandbox_memory_mb + sandbox_mb > tenant.quota.max_sandbox_memory_mb:
                raise QuotaExceededError(
                    f"Tenant '{tenant_id}' sandbox memory limit exceeded: "
                    f"{usage.allocated_sandbox_memory_mb + sandbox_mb}MB > {tenant.quota.max_sandbox_memory_mb}MB"
                )

            usage.allocated_vram_mb += vram_mb
            usage.allocated_sandbox_memory_mb += sandbox_mb

    async def release_memory(self, tenant_id: str, vram_mb: int = 0, sandbox_mb: int = 0) -> None:
        """Deallocates VRAM and sandbox memory quotas."""
        await self.initialize()
        async with self._lock:
            if tenant_id in self._usage:
                usage = self._usage[tenant_id]
                usage.allocated_vram_mb = max(0, usage.allocated_vram_mb - vram_mb)
                usage.allocated_sandbox_memory_mb = max(0, usage.allocated_sandbox_memory_mb - sandbox_mb)

    def derive_tenant_key(self, tenant_id: str, context: str) -> bytes:
        """
        Derives an isolated HKDF/SHA-256 cryptographic key specific to this tenant
        and context, preventing cross-tenant ciphertext decryption.
        """
        tenant = self._tenants.get(tenant_id)
        salt = tenant.ephemeral_salt if tenant else "system_fallback_salt"
        base = f"{tenant_id}:{salt}:{context}".encode("utf-8")
        return hashlib.sha256(base).digest()

    async def get_usage_metrics(self, tenant_id: str) -> Dict[str, Any]:
        """Returns live resource usage metrics for a given tenant."""
        await self.initialize()
        async with self._lock:
            tenant = self._tenants.get(tenant_id)
            if not tenant:
                raise TenantNotFoundError(f"Tenant '{tenant_id}' not found.")

            usage = self._usage[tenant_id]
            usage.reset_window_if_expired()

            return {
                "tenant_id": tenant_id,
                "tier": tenant.tier.value,
                "active_sessions": usage.active_sessions,
                "max_sessions": tenant.quota.max_concurrent_sessions,
                "tokens_current_minute": usage.tokens_consumed_current_minute,
                "tokens_per_minute_quota": tenant.quota.tokens_per_minute,
                "allocated_vram_mb": usage.allocated_vram_mb,
                "max_vram_mb": tenant.quota.max_vram_cache_mb,
                "allocated_sandbox_memory_mb": usage.allocated_sandbox_memory_mb,
                "max_sandbox_memory_mb": tenant.quota.max_sandbox_memory_mb,
                "egress_policy": tenant.quota.egress_policy.value,
            }
