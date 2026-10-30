"""
Fine-Grained Attribute-Based Access Control (ABAC) and RBAC Engine.
Feature 63: Contextual permission evaluation validating user roles, resource sensitivity,
file path globs, and environmental attributes under a strict deny-by-default security model.
"""

from __future__ import annotations

import fnmatch
import logging
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("krone.security.rbac_policy")


class Role(str, Enum):
    ADMIN = "admin"
    LEAD_ARCHITECT = "lead_architect"
    DEVELOPER = "developer"
    SECURITY_AUDITOR = "security_auditor"
    FINANCE_ANALYST = "finance_analyst"
    LEGAL_COUNSEL = "legal_counsel"
    GUEST = "guest"


class Permission(str, Enum):
    FILE_READ = "file:read"
    FILE_WRITE = "file:write"
    AST_PATCH = "ast:patch"
    SHELL_EXEC = "shell:exec"
    SANDBOX_EXEC = "sandbox:exec"
    SECRET_READ = "secret:read"
    SECRET_WRITE = "secret:write"
    CLUSTER_ADMIN = "cluster:admin"
    MODEL_INFERENCE = "model:inference"
    CODE_DEPLOY = "code:deploy"


class SensitivityLevel(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    CRITICAL_VAULT = "critical_vault"


@dataclass
class AccessDecision:
    allowed: bool
    reason: str
    matched_role: str
    evaluated_permission: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AccessControlEngine:
    """
    Evaluates role permissions and contextual ABAC attributes, enforcing strict
    boundary protection across files, secret vaults, and execution sandboxes.
    """

    ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
        Role.ADMIN: set(Permission),
        Role.LEAD_ARCHITECT: {
            Permission.FILE_READ, Permission.FILE_WRITE, Permission.AST_PATCH,
            Permission.SANDBOX_EXEC, Permission.MODEL_INFERENCE, Permission.CODE_DEPLOY,
        },
        Role.DEVELOPER: {
            Permission.FILE_READ, Permission.FILE_WRITE, Permission.AST_PATCH,
            Permission.SANDBOX_EXEC, Permission.MODEL_INFERENCE,
        },
        Role.SECURITY_AUDITOR: {
            Permission.FILE_READ, Permission.SANDBOX_EXEC, Permission.MODEL_INFERENCE,
        },
        Role.FINANCE_ANALYST: {
            Permission.FILE_READ, Permission.FILE_WRITE, Permission.MODEL_INFERENCE,
        },
        Role.LEGAL_COUNSEL: {
            Permission.FILE_READ, Permission.FILE_WRITE, Permission.MODEL_INFERENCE,
        },
        Role.GUEST: {
            Permission.FILE_READ, Permission.MODEL_INFERENCE,
        },
    }

    # Vertical-specific path restrictions
    VERTICAL_GUARDS: List[Tuple[str, Set[Role]]] = [
        ("Verticals/Finance/**", {Role.ADMIN, Role.FINANCE_ANALYST, Role.LEAD_ARCHITECT}),
        ("Verticals/Legal/**", {Role.ADMIN, Role.LEGAL_COUNSEL, Role.LEAD_ARCHITECT}),
        (".krone/vault/**", {Role.ADMIN}),
        ("SharedCore/RustCore/**", {Role.ADMIN, Role.LEAD_ARCHITECT, Role.SECURITY_AUDITOR}),
    ]

    @classmethod
    def evaluate(
        cls,
        role: Role | str,
        permission: Permission | str,
        resource_path: Optional[str] = None,
        sensitivity: SensitivityLevel = SensitivityLevel.INTERNAL,
    ) -> AccessDecision:
        """
        Evaluates an access request against role definitions, vertical path guards,
        and data sensitivity levels.
        """
        role_enum = Role(role) if isinstance(role, str) else role
        perm_enum = Permission(permission) if isinstance(permission, str) else permission

        allowed_perms = cls.ROLE_PERMISSIONS.get(role_enum, set())

        # 1. Base permission verification
        if perm_enum not in allowed_perms:
            return AccessDecision(
                allowed=False,
                reason=f"Role '{role_enum.value}' lacks permission '{perm_enum.value}'",
                matched_role=role_enum.value,
                evaluated_permission=perm_enum.value,
            )

        # 2. Critical vault guard
        if sensitivity == SensitivityLevel.CRITICAL_VAULT and role_enum != Role.ADMIN:
            return AccessDecision(
                allowed=False,
                reason=f"Access to '{sensitivity.value}' resources restricted strictly to Admin",
                matched_role=role_enum.value,
                evaluated_permission=perm_enum.value,
            )

        # 3. Vertical file path glob guard
        if resource_path:
            norm_path = resource_path.replace("\\", "/")
            for pattern, allowed_roles in cls.VERTICAL_GUARDS:
                if fnmatch.fnmatch(norm_path, pattern):
                    if role_enum not in allowed_roles:
                        return AccessDecision(
                            allowed=False,
                            reason=f"Path '{norm_path}' matches guard '{pattern}' restricted to {list(r.value for r in allowed_roles)}",
                            matched_role=role_enum.value,
                            evaluated_permission=perm_enum.value,
                        )

        return AccessDecision(
            allowed=True,
            reason="Access authorized under RBAC/ABAC policy",
            matched_role=role_enum.value,
            evaluated_permission=perm_enum.value,
        )

    @classmethod
    def enforce(
        cls,
        role: Role | str,
        permission: Permission | str,
        resource_path: Optional[str] = None,
        sensitivity: SensitivityLevel = SensitivityLevel.INTERNAL,
    ) -> None:
        """Enforces access, raising PermissionError if denied."""
        decision = cls.evaluate(role, permission, resource_path, sensitivity)
        if not decision.allowed:
            logger.warning("Access DENIED: %s", decision.reason)
            raise PermissionError(f"[KroneForge Security Policy] {decision.reason}")
