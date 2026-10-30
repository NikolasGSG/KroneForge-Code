"""
KroneForge v2.0 - Dynamic Plugin Manifest & Sandboxed Host Environment
Feature Reference: Feature 72 (Dynamic Plugin Manifest & Sandboxed Host Environment)

Provides dynamic discovery, SHA-256 integrity verification, capability-based
access control, and isolated execution of KroneForge extension plugins.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger("krone.plugins.sandbox")


class PluginPermission(str, Enum):
    FS_READ = "fs:read"
    FS_WRITE = "fs:write"
    NETWORK = "network:egress"
    EXEC_CMD = "exec:cmd"
    LSP_ACCESS = "lsp:access"
    GPU_COMPUTE = "gpu:compute"
    PROMPT_TRANSFORM = "hook:prompt_transform"
    TOOL_INJECTION = "hook:tool_injection"


class PluginStatus(str, Enum):
    REGISTERED = "registered"
    ACTIVE = "active"
    DISABLED = "disabled"
    QUARANTINED = "quarantined"
    ERROR = "error"


class PluginSecurityError(Exception):
    """Raised when a plugin violates its declared security boundaries."""
    pass


class PluginLoadError(Exception):
    """Raised when a plugin fails manifest verification or runtime loading."""
    pass


@dataclass
class PluginManifest:
    plugin_id: str
    name: str
    version: str
    description: str
    author: str
    entrypoint: str
    permissions: List[PluginPermission] = field(default_factory=list)
    allowed_paths: List[str] = field(default_factory=list)
    allowed_domains: List[str] = field(default_factory=list)
    sha256_checksum: str = ""
    min_krone_version: str = "2.0.0"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> PluginManifest:
        perms = [PluginPermission(p) for p in data.get("permissions", []) if p in PluginPermission._value2member_map_]
        return cls(
            plugin_id=data["plugin_id"],
            name=data["name"],
            version=data.get("version", "1.0.0"),
            description=data.get("description", ""),
            author=data.get("author", "Unknown"),
            entrypoint=data["entrypoint"],
            permissions=perms,
            allowed_paths=data.get("allowed_paths", []),
            allowed_domains=data.get("allowed_domains", []),
            sha256_checksum=data.get("sha256_checksum", ""),
            min_krone_version=data.get("min_krone_version", "2.0.0"),
            metadata=data.get("metadata", {}),
        )


class SandboxedPluginContext:
    """Restricted execution context provided to plugins."""

    def __init__(self, manifest: PluginManifest, workspace_root: Path) -> None:
        self._manifest = manifest
        self._workspace_root = workspace_root.resolve()
        self._audit_trail: List[Dict[str, Any]] = []

    @property
    def plugin_id(self) -> str:
        return self._manifest.plugin_id

    def check_permission(self, permission: PluginPermission) -> None:
        if permission not in self._manifest.permissions:
            err = f"Plugin '{self.plugin_id}' lacks declared capability '{permission.value}'"
            self._record_audit("PERMISSION_DENIED", {"permission": permission.value})
            raise PluginSecurityError(err)

    def validate_file_access(self, target_path: str | Path, write: bool = False) -> Path:
        perm = PluginPermission.FS_WRITE if write else PluginPermission.FS_READ
        self.check_permission(perm)

        p = Path(target_path).resolve()
        # Verify if path is within workspace root or allowed_paths
        allowed = False
        try:
            p.relative_to(self._workspace_root)
            allowed = True
        except ValueError:
            for allowed_p in self._manifest.allowed_paths:
                try:
                    p.relative_to(Path(allowed_p).resolve())
                    allowed = True
                    break
                except ValueError:
                    continue

        if not allowed:
            self._record_audit("PATH_TRAVERSAL_BLOCKED", {"path": str(p), "write": write})
            raise PluginSecurityError(f"Plugin '{self.plugin_id}' unauthorized access to '{p}'")

        self._record_audit("FILE_ACCESS_GRANTED", {"path": str(p), "write": write})
        return p

    def validate_network_host(self, host: str) -> None:
        self.check_permission(PluginPermission.NETWORK)
        if "*" in self._manifest.allowed_domains or host in self._manifest.allowed_domains:
            self._record_audit("NETWORK_ALLOWED", {"host": host})
            return

        self._record_audit("NETWORK_BLOCKED", {"host": host})
        raise PluginSecurityError(f"Host '{host}' is not in allowed domains for plugin '{self.plugin_id}'")

    def _record_audit(self, event: str, details: Dict[str, Any]) -> None:
        self._audit_trail.append({"timestamp": time.time(), "event": event, "details": details})


class SandboxedPluginHost:
    """Manages dynamic lifecycle, verification, and sandboxed hook dispatching."""

    def __init__(self, plugin_dir: Optional[str | Path] = None) -> None:
        self._plugin_dir = Path(plugin_dir or Path.home() / ".kroneforge" / "plugins").resolve()
        self._manifests: Dict[str, PluginManifest] = {}
        self._statuses: Dict[str, PluginStatus] = {}
        self._modules: Dict[str, Any] = {}
        self._contexts: Dict[str, SandboxedPluginContext] = {}
        self._hooks: Dict[str, List[Callable[..., Any]]] = {
            "on_prompt_transform": [],
            "on_tool_call": [],
            "on_file_save": [],
            "on_diagnostics": [],
        }
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Discovers and scans plugin directories."""
        await asyncio.to_thread(self._plugin_dir.mkdir, parents=True, exist_ok=True)
        await self.discover_plugins()

    async def discover_plugins(self) -> List[PluginManifest]:
        """Scans plugin directory for manifest.json files."""
        def _scan() -> List[PluginManifest]:
            discovered: List[PluginManifest] = []
            if not self._plugin_dir.exists():
                return discovered

            for entry in self._plugin_dir.iterdir():
                if entry.is_dir():
                    manifest_file = entry / "manifest.json"
                    if manifest_file.exists():
                        try:
                            with open(manifest_file, "r", encoding="utf-8") as f:
                                data = json.load(f)
                            m = PluginManifest.from_json(data)
                            discovered.append(m)
                        except Exception as e:
                            logger.error("Failed to parse plugin manifest in %s: %s", entry, e)
            return discovered

        manifests = await asyncio.to_thread(_scan)
        async with self._lock:
            for m in manifests:
                self._manifests[m.plugin_id] = m
                if m.plugin_id not in self._statuses:
                    self._statuses[m.plugin_id] = PluginStatus.REGISTERED
        return manifests

    async def load_plugin(self, plugin_id: str, workspace_root: Path) -> bool:
        """Verifies plugin checksum, constructs sandboxed context, and imports entrypoint."""
        async with self._lock:
            manifest = self._manifests.get(plugin_id)
            if not manifest:
                raise PluginLoadError(f"Plugin '{plugin_id}' not found in registered manifests.")

            plugin_folder = self._plugin_dir / plugin_id
            entrypoint_path = (plugin_folder / manifest.entrypoint).resolve()

            if not entrypoint_path.exists():
                self._statuses[plugin_id] = PluginStatus.ERROR
                raise PluginLoadError(f"Plugin entrypoint '{entrypoint_path}' does not exist.")

            # Compute and verify SHA-256 checksum if specified
            if manifest.sha256_checksum:
                computed_hash = await asyncio.to_thread(self._compute_file_sha256, entrypoint_path)
                if computed_hash.lower() != manifest.sha256_checksum.lower():
                    self._statuses[plugin_id] = PluginStatus.QUARANTINED
                    raise PluginSecurityError(
                        f"Checksum mismatch for plugin '{plugin_id}'. Expected {manifest.sha256_checksum}, got {computed_hash}"
                    )

            context = SandboxedPluginContext(manifest, workspace_root)
            self._contexts[plugin_id] = context

            try:
                module = await asyncio.to_thread(self._load_module_isolated, plugin_id, entrypoint_path)
                self._modules[plugin_id] = module

                # Register exposed hooks
                if hasattr(module, "register_hooks"):
                    module.register_hooks(context, self._register_hook_callback)

                self._statuses[plugin_id] = PluginStatus.ACTIVE
                logger.info("Successfully loaded and activated plugin: %s v%s", manifest.name, manifest.version)
                return True
            except Exception as e:
                self._statuses[plugin_id] = PluginStatus.ERROR
                logger.error("Exception loading plugin '%s': %s", plugin_id, e)
                raise PluginLoadError(f"Failed to load plugin module: {e}") from e

    def _compute_file_sha256(self, path: Path) -> str:
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _load_module_isolated(self, module_name: str, file_path: Path) -> Any:
        spec = importlib.util.spec_from_file_location(f"krone_plugin_{module_name}", file_path)
        if not spec or not spec.loader:
            raise ImportError(f"Cannot load module spec from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"krone_plugin_{module_name}"] = mod
        spec.loader.exec_module(mod)
        return mod

    def _register_hook_callback(self, hook_name: str, callback: Callable[..., Any]) -> None:
        if hook_name in self._hooks:
            self._hooks[hook_name].append(callback)
            logger.debug("Registered hook callback for '%s'", hook_name)

    async def execute_hook(self, hook_name: str, *args: Any, **kwargs: Any) -> List[Any]:
        """Executes all registered callbacks for a given hook safely."""
        callbacks = self._hooks.get(hook_name, [])
        results: List[Any] = []

        for cb in callbacks:
            try:
                if inspect.iscoroutinefunction(cb):
                    res = await asyncio.wait_for(cb(*args, **kwargs), timeout=5.0)
                else:
                    res = await asyncio.to_thread(cb, *args, **kwargs)
                results.append(res)
            except asyncio.TimeoutError:
                logger.warning("Plugin hook callback '%s' timed out after 5.0s", hook_name)
            except Exception as e:
                logger.error("Error executing hook '%s': %s", hook_name, e)

        return results

    async def disable_plugin(self, plugin_id: str) -> None:
        async with self._lock:
            if plugin_id in self._statuses:
                self._statuses[plugin_id] = PluginStatus.DISABLED
                logger.info("Disabled plugin: %s", plugin_id)

    def get_plugin_summary(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": pid,
                "name": self._manifests[pid].name if pid in self._manifests else "unknown",
                "version": self._manifests[pid].version if pid in self._manifests else "unknown",
                "status": status.value,
                "permissions": [p.value for p in self._manifests[pid].permissions] if pid in self._manifests else [],
            }
            for pid, status in self._statuses.items()
        ]
