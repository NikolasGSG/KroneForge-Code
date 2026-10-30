"""
Model Context Protocol (MCP 2026) Dynamic Resource Subscriptions Hub.
KroneForge v3.0 Expansion - File 177 (Batch 18).

Provides real-time resource tracking and cache invalidation over MCP:
- Subscriptions to URI patterns (resources/subscribe, resources/unsubscribe)
- Event dispatching for notifications/resources/updated
- SHA-256 content hashing for delta detection
- Asynchronous observer callbacks and zero-copy references
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set

logger = logging.getLogger("krone.tools.mcp_resource_subscriptions")

ObserverCallback = Callable[["ResourceDeltaEvent"], Coroutine[Any, Any, None]]


@dataclass
class ResourceSnapshot:
    """Cached representation of an MCP resource."""
    uri: str
    name: str
    mime_type: Optional[str]
    content_text: Optional[str]
    content_blob_base64: Optional[str]
    content_hash: str
    last_updated_utc: str
    version_counter: int = 1


@dataclass
class ResourceDeltaEvent:
    """Event emitted when an observed MCP resource is modified."""
    uri: str
    server_id: str
    previous_hash: Optional[str]
    new_hash: str
    delta_type: str  # "created", "modified", "deleted"
    timestamp_utc: str
    snapshot: Optional[ResourceSnapshot] = None


@dataclass
class ResourceSubscription:
    """Active subscription record for a specific resource URI."""
    subscription_id: str
    server_id: str
    uri_pattern: str
    is_active: bool = True
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class McpResourceSubscriptionHub:
    """
    Subsystem Hub for managing MCP resource subscriptions across all servers.
    Caches snapshots, detects hash differentials, and distributes delta events.
    """

    def __init__(self) -> None:
        self._subscriptions: Dict[str, ResourceSubscription] = {}
        self._resource_cache: Dict[str, ResourceSnapshot] = {}
        self._observers: Dict[str, Set[ObserverCallback]] = {}
        self._global_observers: Set[ObserverCallback] = set()
        self._tracked_tasks: Set[asyncio.Task[Any]] = set()

    def subscribe(
        self,
        server_id: str,
        uri_pattern: str,
        callback: Optional[ObserverCallback] = None,
    ) -> ResourceSubscription:
        """
        Subscribes to an MCP resource URI pattern.
        Optionally registers a dedicated async observer callback.
        """
        sub_id = hashlib.sha256(f"{server_id}:{uri_pattern}".encode("utf-8")).hexdigest()[:16]
        sub = ResourceSubscription(
            subscription_id=sub_id,
            server_id=server_id,
            uri_pattern=uri_pattern,
            is_active=True,
        )
        self._subscriptions[sub_id] = sub

        if callback is not None:
            if uri_pattern not in self._observers:
                self._observers[uri_pattern] = set()
            self._observers[uri_pattern].add(callback)

        logger.info("Subscribed to resource '%s' on server '%s' (id: %s)", uri_pattern, server_id, sub_id)
        return sub

    def unsubscribe(self, subscription_id: str) -> bool:
        """Cancels an active resource subscription."""
        if subscription_id in self._subscriptions:
            sub = self._subscriptions.pop(subscription_id)
            sub.is_active = False
            logger.info("Unsubscribed from resource '%s'", sub.uri_pattern)
            return True
        return False

    def register_global_observer(self, callback: ObserverCallback) -> None:
        """Registers an observer to receive all resource delta events across servers."""
        self._global_observers.add(callback)

    def remove_global_observer(self, callback: ObserverCallback) -> None:
        """Removes a previously registered global observer."""
        self._global_observers.discard(callback)

    def get_snapshot(self, uri: str) -> Optional[ResourceSnapshot]:
        """Retrieves the latest cached resource snapshot."""
        return self._resource_cache.get(uri)

    async def handle_resource_updated_notification(
        self,
        server_id: str,
        uri: str,
        fetch_content_coro: Optional[Coroutine[Any, Any, Dict[str, Any]]] = None,
    ) -> ResourceDeltaEvent:
        """
        Processes an incoming notifications/resources/updated event.
        Fetches or computes the new content hash and notifies observers.
        """
        previous_snapshot = self._resource_cache.get(uri)
        previous_hash = previous_snapshot.content_hash if previous_snapshot else None

        new_content_text: Optional[str] = None
        new_blob: Optional[str] = None
        mime: Optional[str] = None
        name = uri.split("/")[-1]

        if fetch_content_coro is not None:
            raw_data = await fetch_content_coro
            new_content_text = raw_data.get("text")
            new_blob = raw_data.get("blob")
            mime = raw_data.get("mimeType")
            name = raw_data.get("name", name)

        combined_bytes = (new_content_text or "").encode("utf-8") + (new_blob or "").encode("utf-8")
        new_hash = hashlib.sha256(combined_bytes).hexdigest()

        delta_type = "created" if previous_snapshot is None else "modified"
        version_counter = (previous_snapshot.version_counter + 1) if previous_snapshot else 1

        now_iso = datetime.now(timezone.utc).isoformat()
        new_snapshot = ResourceSnapshot(
            uri=uri,
            name=name,
            mime_type=mime,
            content_text=new_content_text,
            content_blob_base64=new_blob,
            content_hash=new_hash,
            last_updated_utc=now_iso,
            version_counter=version_counter,
        )
        self._resource_cache[uri] = new_snapshot

        event = ResourceDeltaEvent(
            uri=uri,
            server_id=server_id,
            previous_hash=previous_hash,
            new_hash=new_hash,
            delta_type=delta_type,
            timestamp_utc=now_iso,
            snapshot=new_snapshot,
        )

        await self._dispatch_event(event)
        return event

    async def _dispatch_event(self, event: ResourceDeltaEvent) -> None:
        """Distributes a delta event to matching URI pattern callbacks and global observers."""
        target_callbacks: List[ObserverCallback] = list(self._global_observers)

        for pattern, cbs in self._observers.items():
            if pattern == event.uri or pattern == "*" or event.uri.startswith(pattern.rstrip("*")):
                target_callbacks.extend(cbs)

        for cb in target_callbacks:
            task = asyncio.create_task(cb(event))
            self._tracked_tasks.add(task)
            task.add_done_callback(self._tracked_tasks.discard)
