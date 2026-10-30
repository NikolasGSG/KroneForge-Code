"""
Python AI Engine LSP Bridge and Reverse Notification Bus.
Feature 44: Bidirectional communication bridge synchronizing active IDE editor buffers,
cursor telemetry, and streaming AI diagnostics/code actions directly to the LSP server.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger("krone.ide.lsp_bridge")


@dataclass
class LspDocumentBuffer:
    uri: str
    language_id: str
    version: int
    content: str
    line_count: int
    last_modified: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LspCursorPosition:
    uri: str
    line: int
    character: int
    timestamp: float = field(default_factory=time.time)


class LSPBridgeCoordinator:
    """
    Manages active IDE editor buffer mirrors and coordinates asynchronous notification
    streams between the Python AI Engine and the Rust LSP server.
    """

    def __init__(self) -> None:
        self._buffers: Dict[str, LspDocumentBuffer] = {}
        self._cursors: Dict[str, LspCursorPosition] = {}
        self._listeners: Set[Callable[[str, Dict[str, Any]], Any]] = set()
        self._lock = asyncio.Lock()

    async def register_buffer(
        self,
        uri: str,
        content: str,
        language_id: str = "generic",
        version: int = 1,
    ) -> None:
        """Indexes or updates an active file buffer opened in the editor."""
        async with self._lock:
            lines = content.count("\n") + 1
            buf = LspDocumentBuffer(
                uri=uri,
                language_id=language_id,
                version=version,
                content=content,
                line_count=lines,
                last_modified=time.time(),
            )
            self._buffers[uri] = buf
            logger.debug("LSP Bridge registered buffer: %s (v%d, %d lines)", uri, version, lines)

    async def update_buffer(
        self,
        uri: str,
        content: str,
        version: int,
    ) -> None:
        """Applies full content changes to a tracked document buffer."""
        async with self._lock:
            if uri in self._buffers:
                buf = self._buffers[uri]
                buf.content = content
                buf.version = version
                buf.line_count = content.count("\n") + 1
                buf.last_modified = time.time()
            else:
                lines = content.count("\n") + 1
                self._buffers[uri] = LspDocumentBuffer(
                    uri=uri,
                    language_id="generic",
                    version=version,
                    content=content,
                    line_count=lines,
                    last_modified=time.time(),
                )

    async def close_buffer(self, uri: str) -> None:
        """Removes a closed file buffer from active memory."""
        async with self._lock:
            self._buffers.pop(uri, None)
            self._cursors.pop(uri, None)

    async def update_cursor(self, uri: str, line: int, character: int) -> None:
        """Tracks developer cursor telemetry for context-aware autocompletion."""
        async with self._lock:
            self._cursors[uri] = LspCursorPosition(
                uri=uri,
                line=line,
                character=character,
                timestamp=time.time(),
            )

    async def get_buffer(self, uri: str) -> Optional[LspDocumentBuffer]:
        """Retrieves a tracked document buffer by URI."""
        async with self._lock:
            return self._buffers.get(uri)

    async def get_cursor(self, uri: str) -> Optional[LspCursorPosition]:
        """Retrieves latest cursor coordinate for a given document."""
        async with self._lock:
            return self._cursors.get(uri)

    async def list_open_buffers(self) -> List[Dict[str, Any]]:
        """Returns metadata for all currently open editor documents."""
        async with self._lock:
            return [
                {
                    "uri": b.uri,
                    "language_id": b.language_id,
                    "version": b.version,
                    "line_count": b.line_count,
                    "last_modified": b.last_modified,
                }
                for b in self._buffers.values()
            ]

    def subscribe(self, callback: Callable[[str, Dict[str, Any]], Any]) -> None:
        """Registers a callback for outbound LSP notifications."""
        self._listeners.add(callback)

    def unsubscribe(self, callback: Callable[[str, Dict[str, Any]], Any]) -> None:
        """Removes an active notification callback."""
        self._listeners.discard(callback)

    async def broadcast_notification(self, method: str, params: Dict[str, Any]) -> None:
        """Dispatches an asynchronous notification to all connected listeners."""
        for cb in list(self._listeners):
            try:
                res = cb(method, params)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error("Error dispatching LSP notification %s: %s", method, e)

    async def broadcast_diagnostic(self, uri: str, diagnostics: List[Dict[str, Any]]) -> None:
        """Streams real-time diagnostics to the IDE via `textDocument/publishDiagnostics`."""
        await self.broadcast_notification(
            "textDocument/publishDiagnostics",
            {
                "uri": uri,
                "diagnostics": diagnostics,
            },
        )
