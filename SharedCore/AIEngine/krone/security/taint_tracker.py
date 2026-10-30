"""
KroneForge v2.0 - Data Flow Taint Tracker & Context Leak Guard
Feature Reference: Feature 97 (Data Flow Taint Tracker & Context Leak Guard)

Monitors untrusted data flows (web scraping, MCP tool outputs, unverified inputs),
propagates taint metadata, and enforces strict boundary guards before critical sinks.
"""

from __future__ import annotations

import html
import logging
import re
import shlex
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("krone.security.taint_tracker")


class TaintSource(str, Enum):
    EXTERNAL_WEB = "external_web"
    USER_UNTRUSTED = "user_untrusted"
    THIRD_PARTY_TOOL = "third_party_tool"
    ANONYMOUS_P2P = "anonymous_p2p"


class TaintSink(str, Enum):
    SHELL_EXECUTION = "shell_execution"
    FILE_WRITE = "file_write"
    PROMPT_INJECTION = "prompt_injection"
    NETWORK_EGRESS = "network_egress"


class TaintViolationError(Exception):
    """Raised when tainted data reaches an un-sanitized critical sink."""
    pass


@dataclass
class TaintedValue:
    raw_value: str
    sources: Set[TaintSource]
    sanitizers_applied: Set[str] = field(default_factory=set)
    created_at: float = field(default_factory=time.time)
    audit_trace: List[str] = field(default_factory=list)

    @property
    def is_tainted(self) -> bool:
        return len(self.sources) > 0


class DataFlowTaintTracker:
    """
    Enforces Information Flow Security (IFS) by tracking taint labels
    and intercepting dangerous sink invocations.
    """

    def __init__(self) -> None:
        self._audit_log: List[Dict[str, Any]] = []

    def tag_input(self, value: str, source: TaintSource) -> TaintedValue:
        """Tags a new raw string with its untrusted source label."""
        t_val = TaintedValue(
            raw_value=value,
            sources={source},
            audit_trace=[f"Tagged at {time.time()} with source {source.value}"],
        )
        return t_val

    def propagate(self, source_tainted: TaintedValue, new_raw_value: str, operation_name: str) -> TaintedValue:
        """Propagates taint metadata across string transformations."""
        new_val = TaintedValue(
            raw_value=new_raw_value,
            sources=set(source_tainted.sources),
            sanitizers_applied=set(source_tainted.sanitizers_applied),
            audit_trace=source_tainted.audit_trace + [f"Operation: {operation_name}"],
        )
        return new_val

    def apply_sanitizer(self, tainted: TaintedValue, sanitizer_name: str) -> TaintedValue:
        """Applies a sanitizer, registering the defense and neutralizing specific risks."""
        cleaned = tainted.raw_value

        if sanitizer_name == "shell_quote":
            cleaned = shlex.quote(cleaned)
        elif sanitizer_name == "html_escape":
            cleaned = html.escape(cleaned)
        elif sanitizer_name == "strip_control_chars":
            cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", cleaned)
        elif sanitizer_name == "remove_prompt_delimiters":
            cleaned = re.sub(r"(<\|im_start\|>|<\|im_end\|>|\[SYSTEM\])", "", cleaned)

        new_val = TaintedValue(
            raw_value=cleaned,
            sources=set(tainted.sources),
            sanitizers_applied=tainted.sanitizers_applied | {sanitizer_name},
            audit_trace=tainted.audit_trace + [f"Sanitized with {sanitizer_name}"],
        )
        return new_val

    def assert_sink_safe(self, value: Any, sink: TaintSink) -> str:
        """
        Validates that a value is safe to be consumed by the target sink.
        Raises TaintViolationError if an unsafe tainted value is detected.
        """
        if not isinstance(value, TaintedValue):
            return str(value)

        if not value.is_tainted:
            return value.raw_value

        # Check required sanitizers per sink
        is_safe = False
        if sink == TaintSink.SHELL_EXECUTION:
            is_safe = "shell_quote" in value.sanitizers_applied
        elif sink == TaintSink.PROMPT_INJECTION:
            is_safe = "remove_prompt_delimiters" in value.sanitizers_applied
        elif sink == TaintSink.FILE_WRITE:
            is_safe = "strip_control_chars" in value.sanitizers_applied
        elif sink == TaintSink.NETWORK_EGRESS:
            is_safe = True  # Network egress permitted if explicit

        if not is_safe:
            msg = (
                f"Taint policy violation: Tainted data from {list(value.sources)} "
                f"reached sink '{sink.value}' without required sanitizers (applied: {list(value.sanitizers_applied)})"
            )
            self._record_violation(sink, value, msg)
            raise TaintViolationError(msg)

        return value.raw_value

    def _record_violation(self, sink: TaintSink, value: TaintedValue, message: str) -> None:
        logger.warning(message)
        self._audit_log.append({
            "timestamp": time.time(),
            "sink": sink.value,
            "sources": [s.value for s in value.sources],
            "trace": value.audit_trace,
            "snippet": value.raw_value[:100],
        })
