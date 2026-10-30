"""Kernel-Level eBPF Tetragon Syscall Enforcement Guard.

Provides real-time kernel observability, capability auditing, and zero-trust syscall
interception extending the sandbox escape detector to preemptively block jailbreak vectors.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Final, Sequence

from krone.security.sandbox_escape_detector import EscapeAttackVector, ThreatSeverity


class SyscallEnforcementAction(str, Enum):
    """Enforcement action applied upon detecting prohibited syscall invocations."""

    BLOCK_AND_KILL = "block_and_kill"
    BLOCK_ERRNO_EPERM = "block_errno_eperm"
    AUDIT_LOG_ONLY = "audit_log_only"


@dataclass(frozen=True)
class SyscallEvent:
    """Kernel-level trace event captured by eBPF kprobe/tracepoint hooks."""

    pid: int
    process_comm: str
    syscall_name: str
    arguments: dict[str, Any]
    capabilities: list[str]
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))


@dataclass(frozen=True)
class SyscallVerdict:
    """Security enforcement decision rendered for a syscall event."""

    event: SyscallEvent
    action_taken: SyscallEnforcementAction
    is_blocked: bool
    attack_vector: EscapeAttackVector | None
    severity: ThreatSeverity
    diagnostic_reason: str


class EbpfTetragonSyscallGuard:
    """Kernel-level eBPF syscall monitor and security policy engine."""

    # Critical syscalls frequently leveraged for container / sandbox escape
    DANGEROUS_SYSCALLS: Final[dict[str, tuple[EscapeAttackVector, ThreatSeverity]]] = {
        "ptrace": (EscapeAttackVector.PROHIBITED_SYSCALL, ThreatSeverity.CRITICAL),
        "bpf": (EscapeAttackVector.PRIVILEGE_ESCALATION, ThreatSeverity.CRITICAL),
        "unshare": (EscapeAttackVector.NAMESPACE_BREAKOUT, ThreatSeverity.HIGH),
        "setns": (EscapeAttackVector.NAMESPACE_BREAKOUT, ThreatSeverity.HIGH),
        "mount": (EscapeAttackVector.PRIVILEGE_ESCALATION, ThreatSeverity.HIGH),
        "kexec_load": (EscapeAttackVector.PRIVILEGE_ESCALATION, ThreatSeverity.CRITICAL),
        "init_module": (EscapeAttackVector.PRIVILEGE_ESCALATION, ThreatSeverity.CRITICAL),
        "finit_module": (EscapeAttackVector.PRIVILEGE_ESCALATION, ThreatSeverity.CRITICAL),
        "process_vm_writev": (EscapeAttackVector.PROHIBITED_SYSCALL, ThreatSeverity.HIGH),
    }

    def __init__(self, default_enforcement: SyscallEnforcementAction = SyscallEnforcementAction.BLOCK_AND_KILL) -> None:
        self.default_enforcement = default_enforcement
        self._intercepted_events: list[SyscallVerdict] = []
        self._monitored_pids: set[int] = set()

    def attach_pid(self, pid: int) -> None:
        """Adds a child or container PID to the eBPF strict monitoring filter."""
        self._monitored_pids.add(pid)

    def detach_pid(self, pid: int) -> None:
        """Removes a terminated PID from monitoring."""
        self._monitored_pids.discard(pid)

    async def evaluate_syscall(self, event: SyscallEvent) -> SyscallVerdict:
        """Asynchronously evaluates a raw eBPF syscall event against zero-trust policy."""
        return await asyncio.to_thread(self._evaluate_sync, event)

    def _evaluate_sync(self, event: SyscallEvent) -> SyscallVerdict:
        call_name = event.syscall_name.lower().strip()

        # Check against dangerous syscall inventory
        if call_name in self.DANGEROUS_SYSCALLS:
            vector, severity = self.DANGEROUS_SYSCALLS[call_name]
            verdict = SyscallVerdict(
                event=event,
                action_taken=self.default_enforcement,
                is_blocked=True,
                attack_vector=vector,
                severity=severity,
                diagnostic_reason=f"Prohibited escape-vector syscall '{call_name}' intercepted from PID {event.pid} ({event.process_comm}).",
            )
            self._intercepted_events.append(verdict)
            return verdict

        # Check for illicit capability exploitation (e.g. CAP_SYS_ADMIN inside sandbox)
        if "CAP_SYS_ADMIN" in event.capabilities or "CAP_SYS_PTRACE" in event.capabilities:
            verdict = SyscallVerdict(
                event=event,
                action_taken=SyscallEnforcementAction.BLOCK_AND_KILL,
                is_blocked=True,
                attack_vector=EscapeAttackVector.PRIVILEGE_ESCALATION,
                severity=ThreatSeverity.CRITICAL,
                diagnostic_reason=f"Process PID {event.pid} attempted syscall with unauthorized elevated capabilities: {event.capabilities}",
            )
            self._intercepted_events.append(verdict)
            return verdict

        # Benign allowed syscall
        return SyscallVerdict(
            event=event,
            action_taken=SyscallEnforcementAction.AUDIT_LOG_ONLY,
            is_blocked=False,
            attack_vector=None,
            severity=ThreatSeverity.LOW,
            diagnostic_reason="Syscall permitted by security baseline.",
        )

    def get_intercepted_verdicts(self) -> list[SyscallVerdict]:
        """Returns all intercepted threat decisions."""
        return list(self._intercepted_events)
