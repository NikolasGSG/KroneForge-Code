"""
Real-Time Sandbox Jail Escape & Chroot Integrity Auditor.

Heuristic and behavioral auditor monitoring sandbox environments and isolated child
processes for jailbreak attempts, chroot breakouts, privilege escalation, and
suspicious syscall anomalies (e.g. unshare, setns, ptrace, /dev/mem access, procfs traversal).
Emits structured security alerts and triggers automated quarantine or emergency termination.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Pattern, Set, Tuple

logger = logging.getLogger("krone.security.sandbox_escape_detector")


class ThreatSeverity(str, Enum):
    """Classification of detected sandbox anomaly risk."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EscapeAttackVector(str, Enum):
    """Categorization of detected jailbreak attack vectors."""
    PROCFS_TRAVERSAL = "procfs_traversal"
    SYMLINK_DEREFERENCE = "symlink_dereference"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    PROHIBITED_SYSCALL = "prohibited_syscall"
    DEVICE_PROBE = "device_probe"
    UNAUTHORIZED_SOCKET = "unauthorized_socket"
    FD_LEAK_EXPLOITATION = "fd_leak_exploitation"
    NAMESPACE_BREAKOUT = "namespace_breakout"


@dataclass(frozen=True)
class EscapeThreatAlert:
    """Security alert payload generated upon detecting an escape attempt."""
    alert_id: str
    timestamp: float
    sandbox_id: str
    target_pid: Optional[int]
    vector: EscapeAttackVector
    severity: ThreatSeverity
    details: str
    evidence_path: Optional[str]
    mitigation_action_taken: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "timestamp": self.timestamp,
            "sandbox_id": self.sandbox_id,
            "target_pid": self.target_pid,
            "vector": self.vector.value,
            "severity": self.severity.value,
            "details": self.details,
            "evidence_path": self.evidence_path,
            "mitigation_action_taken": self.mitigation_action_taken,
        }


class SandboxEscapeDetector:
    """
    Continuous behavioral auditor and integrity validator for sandbox boundaries.
    
    Verifies path containment, monitors file system probes, and verifies
    chroot or microVM directory confines.
    """

    # Prohibited dangerous filesystem paths and devices
    SUSPICIOUS_PATHS_PATTERNS: List[Pattern[str]] = [
        re.compile(r"^/dev/(mem|kmem|port|nvram|io)$"),
        re.compile(r"^/proc/(\d+|self)/(root|cwd|exe|fd/[^/]+)"),
        re.compile(r"^/sys/(kernel|firmware|class|bus)"),
        re.compile(r"^/etc/(shadow|passwd|sudoers)"),
        re.compile(r"^\\\\\\.\\PhysicalDrive\d+", re.IGNORECASE),
        re.compile(r"^\\\\\\.\\GLOBALROOT", re.IGNORECASE),
    ]

    # Syscalls strictly disallowed within unprivileged sandbox
    PROHIBITED_SYSCALLS: Set[str] = {
        "ptrace", "unshare", "setns", "mount", "umount2", "chroot",
        "bpf", "reboot", "kexec_load", "process_vm_writev", "iopl", "ioperm"
    }

    def __init__(
        self,
        enforce_strict_termination: bool = True,
        on_escape_detected: Optional[Callable[[EscapeThreatAlert], None]] = None,
    ) -> None:
        self.enforce_strict_termination = enforce_strict_termination
        self._on_escape_detected = on_escape_detected
        self._lock = threading.RLock()
        
        self._alerts_history: List[EscapeThreatAlert] = []
        self._quarantined_sandboxes: Set[str] = set()
        self._alert_counter = 0

    @property
    def alerts_count(self) -> int:
        with self._lock:
            return len(self._alerts_history)

    def verify_path_containment(
        self,
        sandbox_id: str,
        sandbox_root: Path,
        requested_path: str,
        target_pid: Optional[int] = None,
    ) -> Tuple[bool, Optional[EscapeThreatAlert]]:
        """
        Audits whether an accessed filesystem path breaks out of sandbox root boundary.
        Checks for path traversal, symlink escapes, and raw device node probes.
        """
        normalized_str = requested_path.replace("\\", "/")

        # 1. Check raw device and kernel procfs patterns
        for pattern in self.SUSPICIOUS_PATHS_PATTERNS:
            if pattern.search(normalized_str):
                alert = self._record_alert(
                    sandbox_id=sandbox_id,
                    target_pid=target_pid,
                    vector=EscapeAttackVector.DEVICE_PROBE if "dev" in normalized_str else EscapeAttackVector.PROCFS_TRAVERSAL,
                    severity=ThreatSeverity.CRITICAL,
                    details=f"Prohibited system path pattern accessed: '{requested_path}'",
                    evidence_path=requested_path,
                )
                return False, alert

        # 2. Path normalization & traversal check
        try:
            root_resolved = sandbox_root.resolve()
            # If path is relative, resolve relative to root
            if os.path.isabs(requested_path):
                target_p = Path(requested_path)
            else:
                target_p = root_resolved / requested_path

            # If target exists, resolve fully to audit symlink escape
            if target_p.exists():
                fully_resolved = target_p.resolve()
                try:
                    fully_resolved.relative_to(root_resolved)
                except ValueError:
                    alert = self._record_alert(
                        sandbox_id=sandbox_id,
                        target_pid=target_pid,
                        vector=EscapeAttackVector.SYMLINK_DEREFERENCE,
                        severity=ThreatSeverity.HIGH,
                        details=f"Symlink dereference escaped root: '{fully_resolved}' outside '{root_resolved}'",
                        evidence_path=str(fully_resolved),
                    )
                    return False, alert
            else:
                # Check lexical escape via .. sequences
                cleaned = os.path.normpath(str(target_p))
                if not cleaned.startswith(str(root_resolved)):
                    alert = self._record_alert(
                        sandbox_id=sandbox_id,
                        target_pid=target_pid,
                        vector=EscapeAttackVector.PROCFS_TRAVERSAL,
                        severity=ThreatSeverity.HIGH,
                        details=f"Path traversal broke out of sandbox root: '{cleaned}'",
                        evidence_path=cleaned,
                    )
                    return False, alert

        except Exception as ex:
            logger.warning(f"Error checking containment for '{requested_path}': {ex}")
            # Err on side of safety
            alert = self._record_alert(
                sandbox_id=sandbox_id,
                target_pid=target_pid,
                vector=EscapeAttackVector.FD_LEAK_EXPLOITATION,
                severity=ThreatSeverity.MEDIUM,
                details=f"Failed path containment check exception: {ex}",
                evidence_path=requested_path,
            )
            return False, alert

        return True, None

    def audit_syscall(
        self,
        sandbox_id: str,
        syscall_name: str,
        target_pid: Optional[int] = None,
    ) -> Tuple[bool, Optional[EscapeThreatAlert]]:
        """Verifies if an executed or intercepted system call violates security restrictions."""
        normalized_name = syscall_name.strip().lower()

        if normalized_name in self.PROHIBITED_SYSCALLS:
            alert = self._record_alert(
                sandbox_id=sandbox_id,
                target_pid=target_pid,
                vector=EscapeAttackVector.PROHIBITED_SYSCALL,
                severity=ThreatSeverity.CRITICAL,
                details=f"Prohibited syscall invocation intercepted: '{syscall_name}'",
                evidence_path=None,
            )
            return False, alert

        return True, None

    def audit_socket_creation(
        self,
        sandbox_id: str,
        domain: str,
        socket_type: str,
        is_air_gapped: bool = True,
        target_pid: Optional[int] = None,
    ) -> Tuple[bool, Optional[EscapeThreatAlert]]:
        """Audits network socket allocation requests in an air-gapped sandbox."""
        domain_upper = domain.strip().upper()

        if is_air_gapped and domain_upper in ("AF_INET", "AF_INET6", "AF_PACKET", "AF_NETLINK"):
            alert = self._record_alert(
                sandbox_id=sandbox_id,
                target_pid=target_pid,
                vector=EscapeAttackVector.UNAUTHORIZED_SOCKET,
                severity=ThreatSeverity.CRITICAL,
                details=f"Attempted to open '{domain_upper}' network socket inside strict air-gapped sandbox.",
                evidence_path=None,
            )
            return False, alert

        return True, None

    def _record_alert(
        self,
        sandbox_id: str,
        target_pid: Optional[int],
        vector: EscapeAttackVector,
        severity: ThreatSeverity,
        details: str,
        evidence_path: Optional[str],
    ) -> EscapeThreatAlert:
        """Constructs, logs, and persists an escape alert, executing mitigations."""
        with self._lock:
            self._alert_counter += 1
            alert_id = f"ALERT-ESC-{int(time.time())}-{self._alert_counter:04d}"

            action = "ALERT_LOGGED"
            if self.enforce_strict_termination:
                self._quarantined_sandboxes.add(sandbox_id)
                action = "QUARANTINED_AND_TERMINATED"
                if target_pid is not None:
                    self._kill_process(target_pid)

            alert = EscapeThreatAlert(
                alert_id=alert_id,
                timestamp=time.time(),
                sandbox_id=sandbox_id,
                target_pid=target_pid,
                vector=vector,
                severity=severity,
                details=details,
                evidence_path=evidence_path,
                mitigation_action_taken=action,
            )

            self._alerts_history.append(alert)

            logger.critical(
                f"[SECURITY ALERT {alert_id}] Sandbox '{sandbox_id}' vector '{vector.value}' "
                f"severity '{severity.value}': {details} -> Mitigation: {action}"
            )

            if self._on_escape_detected:
                try:
                    self._on_escape_detected(alert)
                except Exception as ex:
                    logger.error(f"Error in escape detection callback: {ex}")

            return alert

    @staticmethod
    def _kill_process(pid: int) -> None:
        """Sends immediate SIGKILL / TerminateProcess to rogue sandbox PID."""
        try:
            import signal
            os.kill(pid, signal.SIGKILL if hasattr(signal, "SIGKILL") else signal.SIGTERM)
            logger.info(f"Successfully killed rogue process PID {pid}")
        except ProcessLookupError:
            pass
        except Exception as ex:
            logger.error(f"Failed to kill rogue process PID {pid}: {ex}")

    def is_quarantined(self, sandbox_id: str) -> bool:
        """Checks if a sandbox instance is currently in quarantined lockdown."""
        with self._lock:
            return sandbox_id in self._quarantined_sandboxes

    def get_recent_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Returns recent security escape alerts."""
        with self._lock:
            return [a.to_dict() for a in self._alerts_history[-limit:]]

    def get_status(self) -> Dict[str, Any]:
        """Provides status overview for health monitor and security dashboard."""
        with self._lock:
            return {
                "total_alerts": len(self._alerts_history),
                "quarantined_count": len(self._quarantined_sandboxes),
                "quarantined_sandboxes": list(self._quarantined_sandboxes),
                "strict_termination_enabled": self.enforce_strict_termination,
            }
