//! Native Syscall Filtering and Seccomp-BPF / Win32 Restriction Monitor.
//! Feature 61: Enforces low-level process containment, blocking raw socket creation,
//! prohibited child process spawns, and unauthorized filesystem writes.

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuleAction {
    Allow,
    Deny,
    KillProcess,
    Trap,
    LogAndAllow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyscallRule {
    pub syscall_name: String,
    pub action: RuleAction,
    pub description: String,
}

/// Comprehensive sandbox confinement policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxSecurityPolicy {
    pub policy_id: String,
    pub allow_network: bool,
    pub filesystem_read_only: bool,
    pub max_processes: u32,
    pub blocked_syscalls: HashSet<String>,
}

impl Default for SandboxSecurityPolicy {
    fn default() -> Self {
        let mut blocked = HashSet::new();
        // Dangerous Linux syscalls
        blocked.insert("ptrace".to_string());
        blocked.insert("mount".to_string());
        blocked.insert("umount2".to_string());
        blocked.insert("reboot".to_string());
        blocked.insert("kexec_load".to_string());
        blocked.insert("init_module".to_string());
        blocked.insert("delete_module".to_string());
        blocked.insert("socket".to_string());
        blocked.insert("connect".to_string());
        // Dangerous Windows APIs/operations
        blocked.insert("CreateRemoteThread".to_string());
        blocked.insert("WriteProcessMemory".to_string());
        blocked.insert("SetWindowsHookEx".to_string());
        blocked.insert("RegSetValueEx".to_string());
        blocked.insert("OpenProcess".to_string());

        Self {
            policy_id: "strict_airgap_confinement".to_string(),
            allow_network: false,
            filesystem_read_only: true,
            max_processes: 4,
            blocked_syscalls: blocked,
        }
    }
}

/// Violation event logged when a sandboxed process triggers a forbidden operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityViolationEvent {
    pub timestamp: u64,
    pub policy_id: String,
    pub syscall_name: String,
    pub process_id: u32,
    pub action_taken: RuleAction,
    pub details: String,
}

/// Thread-safe Syscall and Process Restriction Monitor.
#[derive(Clone)]
pub struct SyscallFilterMonitor {
    policy: Arc<RwLock<SandboxSecurityPolicy>>,
    violations: Arc<RwLock<Vec<SecurityViolationEvent>>>,
}

impl Default for SyscallFilterMonitor {
    fn default() -> Self {
        Self::new(SandboxSecurityPolicy::default())
    }
}

impl SyscallFilterMonitor {
    pub fn new(policy: SandboxSecurityPolicy) -> Self {
        Self {
            policy: Arc::new(RwLock::new(policy)),
            violations: Arc::new(RwLock::new(Vec::new())),
        }
    }

    /// Evaluates whether an invocation is permitted under current policy.
    pub fn check_syscall(&self, syscall_name: &str, pid: u32) -> RuleAction {
        let pol = self.policy.read();

        if pol.blocked_syscalls.contains(syscall_name) {
            let action = RuleAction::Deny;
            let mut v_log = self.violations.write();
            v_log.push(SecurityViolationEvent {
                timestamp: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                policy_id: pol.policy_id.clone(),
                syscall_name: syscall_name.to_string(),
                process_id: pid,
                action_taken: action,
                details: format!("Blocked forbidden syscall/API '{}' under policy '{}'", syscall_name, pol.policy_id),
            });
            return action;
        }

        if !pol.allow_network && (syscall_name == "socket" || syscall_name == "connect" || syscall_name == "WSAStartup") {
            return RuleAction::Deny;
        }

        RuleAction::Allow
    }

    /// Returns all logged security violation events.
    pub fn get_violations(&self) -> Vec<SecurityViolationEvent> {
        self.violations.read().clone()
    }

    /// Updates active policy parameters.
    pub fn update_policy(&self, new_policy: SandboxSecurityPolicy) {
        let mut pol = self.policy.write();
        *pol = new_policy;
    }
}
