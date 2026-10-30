pub mod hyperv;
pub mod seccomp;
pub mod wasm_runtime;

use serde::{Deserialize, Serialize};

pub use hyperv::HyperVSandbox;
pub use wasm_runtime::*;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxExecutionRequest {
    pub command: String,
    pub arguments: Vec<String>,
    pub working_dir: Option<String>,
    pub timeout_sec: u64,
    pub memory_limit_mb: u64,
    pub ephemeral_root: Option<String>,
    pub network_isolated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxExecutionResult {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub duration_ms: u64,
    pub memory_peak_mb: u64,
    pub timed_out: bool,
}

pub trait SandboxBackend: Send + Sync {
    fn execute(&self, request: SandboxExecutionRequest) -> Result<SandboxExecutionResult, String>;
}

/// Creates the optimal host sandbox supervisor (Hyper-V / Windows Sandbox on Windows, Firecracker on Linux).
pub fn create_sandbox_supervisor() -> Box<dyn SandboxBackend> {
    #[cfg(target_os = "windows")]
    {
        Box::new(HyperVSandbox::new())
    }
    #[cfg(not(target_os = "windows"))]
    {
        Box::new(hyperv::HyperVSandbox::new())
    }
}
