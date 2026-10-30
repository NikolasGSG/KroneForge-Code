//! KroneForge v3.0 - DAP State Inspector & Symbol Verification Engine
//! Feature Reference: File 172 (BreakpointSpec, StackFrameSnapshot, ScopeVariableTree, DapInspector)

use super::reactor::{DapError, DapReactor, DebuggeeState};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Specification and verification status of a source code breakpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreakpointSpec {
    pub file_path: PathBuf,
    pub line: usize,
    pub condition: Option<String>,
    pub hit_condition: Option<String>,
    pub is_verified: bool,
}

impl BreakpointSpec {
    pub fn new(path: PathBuf, line: usize) -> Self {
        Self {
            file_path: path,
            line,
            condition: None,
            hit_condition: None,
            is_verified: false,
        }
    }

    pub fn with_condition(mut self, cond: &str) -> Self {
        self.condition = Some(cond.to_string());
        self
    }
}

/// Snapshot of an execution stack frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackFrameSnapshot {
    pub id: u64,
    pub name: String,
    pub source_path: Option<PathBuf>,
    pub line: usize,
    pub column: usize,
}

/// Variable evaluated inside a stack frame or scope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariableEntry {
    pub name: String,
    pub value: String,
    pub type_name: String,
    pub variables_reference: u64,
}

/// Hierarchical variable tree for a scope (e.g. Locals, Globals, Registers).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeVariableTree {
    pub scope_name: String,
    pub variables: Vec<VariableEntry>,
}

/// High-level DAP session inspector driving the 6 core debugging lifecycle stages.
pub struct DapInspector {
    reactor: Arc<DapReactor>,
    host_to_container_mappings: Vec<(PathBuf, PathBuf)>,
}

impl DapInspector {
    pub fn new(reactor: Arc<DapReactor>) -> Self {
        Self {
            reactor,
            host_to_container_mappings: Vec::new(),
        }
    }

    pub fn add_path_mapping(&mut self, host_prefix: PathBuf, container_prefix: PathBuf) {
        self.host_to_container_mappings.push((host_prefix, container_prefix));
    }

    /// Maps a host filesystem path to its container/debuggee destination.
    pub fn map_to_target(&self, host_path: &Path) -> PathBuf {
        for (host, container) in &self.host_to_container_mappings {
            if let Ok(rel) = host_path.strip_prefix(host) {
                return container.join(rel);
            }
        }
        host_path.to_path_buf()
    }

    /// Maps a debuggee target path back to host repository filesystem.
    pub fn map_to_host(&self, target_path: &Path) -> PathBuf {
        for (host, container) in &self.host_to_container_mappings {
            if let Ok(rel) = target_path.strip_prefix(container) {
                return host.join(rel);
            }
        }
        target_path.to_path_buf()
    }

    // ==========================================
    // 6 CORE DAP OPERATIONS
    // ==========================================

    /// Operation 1: Session Start (Initialize & Launch/Attach)
    pub async fn session_start(&self, client_id: &str, program_path: &Path) -> Result<(), DapError> {
        let init_args = serde_json::json!({
            "clientID": client_id,
            "adapterID": self.reactor.kind().executable_name(),
            "linesStartAt1": true,
            "columnsStartAt1": true,
            "pathFormat": "path"
        });

        self.reactor.send_request("initialize", Some(init_args)).await?;

        let launch_args = serde_json::json!({
            "program": program_path.to_string_lossy().to_string(),
            "stopOnEntry": false
        });

        self.reactor.send_request("launch", Some(launch_args)).await?;
        self.reactor.send_request("configurationDone", None).await?;
        Ok(())
    }

    /// Operation 2: Breakpoint (Set source breakpoint with DWARF symbol verification)
    pub async fn set_breakpoint(&self, mut spec: BreakpointSpec) -> Result<BreakpointSpec, DapError> {
        let target_path = self.map_to_target(&spec.file_path);
        let mut bp_obj = serde_json::json!({ "line": spec.line });

        if let Some(ref cond) = spec.condition {
            bp_obj["condition"] = Value::String(cond.clone());
        }
        if let Some(ref hit) = spec.hit_condition {
            bp_obj["hitCondition"] = Value::String(hit.clone());
        }

        let args = serde_json::json!({
            "source": { "path": target_path.to_string_lossy().to_string() },
            "breakpoints": [bp_obj]
        });

        let resp = self.reactor.send_request("setBreakpoints", Some(args)).await?;

        if let Some(bps) = resp.get("breakpoints").and_then(|v| v.as_array()) {
            if let Some(first) = bps.first() {
                spec.is_verified = first.get("verified").and_then(|v| v.as_bool()).unwrap_or(false);
            }
        }

        Ok(spec)
    }

    /// Operation 3: Continue (Execute until next breakpoint or termination)
    pub async fn continue_execution(&self, thread_id: u64, timeout: Duration) -> Result<DebuggeeState, DapError> {
        self.reactor.continue_and_wait(thread_id, timeout).await
    }

    /// Operation 4: Trace (Step Over, Step In, Stack Trace)
    pub async fn step_over(&self, thread_id: u64) -> Result<(), DapError> {
        let args = serde_json::json!({ "threadId": thread_id });
        self.reactor.send_request("next", Some(args)).await.map(|_| ())
    }

    pub async fn step_in(&self, thread_id: u64) -> Result<(), DapError> {
        let args = serde_json::json!({ "threadId": thread_id });
        self.reactor.send_request("stepIn", Some(args)).await.map(|_| ())
    }

    pub async fn get_stack_trace(&self, thread_id: u64) -> Result<Vec<StackFrameSnapshot>, DapError> {
        let args = serde_json::json!({
            "threadId": thread_id,
            "startFrame": 0,
            "levels": 20
        });

        let resp = self.reactor.send_request("stackTrace", Some(args)).await?;
        let mut frames = Vec::new();

        if let Some(raw_frames) = resp.get("stackFrames").and_then(|v| v.as_array()) {
            for f in raw_frames {
                let id = f.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
                let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
                let line = f.get("line").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let column = f.get("column").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let source_path = f.get("source")
                    .and_then(|s| s.get("path"))
                    .and_then(|p| p.as_str())
                    .map(|p| self.map_to_host(Path::new(p)));

                frames.push(StackFrameSnapshot {
                    id,
                    name,
                    source_path,
                    line,
                    column,
                });
            }
        }

        Ok(frames)
    }

    /// Operation 5: Evaluate (Evaluate expression in a given stack frame context)
    pub async fn evaluate_expression(&self, frame_id: u64, expression: &str) -> Result<String, DapError> {
        let args = serde_json::json!({
            "expression": expression,
            "frameId": frame_id,
            "context": "repl"
        });

        let resp = self.reactor.send_request("evaluate", Some(args)).await?;
        let result_str = resp.get("result")
            .and_then(|v| v.as_str())
            .unwrap_or("null")
            .to_string();

        Ok(result_str)
    }

    /// Operation 6: Disconnect (Clean shutdown of target debug session)
    pub async fn disconnect(&self, terminate_target: bool) -> Result<(), DapError> {
        let args = serde_json::json!({
            "restart": false,
            "terminateDebuggee": terminate_target
        });

        self.reactor.send_request("disconnect", Some(args)).await.map(|_| ())
    }
}
