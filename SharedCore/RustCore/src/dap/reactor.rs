//! KroneForge v3.0 - High-Performance Async-to-Sync DAP Reactor
//! Feature Reference: File 171 (DapReactor, DebuggeeState, GenerationCounter)

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot, Mutex, Notify};

#[derive(Debug, Error)]
pub enum DapError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("Protocol error: {0}")]
    Protocol(String),
    #[error("Timeout waiting for debuggee event after {0:?}")]
    Timeout(Duration),
    #[error("Debug adapter process terminated unexpectedly with code: {0:?}")]
    ProcessTerminated(Option<i32>),
}

/// Target runtime debug adapters supported by the reactor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DebugAdapterKind {
    LldbDap,    // Rust / C / C++
    DebugPy,    // Python
    Delve,      // Go
    NodeDebug2, // Node.js / TypeScript
    RubyDebug,  // Ruby
}

impl DebugAdapterKind {
    pub fn executable_name(&self) -> &'static str {
        match self {
            Self::LldbDap => "lldb-dap",
            Self::DebugPy => "debugpy",
            Self::Delve => "dlv",
            Self::NodeDebug2 => "node-debug2",
            Self::RubyDebug => "rdbg",
        }
    }
}

/// Monotonically increasing atomic generation counter for deterministic state transitions.
#[derive(Clone, Debug)]
pub struct GenerationCounter(Arc<AtomicU64>);

impl Default for GenerationCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl GenerationCounter {
    pub fn new() -> Self {
        Self(Arc::new(AtomicU64::new(0)))
    }

    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    pub fn increment(&self) -> u64 {
        self.0.fetch_add(1, Ordering::SeqCst) + 1
    }
}

/// Lifecycle state of the target debuggee process.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DebuggeeState {
    NotStarted,
    Running { generation: u64 },
    Stopped { thread_id: u64, reason: String, generation: u64 },
    Terminated { exit_code: i32, generation: u64 },
}

impl fmt::Display for DebuggeeState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotStarted => write!(f, "NotStarted"),
            Self::Running { generation } => write!(f, "Running(gen={})", generation),
            Self::Stopped { thread_id, reason, generation } => {
                write!(f, "Stopped(thread={}, reason={}, gen={})", thread_id, reason, generation)
            }
            Self::Terminated { exit_code, generation } => {
                write!(f, "Terminated(exit={}, gen={})", exit_code, generation)
            }
        }
    }
}

/// Tokio JSON-RPC Reactor driving debug adapters asynchronously with sync blocking gates.
pub struct DapReactor {
    kind: DebugAdapterKind,
    sequence: AtomicU64,
    generation: GenerationCounter,
    current_state: Arc<Mutex<DebuggeeState>>,
    state_notify: Arc<Notify>,
    is_active: Arc<AtomicBool>,
    pending_requests: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, DapError>>>>>,
    stdin_tx: Option<mpsc::Sender<String>>,
}

impl DapReactor {
    pub fn new(kind: DebugAdapterKind) -> Self {
        Self {
            kind,
            sequence: AtomicU64::new(1),
            generation: GenerationCounter::new(),
            current_state: Arc::new(Mutex::new(DebuggeeState::NotStarted)),
            state_notify: Arc::new(Notify::new()),
            is_active: Arc::new(AtomicBool::new(false)),
            pending_requests: Arc::new(Mutex::new(HashMap::new())),
            stdin_tx: None,
        }
    }

    pub fn kind(&self) -> DebugAdapterKind {
        self.kind
    }

    pub fn generation(&self) -> &GenerationCounter {
        &self.generation
    }

    /// Spawns the adapter process and configures asynchronous framing reader/writers.
    pub async fn launch_adapter(&mut self, custom_args: &[&str]) -> Result<(), DapError> {
        let mut cmd = Command::new(self.kind.executable_name());
        cmd.args(custom_args);
        cmd.stdin(std::process::Stdio::piped());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::null());

        let mut child: Child = cmd.spawn()?;
        let stdin: ChildStdin = child.stdin.take().ok_or_else(|| {
            DapError::Protocol("Failed to acquire stdin handle of debug adapter".to_string())
        })?;
        let stdout: ChildStdout = child.stdout.take().ok_or_else(|| {
            DapError::Protocol("Failed to acquire stdout handle of debug adapter".to_string())
        })?;

        let (stdin_tx, mut stdin_rx) = mpsc::channel::<String>(128);
        self.stdin_tx = Some(stdin_tx);
        self.is_active.store(true, Ordering::SeqCst);

        // Writer task
        tokio::spawn(async move {
            let mut writer = stdin;
            while let Some(msg) = stdin_rx.recv().await {
                let frame = format!("Content-Length: {}\r\n\r\n{}", msg.len(), msg);
                if writer.write_all(frame.as_bytes()).await.is_err() || writer.flush().await.is_err() {
                    break;
                }
            }
        });

        // Reader task
        let pending = self.pending_requests.clone();
        let state_lock = self.current_state.clone();
        let state_notify = self.state_notify.clone();
        let gen_counter = self.generation.clone();
        let is_active = self.is_active.clone();

        tokio::spawn(async move {
            let mut reader = BufReader::new(stdout);
            let mut line_buf = String::new();

            while is_active.load(Ordering::Relaxed) {
                line_buf.clear();
                let bytes_read = match reader.read_line(&mut line_buf).await {
                    Ok(b) => b,
                    Err(_) => break,
                };
                if bytes_read == 0 {
                    break;
                }

                if line_buf.starts_with("Content-Length:") {
                    let len_str = line_buf.trim_start_matches("Content-Length:").trim();
                    let content_len: usize = match len_str.parse() {
                        Ok(l) => l,
                        Err(_) => continue,
                    };

                    // Consume empty \r\n separator line
                    line_buf.clear();
                    let _ = reader.read_line(&mut line_buf).await;

                    // Read exact content payload
                    let mut payload = vec![0u8; content_len];
                    if tokio::io::AsyncReadExt::read_exact(&mut reader, &mut payload).await.is_err() {
                        break;
                    }

                    if let Ok(json_val) = serde_json::from_slice::<Value>(&payload) {
                        Self::dispatch_incoming_frame(
                            json_val,
                            &pending,
                            &state_lock,
                            &state_notify,
                            &gen_counter,
                        ).await;
                    }
                }
            }

            is_active.store(false, Ordering::SeqCst);
            state_notify.notify_waiters();
        });

        Ok(())
    }

    async fn dispatch_incoming_frame(
        val: Value,
        pending: &Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, DapError>>>>>,
        state_lock: &Arc<Mutex<DebuggeeState>>,
        state_notify: &Arc<Notify>,
        gen_counter: &GenerationCounter,
    ) {
        let msg_type = val.get("type").and_then(|v| v.as_str()).unwrap_or("");

        if msg_type == "response" {
            if let Some(req_seq) = val.get("request_seq").and_then(|v| v.as_u64()) {
                let mut map = pending.lock().await;
                if let Some(tx) = map.remove(&req_seq) {
                    let is_success = val.get("success").and_then(|v| v.as_bool()).unwrap_or(false);
                    if is_success {
                        let body = val.get("body").cloned().unwrap_or(Value::Null);
                        let _ = tx.send(Ok(body));
                    } else {
                        let err_msg = val.get("message").and_then(|v| v.as_str()).unwrap_or("Unknown DAP error");
                        let _ = tx.send(Err(DapError::Protocol(err_msg.to_string())));
                    }
                }
            }
        } else if msg_type == "event" {
            let event_name = val.get("event").and_then(|v| v.as_str()).unwrap_or("");
            let body = val.get("body").unwrap_or(&Value::Null);

            let new_state = match event_name {
                "stopped" => {
                    let thread_id = body.get("threadId").and_then(|v| v.as_u64()).unwrap_or(1);
                    let reason = body.get("reason").and_then(|v| v.as_str()).unwrap_or("breakpoint").to_string();
                    let gen = gen_counter.increment();
                    Some(DebuggeeState::Stopped { thread_id, reason, generation: gen })
                }
                "continued" => {
                    let gen = gen_counter.increment();
                    Some(DebuggeeState::Running { generation: gen })
                }
                "terminated" => {
                    let exit_code = body.get("exitCode").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                    let gen = gen_counter.increment();
                    Some(DebuggeeState::Terminated { exit_code, generation: gen })
                }
                _ => None,
            };

            if let Some(st) = new_state {
                let mut current = state_lock.lock().await;
                *current = st;
                state_notify.notify_waiters();
            }
        }
    }

    /// Sends an asynchronous JSON-RPC request to the debug adapter.
    pub async fn send_request(&self, command: &str, arguments: Option<Value>) -> Result<Value, DapError> {
        let seq = self.sequence.fetch_add(1, Ordering::SeqCst);
        let req = serde_json::json!({
            "seq": seq,
            "type": "request",
            "command": command,
            "arguments": arguments.unwrap_or(serde_json::json!({}))
        });

        let (tx, rx) = oneshot::channel();
        {
            let mut map = self.pending_requests.lock().await;
            map.insert(seq, tx);
        }

        let serialized = serde_json::to_string(&req)?;
        if let Some(ref stdin) = self.stdin_tx {
            stdin.send(serialized).await.map_err(|_| {
                DapError::Protocol("Debug adapter input channel closed".to_string())
            })?;
        } else {
            return Err(DapError::Protocol("Debug adapter not launched".to_string()));
        }

        rx.await.map_err(|_| DapError::Protocol("Dropped response channel".to_string()))?
    }

    /// The core deterministic primitive: resumes execution and synchronously blocks
    /// until the target thread hits a breakpoint (StoppedEvent) or terminates.
    pub async fn continue_and_wait(&self, thread_id: u64, timeout: Duration) -> Result<DebuggeeState, DapError> {
        let start_gen = self.generation.get();

        // Send continue request
        let args = serde_json::json!({ "threadId": thread_id });
        self.send_request("continue", Some(args)).await?;

        // Await state transition with timeout
        let sleep_fut = tokio::time::sleep(timeout);
        tokio::pin!(sleep_fut);

        loop {
            tokio::select! {
                _ = &mut sleep_fut => {
                    return Err(DapError::Timeout(timeout));
                }
                _ = self.state_notify.notified() => {
                    let st = self.current_state.lock().await.clone();
                    match st {
                        DebuggeeState::Stopped { generation, .. } if generation > start_gen => {
                            return Ok(st);
                        }
                        DebuggeeState::Terminated { generation, .. } if generation > start_gen => {
                            return Ok(st);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    pub async fn current_state(&self) -> DebuggeeState {
        self.current_state.lock().await.clone()
    }
}
