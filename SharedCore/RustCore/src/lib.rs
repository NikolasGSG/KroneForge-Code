#![allow(unused)]
#![allow(dead_code)]
#![allow(clippy::all)]

pub mod hardware;
pub mod ipc;
pub mod storage;
pub mod sandbox;
pub mod compute;
pub mod p2p;
pub mod ast;
pub mod dap;
pub mod mcp;
pub mod blt;
pub mod bitnet;
pub mod mooncake;
pub mod eagle;
pub mod mcts;
pub mod profiling;
pub mod lakehouse;
pub mod sheets;
pub mod voice;
pub mod security;
pub mod merkle;
pub mod git;

#[macro_export]
macro_rules! proof_assert {
    ($cond:expr $(,)?) => {
        if cfg!(debug_assertions) {
            let passes: bool = $cond;
            if !passes {
                log::error!("Formal proof assertion failed: {}", stringify!($cond));
            }
        }
    };
    ($cond:expr, $($arg:tt)+) => {
        if cfg!(debug_assertions) {
            let passes: bool = $cond;
            if !passes {
                log::error!("Formal proof assertion failed: {}", format_args!($($arg)+));
            }
        }
    };
}

#[macro_export]
macro_rules! krone_tauri_main {
    () => {
        #[cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
        fn main() {
            app_lib::run();
        }
    };
}

#[macro_export]
macro_rules! krone_tauri_build {
    () => {
        fn main() {
            tauri_build::build();
        }
    };
}

pub mod engine {
    use serde_json::Value;
    use std::path::PathBuf;
    use std::process::Command;
    use tokio::time::{sleep, Duration};

    pub async fn ensure_running() -> Result<u64, String> {
        let temp_dir = std::env::temp_dir();
        let lock_path = temp_dir.join("krone_ipc").join(".krone_ipc.lock");

        let mut port: Option<u64> = None;
        if lock_path.exists() {
            if let Ok(lock_data) = std::fs::read_to_string(&lock_path) {
                if let Ok(lock_json) = serde_json::from_str::<Value>(&lock_data) {
                    if let Some(p) = lock_json.get("port").and_then(|v| v.as_u64()) {
                        port = Some(p);
                    }
                }
            }
        }

        // Verify if currently running engine is responsive
        if let Some(p) = port {
            let url = format!("http://127.0.0.1:{}/api/health", p);
            let client = reqwest::Client::builder()
                .timeout(Duration::from_millis(1500))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new());

            if let Ok(resp) = client.get(&url).send().await {
                if resp.status().is_success() {
                    return Ok(p);
                }
            }
        }

        // Locate Python AI Engine entry point (main.py or server.py)
        let current_exe = std::env::current_exe().unwrap_or_default();
        let mut current_dir = current_exe
            .parent()
            .unwrap_or(std::path::Path::new(""))
            .to_path_buf();
        let mut server_path: Option<PathBuf> = None;

        for _ in 0..7 {
            let main_candidate = current_dir.join("SharedCore").join("AIEngine").join("main.py");
            if main_candidate.is_file() {
                server_path = Some(main_candidate);
                break;
            }
            let server_candidate = current_dir.join("SharedCore").join("AIEngine").join("server.py");
            if server_candidate.is_file() {
                server_path = Some(server_candidate);
                break;
            }
            if !current_dir.pop() {
                break;
            }
        }

        let p_path = server_path.ok_or_else(|| {
            "Could not locate SharedCore/AIEngine/main.py or server.py from executable directory".to_string()
        })?;

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            Command::new("python")
                .arg(&p_path)
                .creation_flags(CREATE_NO_WINDOW)
                .spawn()
                .map_err(|e| format!("Failed to spawn Python engine at {:?}: {}", p_path, e))?;
        }
        #[cfg(not(target_os = "windows"))]
        {
            Command::new("python")
                .arg(&p_path)
                .spawn()
                .map_err(|e| format!("Failed to spawn Python engine at {:?}: {}", p_path, e))?;
        }

        // Poll health endpoint for up to 15 seconds
        for _ in 0..15 {
            sleep(Duration::from_millis(1000)).await;
            if lock_path.exists() {
                if let Ok(lock_data) = std::fs::read_to_string(&lock_path) {
                    if let Ok(lock_json) = serde_json::from_str::<Value>(&lock_data) {
                        if let Some(p) = lock_json.get("port").and_then(|v| v.as_u64()) {
                            let url = format!("http://127.0.0.1:{}/api/health", p);
                            let client = reqwest::Client::builder()
                                .timeout(Duration::from_millis(1000))
                                .build()
                                .unwrap_or_else(|_| reqwest::Client::new());

                            if let Ok(resp) = client.get(&url).send().await {
                                if resp.status().is_success() {
                                    return Ok(p);
                                }
                            }
                        }
                    }
                }
            }
        }

        Err("Failed to start and verify Python AI Engine within 15 seconds timeout.".to_string())
    }
}
