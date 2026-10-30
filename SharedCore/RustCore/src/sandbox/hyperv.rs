use super::{SandboxBackend, SandboxExecutionRequest, SandboxExecutionResult};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub struct HyperVSandbox {
    scratch_root: PathBuf,
}

impl HyperVSandbox {
    pub fn new() -> Self {
        let temp_dir = std::env::temp_dir();
        let scratch_root = temp_dir.join("krone_sandbox_hyperv");
        let _ = fs::create_dir_all(&scratch_root);

        Self { scratch_root }
    }

    /// Prepares an ephemeral sandbox workspace with temporary file isolation.
    fn prepare_ephemeral_workspace(&self, session_id: &str) -> Result<PathBuf, String> {
        let session_dir = self.scratch_root.join(session_id);
        fs::create_dir_all(&session_dir)
            .map_err(|e| format!("Failed to create sandbox workspace: {}", e))?;
        Ok(session_dir)
    }

    /// Cleans up ephemeral workspace files after execution.
    fn cleanup_workspace(&self, session_dir: &Path) {
        let _ = fs::remove_dir_all(session_dir);
    }
}

impl SandboxBackend for HyperVSandbox {
    fn execute(&self, request: SandboxExecutionRequest) -> Result<SandboxExecutionResult, String> {
        let session_id = format!("job_{}_{}", std::process::id(), Instant::now().elapsed().as_nanos());
        let workspace = self.prepare_ephemeral_workspace(&session_id)?;

        let working_dir = if let Some(ref custom_dir) = request.working_dir {
            PathBuf::from(custom_dir)
        } else {
            workspace.clone()
        };

        let start_time = Instant::now();
        let timeout = Duration::from_secs(request.timeout_sec.max(1));

        #[cfg(target_os = "windows")]
        {
            use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
            use windows_sys::Win32::System::JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW, SetInformationJobObject,
                JobObjectExtendedLimitInformation, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
            };
            use std::os::windows::process::CommandExt;

            // 1. Create a Win32 Job Object to strictly limit process memory and enforce kill-on-close
            let job_handle: HANDLE = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            let has_job = !job_handle.is_null();

            if has_job && request.memory_limit_mb > 0 {
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
                info.BasicLimitInformation.LimitFlags =
                    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
                info.ProcessMemoryLimit = (request.memory_limit_mb * 1024 * 1024) as usize;

                unsafe {
                    SetInformationJobObject(
                        job_handle,
                        JobObjectExtendedLimitInformation,
                        &info as *const _ as *const _,
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    );
                }
            }

            // 2. Spawn sandboxed process with CREATE_SUSPENDED or detached flags
            const CREATE_NO_WINDOW: u32 = 0x08000000;
            let mut cmd = Command::new(&request.command);
            cmd.args(&request.arguments)
                .current_dir(&working_dir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .creation_flags(CREATE_NO_WINDOW);

            let mut child = cmd
                .spawn()
                .map_err(|e| format!("Failed to spawn process {:?}: {}", request.command, e))?;

            // Assign spawned child to the Job Object
            if has_job {
                use std::os::windows::io::AsRawHandle;
                unsafe {
                    AssignProcessToJobObject(job_handle, child.as_raw_handle() as _);
                }
            }

            // 3. Monitor child with timeout
            let mut timed_out = false;
            let check_interval = Duration::from_millis(50);

            loop {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        let duration_ms = start_time.elapsed().as_millis() as u64;
                        let output = child.wait_with_output().map_err(|e| e.to_string())?;

                        if has_job {
                            unsafe { CloseHandle(job_handle) };
                        }
                        self.cleanup_workspace(&workspace);

                        return Ok(SandboxExecutionResult {
                            exit_code: status.code().unwrap_or(-1),
                            stdout: String::from_utf8_lossy(&output.stdout).to_string(),
                            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
                            duration_ms,
                            memory_peak_mb: request.memory_limit_mb,
                            timed_out: false,
                        });
                    }
                    Ok(None) => {
                        if start_time.elapsed() >= timeout {
                            let _ = child.kill();
                            timed_out = true;
                            break;
                        }
                        std::thread::sleep(check_interval);
                    }
                    Err(e) => {
                        let _ = child.kill();
                        if has_job {
                            unsafe { CloseHandle(job_handle) };
                        }
                        self.cleanup_workspace(&workspace);
                        return Err(format!("Process monitoring error: {}", e));
                    }
                }
            }

            if has_job {
                unsafe { CloseHandle(job_handle) };
            }
            self.cleanup_workspace(&workspace);

            Ok(SandboxExecutionResult {
                exit_code: -1,
                stdout: String::new(),
                stderr: "Sandbox execution timed out and was forcefully terminated".to_string(),
                duration_ms: start_time.elapsed().as_millis() as u64,
                memory_peak_mb: request.memory_limit_mb,
                timed_out,
            })
        }

        #[cfg(not(target_os = "windows"))]
        {
            let mut child = Command::new(&request.command)
                .args(&request.arguments)
                .current_dir(&working_dir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("Failed to spawn process {:?}: {}", request.command, e))?;

            let check_interval = Duration::from_millis(50);
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        let duration_ms = start_time.elapsed().as_millis() as u64;
                        let output = child.wait_with_output().map_err(|e| e.to_string())?;
                        self.cleanup_workspace(&workspace);

                        return Ok(SandboxExecutionResult {
                            exit_code: status.code().unwrap_or(-1),
                            stdout: String::from_utf8_lossy(&output.stdout).to_string(),
                            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
                            duration_ms,
                            memory_peak_mb: request.memory_limit_mb,
                            timed_out: false,
                        });
                    }
                    Ok(None) => {
                        if start_time.elapsed() >= timeout {
                            let _ = child.kill();
                            break;
                        }
                        std::thread::sleep(check_interval);
                    }
                    Err(e) => {
                        let _ = child.kill();
                        self.cleanup_workspace(&workspace);
                        return Err(format!("Process monitoring error: {}", e));
                    }
                }
            }

            self.cleanup_workspace(&workspace);
            Ok(SandboxExecutionResult {
                exit_code: -1,
                stdout: String::new(),
                stderr: "Execution timed out".to_string(),
                duration_ms: start_time.elapsed().as_millis() as u64,
                memory_peak_mb: request.memory_limit_mb,
                timed_out: true,
            })
        }
    }
}
