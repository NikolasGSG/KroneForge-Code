//! KroneForge v2.0 - Native Unix Domain Socket / Windows Named Pipe IPC Multiplexer
//! Feature Reference: Feature 76 (Native Unix Domain Socket / Windows Named Pipe IPC Multiplexer)
//!
//! Provides ultra-low latency, length-prefixed binary/JSON IPC communication
//! between RustCore, Desktop UI (Tauri), LSP, and the Python AIEngine daemon.

use std::fmt;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub const MAX_PAYLOAD_BYTES: u32 = 64 * 1024 * 1024; // 64 MB maximum frame size
pub const HEADER_SIZE: usize = 8; // 4 bytes len + 4 bytes msg_type

#[derive(Debug)]
pub enum IpcTransportError {
    Io(io::Error),
    FramingError(String),
    PayloadTooLarge(u32),
    ConnectionClosed,
    Timeout,
}

impl fmt::Display for IpcTransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "IPC I/O error: {}", e),
            Self::FramingError(msg) => write!(f, "IPC framing error: {}", msg),
            Self::PayloadTooLarge(sz) => write!(f, "Payload size {} exceeds limit of {} bytes", sz, MAX_PAYLOAD_BYTES),
            Self::ConnectionClosed => write!(f, "IPC connection closed unexpectedly"),
            Self::Timeout => write!(f, "IPC operation timed out"),
        }
    }
}

impl std::error::Error for IpcTransportError {}

impl From<io::Error> for IpcTransportError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Length-prefixed binary message frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcFrame {
    pub msg_type: u32,
    pub payload: Vec<u8>,
}

impl IpcFrame {
    pub fn new(msg_type: u32, payload: Vec<u8>) -> Self {
        Self { msg_type, payload }
    }

    pub fn encode(&self) -> Result<Vec<u8>, IpcTransportError> {
        let len = self.payload.len() as u32;
        if len > MAX_PAYLOAD_BYTES {
            return Err(IpcTransportError::PayloadTooLarge(len));
        }

        let mut buf = Vec::with_capacity(HEADER_SIZE + self.payload.len());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&self.msg_type.to_le_bytes());
        buf.extend_from_slice(&self.payload);
        Ok(buf)
    }
}

/// Reads a single length-prefixed frame from an asynchronous stream.
pub async fn read_frame<R: AsyncReadExt + Unpin>(reader: &mut R) -> Result<IpcFrame, IpcTransportError> {
    let mut header = [0u8; HEADER_SIZE];
    reader.read_exact(&mut header).await.map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            IpcTransportError::ConnectionClosed
        } else {
            IpcTransportError::Io(e)
        }
    })?;

    let payload_len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let msg_type = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);

    if payload_len > MAX_PAYLOAD_BYTES {
        return Err(IpcTransportError::PayloadTooLarge(payload_len));
    }

    let mut payload = vec![0u8; payload_len as usize];
    reader.read_exact(&mut payload).await.map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            IpcTransportError::ConnectionClosed
        } else {
            IpcTransportError::Io(e)
        }
    })?;

    Ok(IpcFrame { msg_type, payload })
}

/// Writes a single length-prefixed frame to an asynchronous stream.
pub async fn write_frame<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    frame: &IpcFrame,
) -> Result<(), IpcTransportError> {
    let encoded = frame.encode()?;
    writer.write_all(&encoded).await?;
    writer.flush().await?;
    Ok(())
}

/// Resolves platform-specific IPC channel identifier.
pub fn format_ipc_endpoint(channel: &str) -> String {
    #[cfg(windows)]
    {
        format!(r"\\.\pipe\kroneforge_ipc_{}", channel)
    }
    #[cfg(not(windows))]
    {
        format!("/tmp/kroneforge_ipc_{}.sock", channel)
    }
}

pub struct IpcServer {
    channel: String,
    endpoint: String,
    is_running: Arc<AtomicBool>,
}

impl IpcServer {
    pub fn new(channel: &str) -> Self {
        Self {
            channel: channel.to_string(),
            endpoint: format_ipc_endpoint(channel),
            is_running: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn is_running(&self) -> bool {
        self.is_running.load(Ordering::SeqCst)
    }

    pub fn stop(&self) {
        self.is_running.store(false, Ordering::SeqCst);
    }

    #[cfg(windows)]
    pub async fn start<F, Fut>(&self, handler: F) -> Result<(), IpcTransportError>
    where
        F: Fn(IpcFrame) -> Fut + Send + Sync + 'static + Clone,
        Fut: std::future::Future<Output = Option<IpcFrame>> + Send + 'static,
    {
        use tokio::net::windows::named_pipe::ServerOptions;

        self.is_running.store(true, Ordering::SeqCst);
        let mut server = ServerOptions::new()
            .first_pipe_instance(true)
            .max_instances(16)
            .create(&self.endpoint)?;

        log::info!("IPC Named Pipe Server listening on {}", self.endpoint);

        while self.is_running.load(Ordering::SeqCst) {
            server.connect().await?;
            let connected_pipe = server;

            // Prepare next instance before spawning handler
            server = ServerOptions::new().create(&self.endpoint)?;

            let handler_fn = handler.clone();
            tokio::spawn(async move {
                let (mut reader, mut writer) = tokio::io::split(connected_pipe);
                loop {
                    match read_frame(&mut reader).await {
                        Ok(frame) => {
                            if let Some(resp) = handler_fn(frame).await {
                                if let Err(e) = write_frame(&mut writer, &resp).await {
                                    log::error!("Failed to write IPC response: {}", e);
                                    break;
                                }
                            }
                        }
                        Err(IpcTransportError::ConnectionClosed) => break,
                        Err(e) => {
                            log::warn!("IPC error on pipe: {}", e);
                            break;
                        }
                    }
                }
            });
        }

        Ok(())
    }

    #[cfg(not(windows))]
    pub async fn start<F, Fut>(&self, handler: F) -> Result<(), IpcTransportError>
    where
        F: Fn(IpcFrame) -> Fut + Send + Sync + 'static + Clone,
        Fut: std::future::Future<Output = Option<IpcFrame>> + Send + 'static,
    {
        use tokio::net::UnixListener;

        let _ = std::fs::remove_file(&self.endpoint);
        let listener = UnixListener::bind(&self.endpoint)?;
        self.is_running.store(true, Ordering::SeqCst);
        log::info!("IPC Unix Domain Socket Server listening on {}", self.endpoint);

        while self.is_running.load(Ordering::SeqCst) {
            let (stream, _) = listener.accept().await?;
            let handler_fn = handler.clone();

            tokio::spawn(async move {
                let (mut reader, mut writer) = tokio::io::split(stream);
                loop {
                    match read_frame(&mut reader).await {
                        Ok(frame) => {
                            if let Some(resp) = handler_fn(frame).await {
                                if let Err(e) = write_frame(&mut writer, &resp).await {
                                    log::error!("Failed to write IPC response: {}", e);
                                    break;
                                }
                            }
                        }
                        Err(IpcTransportError::ConnectionClosed) => break,
                        Err(e) => {
                            log::warn!("IPC error on UDS: {}", e);
                            break;
                        }
                    }
                }
            });
        }

        let _ = std::fs::remove_file(&self.endpoint);
        Ok(())
    }
}

pub struct IpcClient {
    endpoint: String,
}

impl IpcClient {
    pub fn new(channel: &str) -> Self {
        Self {
            endpoint: format_ipc_endpoint(channel),
        }
    }

    #[cfg(windows)]
    pub async fn request_response(&self, req: &IpcFrame) -> Result<IpcFrame, IpcTransportError> {
        use tokio::net::windows::named_pipe::ClientOptions;

        let pipe = ClientOptions::new().open(&self.endpoint)?;
        let (mut reader, mut writer) = tokio::io::split(pipe);

        write_frame(&mut writer, req).await?;
        read_frame(&mut reader).await
    }

    #[cfg(not(windows))]
    pub async fn request_response(&self, req: &IpcFrame) -> Result<IpcFrame, IpcTransportError> {
        use tokio::net::UnixStream;

        let stream = UnixStream::connect(&self.endpoint).await?;
        let (mut reader, mut writer) = tokio::io::split(stream);

        write_frame(&mut writer, req).await?;
        read_frame(&mut reader).await
    }
}
