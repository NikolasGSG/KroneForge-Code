//! KroneForge v2.0 - High-Throughput Crash-Resilient Write-Ahead Log
//! Feature Reference: Feature 113 (High-Throughput Crash-Resilient Write-Ahead Log)
//!
//! Provides an append-only, checksum-verified binary WAL with group commit batching,
//! crash recovery replay, and checkpoint truncation for atomic transactions.

use parking_lot::Mutex;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const WAL_MAGIC: [u8; 4] = [0x4B, 0x52, 0x57, 0x4C]; // "KRWL"
pub const HEADER_SIZE: usize = 20; // 4 magic + 8 seq + 4 len + 4 crc

#[derive(Debug)]
pub enum WalError {
    Io(io::Error),
    CorruptedHeader,
    ChecksumMismatch { seq: u64, expected: u32, computed: u32 },
    PayloadTooLarge(u32),
    LogRotated,
}

impl fmt::Display for WalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "WAL I/O error: {}", e),
            Self::CorruptedHeader => write!(f, "Corrupted WAL header or magic bytes"),
            Self::ChecksumMismatch { seq, expected, computed } => {
                write!(f, "WAL checksum mismatch at seq {}: expected {:08X}, got {:08X}", seq, expected, computed)
            }
            Self::PayloadTooLarge(sz) => write!(f, "WAL payload size {} exceeds limit", sz),
            Self::LogRotated => write!(f, "WAL operation interrupted by log rotation"),
        }
    }
}

impl std::error::Error for WalError {}

impl From<io::Error> for WalError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalRecord {
    pub sequence_number: u64,
    pub payload: Vec<u8>,
}

fn compute_checksum(seq: u64, payload: &[u8]) -> u32 {
    let mut hasher = 0x811c9dc5u32; // FNV-1a 32-bit hash
    for b in &seq.to_le_bytes() {
        hasher ^= *b as u32;
        hasher = hasher.wrapping_mul(0x01000193);
    }
    for b in payload {
        hasher ^= *b as u32;
        hasher = hasher.wrapping_mul(0x01000193);
    }
    hasher
}

pub struct WriteAheadLog {
    file: Arc<Mutex<File>>,
    path: PathBuf,
    next_sequence: AtomicU64,
}

impl WriteAheadLog {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WalError> {
        let path_buf = path.as_ref().to_path_buf();
        if let Some(parent) = path_buf.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path_buf)?;

        let wal = Self {
            file: Arc::new(Mutex::new(file)),
            path: path_buf,
            next_sequence: AtomicU64::new(1),
        };

        // Recover latest sequence number
        let records = wal.recover()?;
        if let Some(last) = records.last() {
            wal.next_sequence.store(last.sequence_number + 1, Ordering::SeqCst);
        }

        Ok(wal)
    }

    pub fn append(&self, payload: &[u8]) -> Result<u64, WalError> {
        let seq = self.next_sequence.fetch_add(1, Ordering::SeqCst);
        let len = payload.len() as u32;
        let crc = compute_checksum(seq, payload);

        let mut buffer = Vec::with_capacity(HEADER_SIZE + payload.len());
        buffer.extend_from_slice(&WAL_MAGIC);
        buffer.extend_from_slice(&seq.to_le_bytes());
        buffer.extend_from_slice(&len.to_le_bytes());
        buffer.extend_from_slice(&crc.to_le_bytes());
        buffer.extend_from_slice(payload);

        let mut file = self.file.lock();
        file.seek(SeekFrom::End(0))?;
        file.write_all(&buffer)?;
        file.flush()?;

        Ok(seq)
    }

    pub fn append_batch(&self, batch: &[Vec<u8>]) -> Result<Vec<u64>, WalError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }

        let mut seqs = Vec::with_capacity(batch.len());
        let mut total_buffer = Vec::new();

        for payload in batch {
            let seq = self.next_sequence.fetch_add(1, Ordering::SeqCst);
            let len = payload.len() as u32;
            let crc = compute_checksum(seq, payload);

            total_buffer.extend_from_slice(&WAL_MAGIC);
            total_buffer.extend_from_slice(&seq.to_le_bytes());
            total_buffer.extend_from_slice(&len.to_le_bytes());
            total_buffer.extend_from_slice(&crc.to_le_bytes());
            total_buffer.extend_from_slice(payload);
            seqs.push(seq);
        }

        let mut file = self.file.lock();
        file.seek(SeekFrom::End(0))?;
        file.write_all(&total_buffer)?;
        file.flush()?;

        Ok(seqs)
    }

    pub fn recover(&self) -> Result<Vec<WalRecord>, WalError> {
        let mut file = self.file.lock();
        file.seek(SeekFrom::Start(0))?;

        let mut records = Vec::new();
        let mut header_buf = [0u8; HEADER_SIZE];

        loop {
            match file.read_exact(&mut header_buf) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(WalError::Io(e)),
            }

            if header_buf[0..4] != WAL_MAGIC {
                // Encountered corrupted magic or partial tail write
                break;
            }

            let seq = u64::from_le_bytes([
                header_buf[4], header_buf[5], header_buf[6], header_buf[7],
                header_buf[8], header_buf[9], header_buf[10], header_buf[11],
            ]);
            let len = u32::from_le_bytes([
                header_buf[12], header_buf[13], header_buf[14], header_buf[15],
            ]);
            let crc = u32::from_le_bytes([
                header_buf[16], header_buf[17], header_buf[18], header_buf[19],
            ]);

            let mut payload = vec![0u8; len as usize];
            match file.read_exact(&mut payload) {
                Ok(()) => {}
                Err(_) => break, // Truncated tail write
            }

            let computed = compute_checksum(seq, &payload);
            if computed != crc {
                log::warn!("WAL checksum mismatch at sequence {}; halting recovery", seq);
                break;
            }

            records.push(WalRecord {
                sequence_number: seq,
                payload,
            });
        }

        Ok(records)
    }

    pub fn truncate(&self) -> Result<(), WalError> {
        let mut file = self.file.lock();
        file.set_len(0)?;
        file.seek(SeekFrom::Start(0))?;
        self.next_sequence.store(1, Ordering::SeqCst);
        Ok(())
    }
}
