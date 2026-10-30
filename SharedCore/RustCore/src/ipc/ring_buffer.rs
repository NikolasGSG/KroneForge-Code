use memmap2::{MmapMut, MmapOptions};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const RING_MAGIC: u32 = 0x4B524F4E; // "KRON"
const CHUNK_MAGIC: u32 = 0x54454E53; // "TENS"
const HEADER_SIZE: usize = 64;
const CHUNK_HEADER_SIZE: usize = 24;

/// Header structure stored at offset 0 of the memory-mapped buffer.
#[repr(C)]
pub struct RingBufferHeader {
    pub magic: u32,
    pub version: u32,
    pub capacity: u64,
    pub write_head: AtomicU64,
    pub read_head: AtomicU64,
    pub dropped_chunks: AtomicU64,
    pub reserved: [u64; 2],
}

#[derive(Debug, Clone)]
pub struct TensorChunk {
    pub tag: u64,
    pub timestamp_ns: u64,
    pub data: Vec<u8>,
}

/// Shared Memory Ring Buffer Writer for streaming quantized tensors.
pub struct ShmRingBufferWriter {
    mmap: MmapMut,
    capacity: usize,
    _file: File,
    path: PathBuf,
}

impl ShmRingBufferWriter {
    pub fn create(name: &str, capacity_bytes: usize) -> Result<Self, String> {
        let temp_dir = std::env::temp_dir();
        let path = temp_dir.join(format!("krone_shm_{}.bin", name));

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)
            .map_err(|e| format!("Failed to create shm backing file {:?}: {}", path, e))?;

        let total_size = HEADER_SIZE + capacity_bytes;
        file.set_len(total_size as u64)
            .map_err(|e| format!("Failed to truncate shm file: {}", e))?;

        let mut mmap = unsafe {
            MmapOptions::new()
                .map_mut(&file)
                .map_err(|e| format!("Failed to mmap shm file: {}", e))?
        };

        // Initialize header
        let header_ptr = mmap.as_mut_ptr() as *mut RingBufferHeader;
        unsafe {
            (*header_ptr).magic = RING_MAGIC;
            (*header_ptr).version = 1;
            (*header_ptr).capacity = capacity_bytes as u64;
            (*header_ptr).write_head.store(0, Ordering::Release);
            (*header_ptr).read_head.store(0, Ordering::Release);
            (*header_ptr).dropped_chunks.store(0, Ordering::Release);
        }

        mmap.flush().map_err(|e| format!("Failed to flush shm header: {}", e))?;

        Ok(Self {
            mmap,
            capacity: capacity_bytes,
            _file: file,
            path,
        })
    }

    pub fn write_chunk(&mut self, tag: u64, payload: &[u8]) -> Result<usize, String> {
        let total_chunk_size = CHUNK_HEADER_SIZE + payload.len();
        if total_chunk_size > self.capacity {
            return Err(format!(
                "Payload size {} exceeds ring buffer capacity {}",
                payload.len(),
                self.capacity
            ));
        }

        let header_ptr = self.mmap.as_mut_ptr() as *mut RingBufferHeader;
        let write_head = unsafe { (*header_ptr).write_head.load(Ordering::Acquire) };
        let read_head = unsafe { (*header_ptr).read_head.load(Ordering::Acquire) };

        // Check if buffer would overflow
        let used = write_head.saturating_sub(read_head) as usize;
        if used + total_chunk_size > self.capacity {
            unsafe {
                (*header_ptr).dropped_chunks.fetch_add(1, Ordering::Relaxed);
            }
            return Err("Ring buffer full: backpressure active".to_string());
        }

        let offset = HEADER_SIZE + (write_head as usize % self.capacity);
        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);

        // Linear write if it fits before wrap-around, otherwise contiguous wrap
        if offset + total_chunk_size <= HEADER_SIZE + self.capacity {
            let chunk_slice = &mut self.mmap[offset..offset + total_chunk_size];
            chunk_slice[0..4].copy_from_slice(&CHUNK_MAGIC.to_le_bytes());
            chunk_slice[4..8].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            chunk_slice[8..16].copy_from_slice(&tag.to_le_bytes());
            chunk_slice[16..24].copy_from_slice(&now_ns.to_le_bytes());
            chunk_slice[24..].copy_from_slice(payload);
        } else {
            // Write chunk header and payload spanning the ring boundary
            let mut chunk_bytes = Vec::with_capacity(total_chunk_size);
            chunk_bytes.extend_from_slice(&CHUNK_MAGIC.to_le_bytes());
            chunk_bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            chunk_bytes.extend_from_slice(&tag.to_le_bytes());
            chunk_bytes.extend_from_slice(&now_ns.to_le_bytes());
            chunk_bytes.extend_from_slice(payload);

            let first_part = (HEADER_SIZE + self.capacity) - offset;
            self.mmap[offset..offset + first_part].copy_from_slice(&chunk_bytes[0..first_part]);
            let second_part = total_chunk_size - first_part;
            self.mmap[HEADER_SIZE..HEADER_SIZE + second_part]
                .copy_from_slice(&chunk_bytes[first_part..]);
        }

        unsafe {
            (*header_ptr)
                .write_head
                .fetch_add(total_chunk_size as u64, Ordering::Release);
        }

        Ok(payload.len())
    }

    pub fn flush(&self) -> Result<(), String> {
        self.mmap.flush().map_err(|e| format!("Flush failed: {}", e))
    }
}

/// Shared Memory Ring Buffer Reader for consuming quantized tensors.
pub struct ShmRingBufferReader {
    mmap: MmapMut,
    capacity: usize,
    _file: File,
    path: PathBuf,
}

impl ShmRingBufferReader {
    pub fn open(name: &str) -> Result<Self, String> {
        let temp_dir = std::env::temp_dir();
        let path = temp_dir.join(format!("krone_shm_{}.bin", name));

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| format!("Failed to open shm file {:?}: {}", path, e))?;

        let mmap = unsafe {
            MmapOptions::new()
                .map_mut(&file)
                .map_err(|e| format!("Failed to mmap shm file: {}", e))?
        };

        let header_ptr = mmap.as_ptr() as *const RingBufferHeader;
        let magic = unsafe { (*header_ptr).magic };
        if magic != RING_MAGIC {
            return Err("Invalid shm ring buffer magic token".to_string());
        }

        let capacity = unsafe { (*header_ptr).capacity as usize };

        Ok(Self {
            mmap,
            capacity,
            _file: file,
            path,
        })
    }

    pub fn read_chunk(&mut self) -> Result<Option<TensorChunk>, String> {
        let header_ptr = self.mmap.as_mut_ptr() as *mut RingBufferHeader;
        let write_head = unsafe { (*header_ptr).write_head.load(Ordering::Acquire) };
        let read_head = unsafe { (*header_ptr).read_head.load(Ordering::Acquire) };

        if read_head >= write_head {
            return Ok(None);
        }

        let offset = HEADER_SIZE + (read_head as usize % self.capacity);

        // Read chunk header
        let mut header_buf = [0u8; CHUNK_HEADER_SIZE];
        if offset + CHUNK_HEADER_SIZE <= HEADER_SIZE + self.capacity {
            header_buf.copy_from_slice(&self.mmap[offset..offset + CHUNK_HEADER_SIZE]);
        } else {
            let first = (HEADER_SIZE + self.capacity) - offset;
            header_buf[0..first].copy_from_slice(&self.mmap[offset..offset + first]);
            let second = CHUNK_HEADER_SIZE - first;
            header_buf[first..].copy_from_slice(&self.mmap[HEADER_SIZE..HEADER_SIZE + second]);
        }

        let magic = u32::from_le_bytes(
            header_buf[0..4]
                .try_into()
                .map_err(|_| "Invalid ring buffer magic byte conversion".to_string())?,
        );
        if magic != CHUNK_MAGIC {
            return Err("Corrupted tensor chunk magic in ring buffer".to_string());
        }

        let payload_len = u32::from_le_bytes(
            header_buf[4..8]
                .try_into()
                .map_err(|_| "Invalid ring buffer payload length byte conversion".to_string())?,
        ) as usize;
        let tag = u64::from_le_bytes(
            header_buf[8..16]
                .try_into()
                .map_err(|_| "Invalid ring buffer tag byte conversion".to_string())?,
        );
        let timestamp_ns = u64::from_le_bytes(
            header_buf[16..24]
                .try_into()
                .map_err(|_| "Invalid ring buffer timestamp byte conversion".to_string())?,
        );

        let payload_offset = (offset + CHUNK_HEADER_SIZE - HEADER_SIZE) % self.capacity + HEADER_SIZE;
        let mut payload = vec![0u8; payload_len];

        if payload_offset + payload_len <= HEADER_SIZE + self.capacity {
            payload.copy_from_slice(&self.mmap[payload_offset..payload_offset + payload_len]);
        } else {
            let first = (HEADER_SIZE + self.capacity) - payload_offset;
            payload[0..first].copy_from_slice(&self.mmap[payload_offset..payload_offset + first]);
            let second = payload_len - first;
            payload[first..].copy_from_slice(&self.mmap[HEADER_SIZE..HEADER_SIZE + second]);
        }

        let total_consumed = (CHUNK_HEADER_SIZE + payload_len) as u64;
        unsafe {
            (*header_ptr).read_head.fetch_add(total_consumed, Ordering::Release);
        }

        Ok(Some(TensorChunk {
            tag,
            timestamp_ns,
            data: payload,
        }))
    }
}
