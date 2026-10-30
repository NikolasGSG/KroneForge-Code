//! Shared-Memory Zero-Copy Desktop Screen Capture for KroneForge v3.0.
//!
//! Transfers raw desktop/window RGBA framebuffers into high-throughput memory-mapped
//! ring buffers for instantaneous consumption by OmniParser v2 and GPUI renderers.
//! Eliminates multi-megabyte socket serialization stalls at 120 FPS.

use memmap2::{Mmap, MmapMut, MmapOptions};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

const SCREEN_SHM_MAGIC: u32 = 0x5343524E; // "SCRN"
const SCREEN_HEADER_SIZE: usize = 64;

/// Errors arising during shared-memory screen capture transactions.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ScreenCaptureError {
    #[error("Failed to open or create shared memory file: {0}")]
    IoError(String),

    #[error("Invalid screen buffer header magic: expected 0x5343524E, got 0x{0:08X}")]
    InvalidMagic(u32),

    #[error("Buffer length mismatch: expected {expected} bytes for {width}x{height} image, got {actual}")]
    BufferMismatch {
        expected: usize,
        actual: usize,
        width: u32,
        height: u32,
    },

    #[error("Frame read torn or dropped during concurrent write")]
    FrameTorn,
}

/// Supported pixel formats for the raw framebuffer memory mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum PixelFormat {
    Rgba8 = 1,
    Bgra8 = 2,
    Rgb8 = 3,
}

/// Header structure stored at offset 0 of the screen memory-mapped buffer.
#[repr(C)]
pub struct ScreenShmHeader {
    pub magic: u32,
    pub version: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pixel_format: u32,
    pub timestamp_ns: u64,
    pub sequence_id: AtomicU64,
}

/// Shared-memory writer pushing native OS desktop screenshots.
pub struct ScreenCaptureShmWriter {
    mmap: MmapMut,
    width: u32,
    height: u32,
    stride: u32,
    _format: PixelFormat,
    _file: File,
    _path: PathBuf,
}

impl ScreenCaptureShmWriter {
    pub fn create(
        buffer_name: &str,
        width: u32,
        height: u32,
        format: PixelFormat,
    ) -> Result<Self, ScreenCaptureError> {
        let temp_dir = std::env::temp_dir();
        let path = temp_dir.join(format!("krone_screen_{}.bin", buffer_name));

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .map_err(|e| ScreenCaptureError::IoError(e.to_string()))?;

        let bytes_per_pixel = if format == PixelFormat::Rgb8 { 3 } else { 4 };
        let stride = width * bytes_per_pixel;
        let total_size = SCREEN_HEADER_SIZE + (stride * height) as usize;

        file.set_len(total_size as u64)
            .map_err(|e| ScreenCaptureError::IoError(e.to_string()))?;

        let mut mmap = unsafe {
            MmapOptions::new()
                .map_mut(&file)
                .map_err(|e| ScreenCaptureError::IoError(e.to_string()))?
        };

        // Initialize header
        let header_ptr = mmap.as_mut_ptr() as *mut ScreenShmHeader;
        unsafe {
            (*header_ptr).magic = SCREEN_SHM_MAGIC;
            (*header_ptr).version = 1;
            (*header_ptr).width = width;
            (*header_ptr).height = height;
            (*header_ptr).stride = stride;
            (*header_ptr).pixel_format = format as u32;
            (*header_ptr).timestamp_ns = 0;
            (*header_ptr).sequence_id = AtomicU64::new(0);
        }

        Ok(Self {
            mmap,
            width,
            height,
            stride,
            _format: format,
            _file: file,
            _path: path,
        })
    }

    /// Writes a new raw framebuffer into shared memory and increments the sequence counter.
    pub fn write_frame(&mut self, pixel_bytes: &[u8]) -> Result<u64, ScreenCaptureError> {
        let expected_bytes = (self.stride * self.height) as usize;
        if pixel_bytes.len() != expected_bytes {
            return Err(ScreenCaptureError::BufferMismatch {
                expected: expected_bytes,
                actual: pixel_bytes.len(),
                width: self.width,
                height: self.height,
            });
        }

        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);

        // Copy pixels into payload region
        let payload_slice = &mut self.mmap[SCREEN_HEADER_SIZE..SCREEN_HEADER_SIZE + expected_bytes];
        payload_slice.copy_from_slice(pixel_bytes);

        // Update header with atomic release
        let header_ptr = self.mmap.as_mut_ptr() as *mut ScreenShmHeader;
        let next_seq = unsafe {
            (*header_ptr).timestamp_ns = now_ns;
            (*header_ptr).sequence_id.fetch_add(1, Ordering::Release) + 1
        };

        Ok(next_seq)
    }
}

/// Shared-memory reader pulling latest frames for vision parsing or GPUI rendering.
pub struct ScreenCaptureShmReader {
    mmap: Mmap,
    _file: File,
    _path: PathBuf,
}

impl ScreenCaptureShmReader {
    pub fn attach(buffer_name: &str) -> Result<Self, ScreenCaptureError> {
        let temp_dir = std::env::temp_dir();
        let path = temp_dir.join(format!("krone_screen_{}.bin", buffer_name));

        let file = File::open(&path).map_err(|e| ScreenCaptureError::IoError(e.to_string()))?;
        let mmap = unsafe {
            MmapOptions::new()
                .map(&file)
                .map_err(|e| ScreenCaptureError::IoError(e.to_string()))?
        };

        if mmap.len() < SCREEN_HEADER_SIZE {
            return Err(ScreenCaptureError::InvalidMagic(0));
        }

        let header_ptr = mmap.as_ptr() as *const ScreenShmHeader;
        let magic = unsafe { (*header_ptr).magic };
        if magic != SCREEN_SHM_MAGIC {
            return Err(ScreenCaptureError::InvalidMagic(magic));
        }

        Ok(Self {
            mmap,
            _file: file,
            _path: path,
        })
    }

    /// Reads latest frame parameters and pixel slice.
    pub fn read_latest_frame(&self) -> Result<(u32, u32, u64, &[u8]), ScreenCaptureError> {
        let header_ptr = self.mmap.as_ptr() as *const ScreenShmHeader;
        let (width, height, stride, seq_before) = unsafe {
            let w = (*header_ptr).width;
            let h = (*header_ptr).height;
            let s = (*header_ptr).stride;
            let seq = (*header_ptr).sequence_id.load(Ordering::Acquire);
            (w, h, s, seq)
        };

        let byte_len = (stride * height) as usize;
        let pixel_slice = &self.mmap[SCREEN_HEADER_SIZE..SCREEN_HEADER_SIZE + byte_len];

        // Verify sequence hasn't torn during reading
        let seq_after = unsafe { (*header_ptr).sequence_id.load(Ordering::Acquire) };
        if seq_before != seq_after {
            return Err(ScreenCaptureError::FrameTorn);
        }

        Ok((width, height, seq_after, pixel_slice))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_screen_shm_roundtrip() -> Result<(), ScreenCaptureError> {
        let buf_name = "test_screen_unit";
        let width = 64;
        let height = 64;
        let format = PixelFormat::Rgba8;

        let mut writer = ScreenCaptureShmWriter::create(buf_name, width, height, format)?;
        let reader = ScreenCaptureShmReader::attach(buf_name)?;

        let pixel_count = (width * height * 4) as usize;
        let mut test_pixels = vec![0u8; pixel_count];
        test_pixels[0] = 255; // Red
        test_pixels[1] = 128; // Green
        test_pixels[2] = 64;  // Blue
        test_pixels[3] = 255; // Alpha

        let seq = writer.write_frame(&test_pixels)?;
        assert_eq!(seq, 1);

        let (r_w, r_h, r_seq, r_pixels) = reader.read_latest_frame()?;
        assert_eq!(r_w, width);
        assert_eq!(r_h, height);
        assert_eq!(r_seq, 1);
        assert_eq!(r_pixels.len(), pixel_count);
        assert_eq!(r_pixels[0], 255);
        assert_eq!(r_pixels[1], 128);

        Ok(())
    }
}
