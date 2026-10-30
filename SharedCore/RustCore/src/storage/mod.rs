pub mod direct_storage;
pub mod crypto_audit_ledger;
pub mod page_cache;
pub mod write_ahead_log;

use std::fs::File;
use std::path::Path;
use memmap2::{Mmap, MmapOptions};

pub use direct_storage::{DirectStorageSession, DirectStorageBuffer};
pub use page_cache::*;
pub use write_ahead_log::*;

/// Represents an active model weight memory mapping, optimized for zero-copy tensor evaluation.
pub struct TensorMemoryMapping {
    mmap: Mmap,
    path: std::path::PathBuf,
    size_bytes: usize,
}

impl TensorMemoryMapping {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)
            .map_err(|e| format!("Failed to open model file {:?}: {}", path_buf, e))?;

        let metadata = file.metadata()
            .map_err(|e| format!("Failed to query model file metadata: {}", e))?;
        let size_bytes = metadata.len() as usize;

        // Perform fast read-only memory mapping
        let mmap = unsafe {
            MmapOptions::new()
                .map(&file)
                .map_err(|e| format!("Failed to memory-map model {:?}: {}", path_buf, e))?
        };

        // Advise kernel for sequential access if supported
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(mmap.as_ptr() as *mut libc::c_void, size_bytes, libc::MADV_WILLNEED);
        }

        Ok(Self {
            mmap,
            path: path_buf,
            size_bytes,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.mmap
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.mmap.as_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.size_bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size_bytes == 0
    }

    pub fn read_range(&self, offset: usize, length: usize) -> Result<&[u8], String> {
        if offset + length > self.size_bytes {
            return Err(format!(
                "Read range [{}..{}] exceeds model size {}",
                offset,
                offset + length,
                self.size_bytes
            ));
        }
        Ok(&self.mmap[offset..offset + length])
    }
}
