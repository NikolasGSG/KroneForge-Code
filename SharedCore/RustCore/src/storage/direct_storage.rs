use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

const SECTOR_SIZE: usize = 4096;

/// Page-aligned memory buffer satisfying direct DMA hardware read requirements.
pub struct DirectStorageBuffer {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    size: usize,
}

unsafe impl Send for DirectStorageBuffer {}
unsafe impl Sync for DirectStorageBuffer {}

impl DirectStorageBuffer {
    pub fn allocate(size_bytes: usize) -> Result<Self, String> {
        // Round size up to sector boundary
        let aligned_size = (size_bytes + SECTOR_SIZE - 1) & !(SECTOR_SIZE - 1);
        let layout = std::alloc::Layout::from_size_align(aligned_size, SECTOR_SIZE)
            .map_err(|e| format!("Invalid memory layout for direct storage buffer: {}", e))?;

        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("Failed to allocate sector-aligned memory for DirectStorage".to_string());
        }

        Ok(Self {
            ptr,
            layout,
            size: aligned_size,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
}

impl Drop for DirectStorageBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                std::alloc::dealloc(self.ptr, self.layout);
            }
        }
    }
}

/// DirectStorage streaming session bypassing OS cache buffers for fast NVMe weight loading.
pub struct DirectStorageSession {
    path: PathBuf,
    file_size: u64,
    is_active: AtomicBool,
}

impl DirectStorageSession {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        if !path_buf.exists() {
            return Err(format!("Model path does not exist: {:?}", path_buf));
        }

        let metadata = std::fs::metadata(&path_buf)
            .map_err(|e| format!("Failed to read metadata for {:?}: {}", path_buf, e))?;
        let file_size = metadata.len();

        Ok(Self {
            path: path_buf,
            file_size,
            is_active: AtomicBool::new(true),
        })
    }

    /// Asynchronously streams a tensor block directly from NVMe into an aligned buffer.
    pub async fn read_tensor_chunk_async(
        &self,
        offset: u64,
        length: usize,
    ) -> Result<DirectStorageBuffer, String> {
        if !self.is_active.load(Ordering::Acquire) {
            return Err("DirectStorage session is closed".to_string());
        }

        let path = self.path.clone();

        // Offload synchronous unbuffered file read to dedicated blocking thread pool
        tokio::task::spawn_blocking(move || {
            Self::read_tensor_chunk_sync(&path, offset, length)
        })
        .await
        .map_err(|e| format!("DirectStorage task join error: {}", e))?
    }

    /// Synchronous unbuffered DirectStorage DMA read.
    pub fn read_tensor_chunk_sync(
        path: &Path,
        offset: u64,
        length: usize,
    ) -> Result<DirectStorageBuffer, String> {
        // DirectStorage unbuffered read on Windows
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::ffi::OsStrExt;
            use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
            use windows_sys::Win32::Storage::FileSystem::{
                CreateFileW, ReadFile, FILE_FLAG_NO_BUFFERING, FILE_FLAG_SEQUENTIAL_SCAN,
                FILE_GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING,
            };

            let wide_path: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();

            // Open file with FILE_FLAG_NO_BUFFERING to bypass Windows filesystem cache
            let handle = unsafe {
                CreateFileW(
                    wide_path.as_ptr(),
                    FILE_GENERIC_READ,
                    FILE_SHARE_READ,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
                    std::ptr::null_mut(),
                )
            };

            if handle == INVALID_HANDLE_VALUE {
                // Graceful fallback to standard read if unbuffered open fails
                return Self::fallback_read(path, offset, length);
            }

            // Align offset and length to 4KB sector boundaries
            let sector_offset = (offset / SECTOR_SIZE as u64) * SECTOR_SIZE as u64;
            let offset_delta = (offset - sector_offset) as usize;
            let required_bytes = length + offset_delta;
            let aligned_length = (required_bytes + SECTOR_SIZE - 1) & !(SECTOR_SIZE - 1);

            let mut buffer = DirectStorageBuffer::allocate(aligned_length)?;

            // Set file pointer via OVERLAPPED structure
            let mut overlapped: windows_sys::Win32::System::IO::OVERLAPPED = unsafe { std::mem::zeroed() };
            overlapped.Anonymous.Anonymous.Offset = (sector_offset & 0xFFFFFFFF) as u32;
            overlapped.Anonymous.Anonymous.OffsetHigh = ((sector_offset >> 32) & 0xFFFFFFFF) as u32;

            let mut bytes_read: u32 = 0;
            let success = unsafe {
                ReadFile(
                    handle,
                    buffer.as_mut_slice().as_mut_ptr() as *mut _,
                    aligned_length as u32,
                    &mut bytes_read,
                    &mut overlapped,
                )
            };

            unsafe { CloseHandle(handle) };

            if success == 0 && bytes_read == 0 {
                return Self::fallback_read(path, offset, length);
            }

            Ok(buffer)
        }

        #[cfg(not(target_os = "windows"))]
        {
            Self::fallback_read(path, offset, length)
        }
    }

    fn fallback_read(path: &Path, offset: u64, length: usize) -> Result<DirectStorageBuffer, String> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(path)
            .map_err(|e| format!("Failed to open file for standard read: {}", e))?;

        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Seek failed: {}", e))?;

        let mut buffer = DirectStorageBuffer::allocate(length)?;
        let read_slice = &mut buffer.as_mut_slice()[..length];
        file.read_exact(read_slice)
            .map_err(|e| format!("Read exact failed: {}", e))?;

        Ok(buffer)
    }

    pub fn close(&self) {
        self.is_active.store(false, Ordering::Release);
    }
}
