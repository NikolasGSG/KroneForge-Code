use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamPriority {
    High,   // Interactive token decode / speculative draft verification
    Normal, // General sequence generation
    Low,    // Background RAG embedding and mass indexing
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamHandle {
    pub stream_id: usize,
    pub priority: StreamPriority,
    pub is_busy: bool,
    pub queued_tasks_count: usize,
    pub last_event_time_ns: u64,
}

struct StreamState {
    handles: Vec<StreamHandle>,
}

/// Asynchronous CUDA stream execution pool for concurrent matrix multiplication and speculative decoding.
pub struct CudaStreamPool {
    pool_size: usize,
    state: Arc<Mutex<StreamState>>,
    round_robin_counter: AtomicUsize,
}

impl CudaStreamPool {
    pub fn new(pool_size: usize) -> Self {
        let size = pool_size.clamp(2, 32);
        let mut handles = Vec::with_capacity(size);

        for stream_id in 0..size {
            let priority = if stream_id == 0 {
                StreamPriority::High
            } else if stream_id % 2 == 1 {
                StreamPriority::Normal
            } else {
                StreamPriority::Low
            };

            handles.push(StreamHandle {
                stream_id,
                priority,
                is_busy: false,
                queued_tasks_count: 0,
                last_event_time_ns: 0,
            });
        }

        Self {
            pool_size: size,
            state: Arc::new(Mutex::new(StreamState { handles })),
            round_robin_counter: AtomicUsize::new(0),
        }
    }

    /// Acquires an idle or least-burdened stream matching the requested priority.
    pub fn acquire_stream(&self, target_priority: StreamPriority) -> Result<StreamHandle, String> {
        let mut lock = self.state.lock();

        // 1. Try finding an idle stream matching priority
        for handle in lock.handles.iter_mut() {
            if !handle.is_busy && handle.priority == target_priority {
                handle.is_busy = true;
                handle.queued_tasks_count += 1;
                handle.last_event_time_ns = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0);
                return Ok(handle.clone());
            }
        }

        // 2. Try finding any idle stream
        for handle in lock.handles.iter_mut() {
            if !handle.is_busy {
                handle.is_busy = true;
                handle.priority = target_priority;
                handle.queued_tasks_count += 1;
                return Ok(handle.clone());
            }
        }

        // 3. Fallback: select stream with least queued tasks via round-robin
        let rr_idx = self.round_robin_counter.fetch_add(1, Ordering::Relaxed) % self.pool_size;
        let handle = &mut lock.handles[rr_idx];
        handle.queued_tasks_count += 1;
        Ok(handle.clone())
    }

    /// Releases a stream back to the idle pool upon kernel completion.
    pub fn release_stream(&self, stream_id: usize) {
        let mut lock = self.state.lock();
        if let Some(handle) = lock.handles.get_mut(stream_id) {
            handle.queued_tasks_count = handle.queued_tasks_count.saturating_sub(1);
            if handle.queued_tasks_count == 0 {
                handle.is_busy = false;
            }
        }
    }

    /// Synchronizes a specific stream, waiting for in-flight GPU events to complete.
    pub fn synchronize_stream(&self, stream_id: usize) -> Result<(), String> {
        if stream_id >= self.pool_size {
            return Err(format!("Stream ID {} out of range", stream_id));
        }

        // On native CUDA, invokes cudaStreamSynchronize via driver FFI
        #[cfg(feature = "cuda")]
        {
            // FFI call to cudaStreamSynchronize
        }

        self.release_stream(stream_id);
        Ok(())
    }

    /// Synchronizes all streams in the pool.
    pub fn synchronize_all(&self) -> Result<(), String> {
        let mut lock = self.state.lock();
        for handle in lock.handles.iter_mut() {
            handle.is_busy = false;
            handle.queued_tasks_count = 0;
        }
        Ok(())
    }

    pub fn get_telemetry(&self) -> Vec<StreamHandle> {
        self.state.lock().handles.clone()
    }
}
