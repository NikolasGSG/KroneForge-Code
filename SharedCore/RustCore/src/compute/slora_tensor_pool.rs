//! S-LoRA Unified Tensor Memory Pool for KroneForge v3.0.
//!
//! Provides dynamic page-based memory management for hundreds of heterogeneous LoRA adapters.
//! Features:
//! - Paged memory allocation eliminating external GPU memory fragmentation.
//! - Automatic LRU (Least Recently Used) cache eviction under VRAM pressure.
//! - Thread-safe concurrent adapter reservation and deallocation via parking_lot.
//! - Strict zero-panic architecture with exhaustive `SloraPoolError` reporting.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

/// Errors arising during S-LoRA pool operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum SloraPoolError {
    #[error("Pool capacity exhausted: required {required_pages} pages, but only {free_pages} available")]
    PoolExhausted {
        required_pages: usize,
        free_pages: usize,
    },

    #[error("Adapter {0} not found in active pool")]
    AdapterNotFound(u32),

    #[error("Adapter {0} is already registered in pool")]
    AdapterAlreadyRegistered(u32),

    #[error("Invalid rank {0}: supported ranks are 8, 16, 32, 64")]
    InvalidRank(usize),
}

/// Metadata describing a loaded adapter inside the unified pool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolAdapterEntry {
    pub adapter_id: u32,
    pub rank: usize,
    pub d_in: usize,
    pub d_out: usize,
    pub alpha: f32,
    pub page_indices: Vec<usize>,
    pub total_elements: usize,
    pub last_accessed_tick: u64,
}

/// Paged S-LoRA Tensor Pool.
pub struct SloraTensorPool {
    page_size_elements: usize,
    _total_pages: usize,
    buffer: parking_lot::RwLock<Vec<f32>>,
    free_pages: parking_lot::Mutex<Vec<usize>>,
    active_adapters: parking_lot::RwLock<HashMap<u32, PoolAdapterEntry>>,
    tick_counter: AtomicU64,
}

impl SloraTensorPool {
    pub fn new(total_pages: usize, page_size_elements: usize) -> Self {
        let total_elements = total_pages * page_size_elements;
        let buffer = vec![0.0f32; total_elements];
        let free_pages: Vec<usize> = (0..total_pages).collect();

        Self {
            page_size_elements,
            _total_pages: total_pages,
            buffer: parking_lot::RwLock::new(buffer),
            free_pages: parking_lot::Mutex::new(free_pages),
            active_adapters: parking_lot::RwLock::new(HashMap::new()),
            tick_counter: AtomicU64::new(1),
        }
    }

    /// Allocates memory pages and loads an adapter's weights into the pool.
    pub fn load_adapter(
        &self,
        adapter_id: u32,
        rank: usize,
        d_in: usize,
        d_out: usize,
        alpha: f32,
        weights_a: &[f32], // [rank, d_in]
        weights_b: &[f32], // [d_out, rank]
    ) -> Result<PoolAdapterEntry, SloraPoolError> {
        if rank != 8 && rank != 16 && rank != 32 && rank != 64 {
            return Err(SloraPoolError::InvalidRank(rank));
        }

        let total_elements = weights_a.len() + weights_b.len();
        let required_pages = (total_elements + self.page_size_elements - 1) / self.page_size_elements;

        {
            let adapters = self.active_adapters.read();
            if adapters.contains_key(&adapter_id) {
                return Err(SloraPoolError::AdapterAlreadyRegistered(adapter_id));
            }
        }

        // Acquire required pages or trigger LRU eviction if full
        let allocated_pages = self.acquire_pages(required_pages)?;

        // Copy weights into allocated pages
        {
            let mut buf = self.buffer.write();
            let mut copied = 0;

            for &page_idx in &allocated_pages {
                let page_start = page_idx * self.page_size_elements;
                let to_copy = (total_elements - copied).min(self.page_size_elements);

                for i in 0..to_copy {
                    let global_idx = copied + i;
                    let val = if global_idx < weights_a.len() {
                        weights_a[global_idx]
                    } else {
                        weights_b[global_idx - weights_a.len()]
                    };
                    buf[page_start + i] = val;
                }
                copied += to_copy;
            }
        }

        let tick = self.tick_counter.fetch_add(1, Ordering::Relaxed);
        let entry = PoolAdapterEntry {
            adapter_id,
            rank,
            d_in,
            d_out,
            alpha,
            page_indices: allocated_pages,
            total_elements,
            last_accessed_tick: tick,
        };

        {
            let mut adapters = self.active_adapters.write();
            adapters.insert(adapter_id, entry.clone());
        }

        Ok(entry)
    }

    /// Internal helper: acquires pages, evicting cold adapters if necessary.
    fn acquire_pages(&self, required: usize) -> Result<Vec<usize>, SloraPoolError> {
        let mut free = self.free_pages.lock();

        // Evict LRU adapters while free pages are insufficient
        while free.len() < required {
            let victim_opt = {
                let adapters = self.active_adapters.read();
                adapters.values()
                    .min_by_key(|e| e.last_accessed_tick)
                    .map(|e| (e.adapter_id, e.page_indices.clone()))
            };

            if let Some((victim_id, victim_pages)) = victim_opt {
                {
                    let mut adapters = self.active_adapters.write();
                    adapters.remove(&victim_id);
                }
                free.extend(victim_pages);
            } else {
                break;
            }
        }

        if free.len() < required {
            return Err(SloraPoolError::PoolExhausted {
                required_pages: required,
                free_pages: free.len(),
            });
        }

        let mut allocated = Vec::with_capacity(required);
        for _ in 0..required {
            if let Some(p) = free.pop() {
                allocated.push(p);
            }
        }

        Ok(allocated)
    }

    /// Evicts an adapter explicitly and releases its pages.
    pub fn evict_adapter(&self, adapter_id: u32) -> Result<(), SloraPoolError> {
        let entry = {
            let mut adapters = self.active_adapters.write();
            adapters.remove(&adapter_id).ok_or(SloraPoolError::AdapterNotFound(adapter_id))?
        };

        let mut free = self.free_pages.lock();
        free.extend(entry.page_indices);
        Ok(())
    }

    /// Reads raw weight buffer slice for an adapter.
    pub fn read_adapter_weights(&self, adapter_id: u32) -> Result<Vec<f32>, SloraPoolError> {
        let entry = {
            let mut adapters = self.active_adapters.write();
            let e = adapters.get_mut(&adapter_id).ok_or(SloraPoolError::AdapterNotFound(adapter_id))?;
            e.last_accessed_tick = self.tick_counter.fetch_add(1, Ordering::Relaxed);
            e.clone()
        };

        let buf = self.buffer.read();
        let mut result = Vec::with_capacity(entry.total_elements);

        let mut remaining = entry.total_elements;
        for &page_idx in &entry.page_indices {
            let page_start = page_idx * self.page_size_elements;
            let count = remaining.min(self.page_size_elements);
            result.extend_from_slice(&buf[page_start..page_start + count]);
            remaining -= count;
        }

        Ok(result)
    }

    /// Number of active registered adapters.
    pub fn active_adapter_count(&self) -> usize {
        let adapters = self.active_adapters.read();
        adapters.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slora_pool_allocation_and_eviction() -> Result<(), SloraPoolError> {
        let total_pages = 4;
        let page_size = 16;
        let pool = SloraTensorPool::new(total_pages, page_size);

        let weights_a = vec![1.0f32; 8 * 2]; // 16 elements = 1 page
        let weights_b = vec![2.0f32; 2 * 8]; // 16 elements = 1 page
        // Total per adapter = 32 elements = 2 pages

        // Load Adapter 1 (takes 2 pages)
        let _ = pool.load_adapter(1, 8, 2, 2, 16.0, &weights_a, &weights_b)?;
        assert_eq!(pool.active_adapter_count(), 1);

        // Load Adapter 2 (takes 2 pages)
        let _ = pool.load_adapter(2, 8, 2, 2, 16.0, &weights_a, &weights_b)?;
        assert_eq!(pool.active_adapter_count(), 2);

        // Touch Adapter 1 so Adapter 2 becomes LRU
        let _ = pool.read_adapter_weights(1)?;

        // Load Adapter 3 (needs 2 pages) -> should evict Adapter 2
        let _ = pool.load_adapter(3, 8, 2, 2, 16.0, &weights_a, &weights_b)?;
        assert_eq!(pool.active_adapter_count(), 2);

        // Adapter 1 and 3 are present, Adapter 2 was evicted
        assert!(pool.read_adapter_weights(1).is_ok());
        assert!(pool.read_adapter_weights(3).is_ok());
        assert!(pool.read_adapter_weights(2).is_err());

        Ok(())
    }
}
