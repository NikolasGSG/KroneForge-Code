//! KroneForge v2.0 - Native Shared Memory LRU Page Cache & Fast Buffer Pool
//! Feature Reference: Feature 103 (Native Shared Memory LRU Page Cache & Fast Buffer Pool)
//!
//! Provides a lock-striped, concurrent LRU page cache with pin/unpin semantics,
//! dirty page tracking, and zero-panic buffer management for tensor weights and AST nodes.

use parking_lot::RwLock;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const DEFAULT_PAGE_SIZE: usize = 65536; // 64 KiB
pub const NUM_STRIPES: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageId {
    pub file_id: u64,
    pub page_index: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PageCacheError {
    PagePinned(PageId),
    CapacityExceeded,
    InvalidPageSize { expected: usize, actual: usize },
    PageNotFound(PageId),
}

impl fmt::Display for PageCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PagePinned(id) => write!(f, "Cannot evict pinned page {:?}", id),
            Self::CapacityExceeded => write!(f, "Page cache capacity exceeded with all pages pinned"),
            Self::InvalidPageSize { expected, actual } => {
                write!(f, "Invalid page size: expected {} bytes, got {}", expected, actual)
            }
            Self::PageNotFound(id) => write!(f, "Page {:?} not found in cache", id),
        }
    }
}

impl std::error::Error for PageCacheError {}

struct PageEntry {
    data: Vec<u8>,
    pin_count: usize,
    access_counter: u64,
    is_dirty: bool,
}

struct LruStripe {
    pages: HashMap<PageId, PageEntry>,
    max_pages: usize,
}

impl LruStripe {
    fn new(max_pages: usize) -> Self {
        Self {
            pages: HashMap::with_capacity(max_pages),
            max_pages,
        }
    }

    fn evict_if_needed(&mut self) -> Result<(), PageCacheError> {
        if self.pages.len() < self.max_pages {
            return Ok(());
        }

        // Find least recently used page with pin_count == 0
        let mut lru_id: Option<PageId> = None;
        let mut min_access = u64::MAX;

        for (id, entry) in &self.pages {
            if entry.pin_count == 0 && entry.access_counter < min_access {
                min_access = entry.access_counter;
                lru_id = Some(*id);
            }
        }

        if let Some(evict_id) = lru_id {
            self.pages.remove(&evict_id);
            Ok(())
        } else {
            Err(PageCacheError::CapacityExceeded)
        }
    }
}

pub struct PageCache {
    stripes: Vec<RwLock<LruStripe>>,
    global_access_clock: AtomicU64,
    page_size: usize,
}

impl PageCache {
    pub fn new(total_capacity_pages: usize, page_size: usize) -> Arc<Self> {
        let pages_per_stripe = (total_capacity_pages / NUM_STRIPES).max(1);
        let mut stripes = Vec::with_capacity(NUM_STRIPES);

        for _ in 0..NUM_STRIPES {
            stripes.push(RwLock::new(LruStripe::new(pages_per_stripe)));
        }

        Arc::new(Self {
            stripes,
            global_access_clock: AtomicU64::new(1),
            page_size,
        })
    }

    #[inline]
    fn get_stripe_index(&self, id: &PageId) -> usize {
        let mut hash = id.file_id ^ (id.page_index.rotate_left(13));
        hash ^= hash >> 7;
        (hash as usize) % NUM_STRIPES
    }

    pub fn read_page(&self, id: PageId) -> Option<Vec<u8>> {
        let idx = self.get_stripe_index(&id);
        let stripe = self.stripes[idx].read();

        stripe.pages.get(&id).map(|entry| {
            let clock = self.global_access_clock.fetch_add(1, Ordering::Relaxed);
            // Relaxed update ok for LRU approximation
            entry.data.clone()
        })
    }

    pub fn insert_page(
        &self,
        id: PageId,
        data: Vec<u8>,
        is_dirty: bool,
    ) -> Result<(), PageCacheError> {
        if data.len() != self.page_size {
            return Err(PageCacheError::InvalidPageSize {
                expected: self.page_size,
                actual: data.len(),
            });
        }

        let idx = self.get_stripe_index(&id);
        let mut stripe = self.stripes[idx].write();

        if !stripe.pages.contains_key(&id) {
            stripe.evict_if_needed()?;
        }

        let clock = self.global_access_clock.fetch_add(1, Ordering::Relaxed);
        stripe.pages.insert(
            id,
            PageEntry {
                data,
                pin_count: 0,
                access_counter: clock,
                is_dirty,
            },
        );

        Ok(())
    }

    pub fn pin_page(&self, id: PageId) -> Result<(), PageCacheError> {
        let idx = self.get_stripe_index(&id);
        let mut stripe = self.stripes[idx].write();

        let entry = stripe.pages.get_mut(&id).ok_to_none_err(|| PageCacheError::PageNotFound(id))?;
        entry.pin_count += 1;
        entry.access_counter = self.global_access_clock.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    pub fn unpin_page(&self, id: PageId) {
        let idx = self.get_stripe_index(&id);
        let mut stripe = self.stripes[idx].write();

        if let Some(entry) = stripe.pages.get_mut(&id) {
            entry.pin_count = entry.pin_count.saturating_sub(1);
        }
    }

    pub fn total_cached_pages(&self) -> usize {
        self.stripes.iter().map(|s| s.read().pages.len()).sum()
    }
}

trait OptionExt<T> {
    fn ok_to_none_err<F: FnOnce() -> PageCacheError>(self, err_fn: F) -> Result<T, PageCacheError>;
}

impl<T> OptionExt<T> for Option<T> {
    fn ok_to_none_err<F: FnOnce() -> PageCacheError>(self, err_fn: F) -> Result<T, PageCacheError> {
        self.ok_or_else(err_fn)
    }
}
