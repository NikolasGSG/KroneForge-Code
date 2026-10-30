//! Disaggregated HBM/DRAM/NVMe KV Cache Tiered Object Store for Mooncake.
//!
//! Extends `kv_cache_pager.py` (File 217) with multi-producer multi-consumer concurrent access,
//! replica tracking, and strict `SoftPin` / `HardPin` memory retention policies.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use thiserror::Error;

/// Storage tiers available for KV cache placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CacheStorageTier {
    /// High-Bandwidth GPU VRAM (Tier 0: < 1 µs access)
    HbmVram,
    /// Host Pinned RAM (Tier 1: < 10 µs access)
    HostDram,
    /// High-Capacity NVMe Flash SSD (Tier 2: < 200 µs access)
    NvmeDisk,
}

/// Retention and pinning policy for a cached KV block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PinPolicy {
    /// Can be evicted or demoted freely under memory pressure
    Unpinned,
    /// Locked against disk eviction while active; may demote from HBM to DRAM
    SoftPin,
    /// Strictly pinned in its current tier; immune to eviction and demotion
    HardPin,
}

/// Errors arising during tiered cache store operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum TieredStoreError {
    #[error("Out of memory on tier {tier:?}: requested {requested_bytes} bytes, capacity is {capacity_bytes}")]
    TierOutOfMemory {
        tier: CacheStorageTier,
        requested_bytes: usize,
        capacity_bytes: usize,
    },

    #[error("Block {block_id} is HardPinned on {tier:?} and cannot be demoted or evicted")]
    HardPinViolation {
        block_id: u64,
        tier: CacheStorageTier,
    },

    #[error("Block {block_id} not found in tiered store")]
    BlockNotFound {
        block_id: u64,
    },

    #[error("Invalid replica configuration: count must be >= 1")]
    InvalidReplicaCount,
}

/// Metadata descriptor for a cached KV block across disaggregated tiers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheBlockDescriptor {
    pub block_id: u64,
    pub size_bytes: usize,
    pub current_tier: CacheStorageTier,
    pub preferred_tier: CacheStorageTier,
    pub pin_policy: PinPolicy,
    pub replica_count: usize,
    pub access_counter: u64,
    pub token_start_idx: usize,
    pub token_count: usize,
}

/// Configuration governing capacity limits per tier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TieredStoreConfig {
    pub hbm_capacity_bytes: usize,
    pub dram_capacity_bytes: usize,
    pub nvme_capacity_bytes: usize,
    pub high_watermark_ratio: f32,
    pub default_replicas: usize,
}

impl Default for TieredStoreConfig {
    fn default() -> Self {
        Self {
            hbm_capacity_bytes: 8 * 1024 * 1024 * 1024,   // 8 GiB
            dram_capacity_bytes: 64 * 1024 * 1024 * 1024, // 64 GiB
            nvme_capacity_bytes: 512 * 1024 * 1024 * 1024,// 512 GiB
            high_watermark_ratio: 0.85,
            default_replicas: 1,
        }
    }
}

/// Tiered capacity tracker tracking used bytes.
#[derive(Debug, Default)]
struct TierUsage {
    hbm_used: AtomicUsize,
    dram_used: AtomicUsize,
    nvme_used: AtomicUsize,
}

/// Disaggregated HBM/DRAM/NVMe KV Cache Store.
#[derive(Debug)]
pub struct MooncakeTieredStore {
    config: TieredStoreConfig,
    blocks: Arc<parking_lot::RwLock<HashMap<u64, CacheBlockDescriptor>>>,
    usage: Arc<TierUsage>,
    global_clock: AtomicU64,
}

impl MooncakeTieredStore {
    /// Constructs a new `MooncakeTieredStore`.
    pub fn new(config: TieredStoreConfig) -> Self {
        Self {
            config,
            blocks: Arc::new(parking_lot::RwLock::new(HashMap::new())),
            usage: Arc::new(TierUsage::default()),
            global_clock: AtomicU64::new(1),
        }
    }

    /// Allocates and inserts a new KV cache block into the store.
    pub fn allocate_block(
        &self,
        block_id: u64,
        size_bytes: usize,
        preferred_tier: CacheStorageTier,
        pin_policy: PinPolicy,
        token_start: usize,
        token_count: usize,
    ) -> Result<CacheBlockDescriptor, TieredStoreError> {
        self.ensure_tier_capacity(preferred_tier, size_bytes)?;

        let clock = self.global_clock.fetch_add(1, Ordering::Relaxed);
        let descriptor = CacheBlockDescriptor {
            block_id,
            size_bytes,
            current_tier: preferred_tier,
            preferred_tier,
            pin_policy,
            replica_count: self.config.default_replicas.max(1),
            access_counter: clock,
            token_start_idx: token_start,
            token_count,
        };

        self.adjust_tier_usage(preferred_tier, size_bytes as isize);
        self.blocks.write().insert(block_id, descriptor.clone());

        Ok(descriptor)
    }

    /// Updates the pinning policy for an existing block.
    pub fn set_pin_policy(
        &self,
        block_id: u64,
        policy: PinPolicy,
    ) -> Result<(), TieredStoreError> {
        let mut map = self.blocks.write();
        let block = map
            .get_mut(&block_id)
            .ok_or(TieredStoreError::BlockNotFound { block_id })?;
        block.pin_policy = policy;
        Ok(())
    }

    /// Migrates a block to a new storage tier (e.g. demotion or promotion).
    pub fn migrate_tier(
        &self,
        block_id: u64,
        target_tier: CacheStorageTier,
    ) -> Result<(), TieredStoreError> {
        let mut map = self.blocks.write();
        let block = map
            .get_mut(&block_id)
            .ok_or(TieredStoreError::BlockNotFound { block_id })?;

        if block.current_tier == target_tier {
            return Ok(());
        }

        // HardPinned blocks cannot be moved away from their current tier
        if block.pin_policy == PinPolicy::HardPin {
            return Err(TieredStoreError::HardPinViolation {
                block_id,
                tier: block.current_tier,
            });
        }

        // SoftPinned blocks can migrate between HBM and DRAM, but not down to NVMe
        if block.pin_policy == PinPolicy::SoftPin && target_tier == CacheStorageTier::NvmeDisk {
            return Err(TieredStoreError::HardPinViolation {
                block_id,
                tier: block.current_tier,
            });
        }

        self.ensure_tier_capacity(target_tier, block.size_bytes)?;

        let old_tier = block.current_tier;
        let size = block.size_bytes;

        block.current_tier = target_tier;
        block.access_counter = self.global_clock.fetch_add(1, Ordering::Relaxed);

        self.adjust_tier_usage(old_tier, -(size as isize));
        self.adjust_tier_usage(target_tier, size as isize);

        Ok(())
    }

    /// Evicts a block entirely from cache (e.g. session end or capacity reclaiming).
    pub fn evict_block(&self, block_id: u64) -> Result<(), TieredStoreError> {
        let mut map = self.blocks.write();
        let block = map
            .get(&block_id)
            .ok_or(TieredStoreError::BlockNotFound { block_id })?;

        if block.pin_policy == PinPolicy::HardPin {
            return Err(TieredStoreError::HardPinViolation {
                block_id,
                tier: block.current_tier,
            });
        }

        let old_tier = block.current_tier;
        let size = block.size_bytes;

        map.remove(&block_id);
        self.adjust_tier_usage(old_tier, -(size as isize));

        Ok(())
    }

    /// Checks if a tier has room for `needed_bytes`.
    fn ensure_tier_capacity(
        &self,
        tier: CacheStorageTier,
        needed_bytes: usize,
    ) -> Result<(), TieredStoreError> {
        let (used, cap) = match tier {
            CacheStorageTier::HbmVram => (
                self.usage.hbm_used.load(Ordering::Relaxed),
                self.config.hbm_capacity_bytes,
            ),
            CacheStorageTier::HostDram => (
                self.usage.dram_used.load(Ordering::Relaxed),
                self.config.dram_capacity_bytes,
            ),
            CacheStorageTier::NvmeDisk => (
                self.usage.nvme_used.load(Ordering::Relaxed),
                self.config.nvme_capacity_bytes,
            ),
        };

        if used.saturating_add(needed_bytes) > cap {
            return Err(TieredStoreError::TierOutOfMemory {
                tier,
                requested_bytes: needed_bytes,
                capacity_bytes: cap,
            });
        }

        Ok(())
    }

    fn adjust_tier_usage(&self, tier: CacheStorageTier, delta: isize) {
        let target = match tier {
            CacheStorageTier::HbmVram => &self.usage.hbm_used,
            CacheStorageTier::HostDram => &self.usage.dram_used,
            CacheStorageTier::NvmeDisk => &self.usage.nvme_used,
        };

        if delta >= 0 {
            target.fetch_add(delta as usize, Ordering::Relaxed);
        } else {
            let sub = (-delta) as usize;
            target.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |val| {
                Some(val.saturating_sub(sub))
            }).ok();
        }
    }

    /// Returns the current used memory bytes for a tier.
    pub fn get_tier_usage(&self, tier: CacheStorageTier) -> usize {
        match tier {
            CacheStorageTier::HbmVram => self.usage.hbm_used.load(Ordering::Relaxed),
            CacheStorageTier::HostDram => self.usage.dram_used.load(Ordering::Relaxed),
            CacheStorageTier::NvmeDisk => self.usage.nvme_used.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_allocation_and_tier_limits() {
        let config = TieredStoreConfig {
            hbm_capacity_bytes: 1024,
            dram_capacity_bytes: 4096,
            nvme_capacity_bytes: 16384,
            ..Default::default()
        };
        let store = MooncakeTieredStore::new(config);

        let b1 = store
            .allocate_block(101, 512, CacheStorageTier::HbmVram, PinPolicy::Unpinned, 0, 16)
            .expect("Allocates 512B in HBM");
        assert_eq!(b1.current_tier, CacheStorageTier::HbmVram);
        assert_eq!(store.get_tier_usage(CacheStorageTier::HbmVram), 512);

        // Attempting to exceed 1024B capacity in HBM
        let overflow_res = store.allocate_block(
            102,
            600,
            CacheStorageTier::HbmVram,
            PinPolicy::Unpinned,
            16,
            16,
        );
        assert!(matches!(
            overflow_res,
            Err(TieredStoreError::TierOutOfMemory { .. })
        ));
    }

    #[test]
    fn test_hardpin_and_softpin_enforcement() {
        let store = MooncakeTieredStore::new(TieredStoreConfig::default());

        store
            .allocate_block(201, 1024, CacheStorageTier::HbmVram, PinPolicy::HardPin, 0, 32)
            .expect("Alloc block");

        // HardPinned block cannot be demoted to DRAM or evicted
        assert_eq!(
            store.migrate_tier(201, CacheStorageTier::HostDram),
            Err(TieredStoreError::HardPinViolation {
                block_id: 201,
                tier: CacheStorageTier::HbmVram,
            })
        );
        assert_eq!(
            store.evict_block(201),
            Err(TieredStoreError::HardPinViolation {
                block_id: 201,
                tier: CacheStorageTier::HbmVram,
            })
        );

        // Change to SoftPin: migration to DRAM is permitted, but not NVMe
        store.set_pin_policy(201, PinPolicy::SoftPin).expect("Set SoftPin");
        store
            .migrate_tier(201, CacheStorageTier::HostDram)
            .expect("Migrate to DRAM succeeds");
        assert_eq!(store.get_tier_usage(CacheStorageTier::HbmVram), 0);
        assert_eq!(store.get_tier_usage(CacheStorageTier::HostDram), 1024);

        assert_eq!(
            store.migrate_tier(201, CacheStorageTier::NvmeDisk),
            Err(TieredStoreError::HardPinViolation {
                block_id: 201,
                tier: CacheStorageTier::HostDram,
            })
        );
    }
}
