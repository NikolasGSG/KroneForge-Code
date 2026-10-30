//! Mooncake KVCache-Centric Disaggregated Serving Architecture.
//!
//! High-throughput zero-copy RDMA/NVLink transfer engine, multi-tier HBM/DRAM/NVMe
//! cache store, cross-vendor GPU layout bridge, and fault-tolerant Expert Parallelism router.

pub mod mooncake_transfer_engine;
pub mod mooncake_tiered_store;
pub mod heterogeneous_layout_bridge;
pub mod mooncake_ep_router;

pub use mooncake_transfer_engine::{
    MooncakeTransferEngine, MooncakeTransferConfig, TransferProtocol, MemoryRegionHandle, MooncakeTransferError,
};
pub use mooncake_tiered_store::{
    MooncakeTieredStore, CacheStorageTier, CacheBlockDescriptor, PinPolicy, TieredStoreConfig, TieredStoreError,
};
pub use heterogeneous_layout_bridge::{
    HeterogeneousLayoutBridge, TensorPrecision, GpuVendor, BlockLayoutFormat, LayoutTransformError,
};
pub use mooncake_ep_router::{
    MooncakeEpRouter, EpRouterConfig, ExpertDispatchPacket, ExpertCombinePacket, EpRouterError,
};
