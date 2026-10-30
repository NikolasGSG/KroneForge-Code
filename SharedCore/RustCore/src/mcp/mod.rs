//! KroneForge v3.0 - Model Context Protocol (MCP 2026-07-28) Subsystem Module
//! Provides high-level host orchestration, multi-transport isolation, and strict protocol schemas.

pub mod protocol_schema;
pub mod transport_hub;

pub use protocol_schema::*;
pub use transport_hub::*;
