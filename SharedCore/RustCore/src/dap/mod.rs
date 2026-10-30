//! KroneForge v3.0 - DAP Subsystem Module
//! Providing asynchronous-to-synchronous DAP reactor and state inspection.

pub mod inspector;
pub mod reactor;

pub use inspector::{
    BreakpointSpec, DapInspector, ScopeVariableTree, StackFrameSnapshot, VariableEntry,
};
pub use reactor::{DapError, DapReactor, DebugAdapterKind, DebuggeeState, GenerationCounter};
