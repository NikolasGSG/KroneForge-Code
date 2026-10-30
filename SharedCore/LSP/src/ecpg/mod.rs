//! Extended Code Property Graphs (eCPG) and Structural 3-Way Merge for Krone LSP.

pub mod incremental_ecpg_engine;
pub mod structural_entity_merger;

pub use incremental_ecpg_engine::{
    EcpgEdge, EcpgEdgeKind, EcpgError, EcpgNode, EcpgNodeKind, EcpgUpdateSummary,
    ExtendedCodePropertyGraph, IncrementalEcpgEngine, TaintFlowPath,
};
pub use structural_entity_merger::{
    EntityKind, EntityMergeResolution, MergeError, SemanticMergeResult, StructuralEntity,
    StructuralEntityMerger,
};
