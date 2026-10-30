//! Unified Zero-Copy Multimodal Lakehouse (LanceDB + DuckDB) Module for KroneCore.

pub mod lancedb_multimodal_store;
pub mod duckdb_arrow_sql_bridge;
pub mod lance_workspace_time_travel;

pub use lancedb_multimodal_store::{
    ColumnType, ColumnValue, HnswConfig, IvfPqConfig, LanceDbError, LanceDbStore,
    LanceFragment, LanceTable, MultimodalBlob, TableColumn, TableSchema, VectorIndexConfig,
    VectorMetric,
};
pub use duckdb_arrow_sql_bridge::{
    DuckDbArrowSqlBridge, DuckDbBridgeError, SimpleSqlQuery, SqlAggregate, SqlPredicate,
};
pub use lance_workspace_time_travel::{
    LanceWorkspaceTimeTravel, ManifestCommit, TimeTravelError, VersionDiff, WorkspaceArtifactType,
};
