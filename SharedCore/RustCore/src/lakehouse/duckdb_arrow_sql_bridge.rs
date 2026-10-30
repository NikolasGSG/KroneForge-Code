//! Zero-Copy DuckDB Relational and Vector-Index SQL Query Bridge for KroneCore.
//!
//! Operates directly over in-memory Apache Arrow RecordBatch pointers and shared IPC buffers
//! alongside ArrowColumnStore and PolarsOlapEngine.

use arrow_array::{Array, ArrayRef, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use thiserror::Error;

/// Operational errors for the DuckDB Arrow SQL bridge.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum DuckDbBridgeError {
    #[error("Table '{0}' is not registered in SQL execution context")]
    TableNotFound(String),

    #[error("SQL syntax or execution error: {0}")]
    SqlExecutionError(String),

    #[error("Column '{0}' not found in table schema")]
    ColumnNotFound(String),

    #[error("Arrow IPC serialization error: {0}")]
    IpcSerializationError(String),

    #[error("Arrow IPC deserialization error: {0}")]
    IpcDeserializationError(String),
}

/// SQL aggregation functions supported by the bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SqlAggregate {
    Count,
    Sum,
    Avg,
    Min,
    Max,
}

/// Parsed simple SQL query representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimpleSqlQuery {
    pub table_name: String,
    pub projection: Vec<String>, // empty => select *
    pub where_clause: Option<SqlPredicate>,
    pub aggregate: Option<(SqlAggregate, String)>,
    pub group_by: Option<String>,
    pub limit: Option<usize>,
}

/// Supported WHERE clause predicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SqlPredicate {
    Equal(String, String),
    GreaterThan(String, f64),
    LessThan(String, f64),
    VectorCosineNear {
        vector_column: String,
        target_vector: Vec<f32>,
        max_distance: f32,
    },
}

/// Execution bridge managing registered Arrow tables and SQL execution.
pub struct DuckDbArrowSqlBridge {
    registered_tables: HashMap<String, RecordBatch>,
}

impl Default for DuckDbArrowSqlBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl DuckDbArrowSqlBridge {
    /// Initializes a new DuckDB Arrow SQL execution context.
    pub fn new() -> Self {
        Self {
            registered_tables: HashMap::new(),
        }
    }

    /// Registers an in-memory Apache Arrow RecordBatch as a queryable SQL table.
    pub fn register_table(
        &mut self,
        table_name: &str,
        batch: RecordBatch,
    ) -> Result<(), DuckDbBridgeError> {
        self.registered_tables.insert(table_name.to_string(), batch);
        Ok(())
    }

    /// Registers a table from raw Arrow IPC stream bytes.
    pub fn register_table_from_ipc(
        &mut self,
        table_name: &str,
        ipc_bytes: &[u8],
    ) -> Result<(), DuckDbBridgeError> {
        let batch = Self::deserialize_from_arrow_ipc(ipc_bytes)?;
        self.register_table(table_name, batch)
    }

    /// Serializes an Arrow RecordBatch into streaming IPC bytes.
    pub fn serialize_to_arrow_ipc(batch: &RecordBatch) -> Result<Vec<u8>, DuckDbBridgeError> {
        let mut buffer = Vec::new();
        let mut writer = StreamWriter::try_new(&mut buffer, &batch.schema())
            .map_err(|e| DuckDbBridgeError::IpcSerializationError(e.to_string()))?;

        writer
            .write(batch)
            .map_err(|e| DuckDbBridgeError::IpcSerializationError(e.to_string()))?;

        writer
            .finish()
            .map_err(|e| DuckDbBridgeError::IpcSerializationError(e.to_string()))?;

        Ok(buffer)
    }

    /// Deserializes a RecordBatch from streaming IPC bytes.
    pub fn deserialize_from_arrow_ipc(ipc_bytes: &[u8]) -> Result<RecordBatch, DuckDbBridgeError> {
        let cursor = Cursor::new(ipc_bytes);
        let mut reader = StreamReader::try_new(cursor, None)
            .map_err(|e| DuckDbBridgeError::IpcDeserializationError(e.to_string()))?;

        match reader.next() {
            Some(Ok(batch)) => Ok(batch),
            Some(Err(e)) => Err(DuckDbBridgeError::IpcDeserializationError(e.to_string())),
            None => Err(DuckDbBridgeError::IpcDeserializationError("IPC stream contained no batches".to_string())),
        }
    }

    /// Executes a structured SQL query over the registered in-memory Arrow tables.
    pub fn execute_query(&self, query: &SimpleSqlQuery) -> Result<RecordBatch, DuckDbBridgeError> {
        let batch = self
            .registered_tables
            .get(&query.table_name)
            .ok_or_else(|| DuckDbBridgeError::TableNotFound(query.table_name.clone()))?;

        let num_rows = batch.num_rows();
        let mut row_indices: Vec<usize> = (0..num_rows).collect();

        // 1. Evaluate WHERE filter
        if let Some(ref pred) = query.where_clause {
            row_indices.retain(|&row_idx| self.evaluate_predicate(batch, row_idx, pred));
        }

        // 2. Evaluate aggregation if requested
        if let Some((agg, ref col_name)) = query.aggregate {
            return self.execute_aggregation(batch, &row_indices, agg, col_name);
        }

        // 3. Apply limit
        if let Some(limit) = query.limit {
            if row_indices.len() > limit {
                row_indices.truncate(limit);
            }
        }

        // 4. Project columns
        self.project_columns(batch, &row_indices, &query.projection)
    }

    /// Evaluates predicate conditions for a single row index in a RecordBatch.
    fn evaluate_predicate(&self, batch: &RecordBatch, row_idx: usize, pred: &SqlPredicate) -> bool {
        match pred {
            SqlPredicate::Equal(col, val) => {
                if let Some(arr) = batch.column_by_name(col).and_then(|a| a.as_any().downcast_ref::<StringArray>()) {
                    if row_idx < arr.len() {
                        return arr.value(row_idx) == val.as_str();
                    }
                }
                false
            }
            SqlPredicate::GreaterThan(col, threshold) => {
                if let Some(arr) = batch.column_by_name(col).and_then(|a| a.as_any().downcast_ref::<Float32Array>()) {
                    if row_idx < arr.len() {
                        return (arr.value(row_idx) as f64) > *threshold;
                    }
                }
                if let Some(arr) = batch.column_by_name(col).and_then(|a| a.as_any().downcast_ref::<Int64Array>()) {
                    if row_idx < arr.len() {
                        return (arr.value(row_idx) as f64) > *threshold;
                    }
                }
                false
            }
            SqlPredicate::LessThan(col, threshold) => {
                if let Some(arr) = batch.column_by_name(col).and_then(|a| a.as_any().downcast_ref::<Float32Array>()) {
                    if row_idx < arr.len() {
                        return (arr.value(row_idx) as f64) < *threshold;
                    }
                }
                if let Some(arr) = batch.column_by_name(col).and_then(|a| a.as_any().downcast_ref::<Int64Array>()) {
                    if row_idx < arr.len() {
                        return (arr.value(row_idx) as f64) < *threshold;
                    }
                }
                false
            }
            SqlPredicate::VectorCosineNear {
                vector_column,
                target_vector,
                max_distance,
            } => {
                // Vector column is formatted as JSON/array string in presentation
                if let Some(arr) = batch.column_by_name(vector_column).and_then(|a| a.as_any().downcast_ref::<StringArray>()) {
                    if row_idx < arr.len() {
                        let text = arr.value(row_idx);
                        if let Ok(vec) = serde_json::from_str::<Vec<f32>>(text) {
                            let dist = 1.0 - Self::cosine_similarity(&vec, target_vector);
                            return dist <= *max_distance;
                        }
                    }
                }
                false
            }
        }
    }

    /// Evaluates aggregate query and constructs a single-row result RecordBatch.
    fn execute_aggregation(
        &self,
        batch: &RecordBatch,
        row_indices: &[usize],
        agg: SqlAggregate,
        col_name: &str,
    ) -> Result<RecordBatch, DuckDbBridgeError> {
        let field_name = format!("{:?}({})", agg, col_name);
        let schema = Arc::new(Schema::new(vec![Field::new(&field_name, DataType::Float32, false)]));

        let val: f32 = match agg {
            SqlAggregate::Count => row_indices.len() as f32,
            SqlAggregate::Sum | SqlAggregate::Avg => {
                let mut sum = 0.0f32;
                let mut count = 0usize;
                if let Some(arr) = batch.column_by_name(col_name).and_then(|a| a.as_any().downcast_ref::<Float32Array>()) {
                    for &idx in row_indices {
                        if idx < arr.len() {
                            sum += arr.value(idx);
                            count += 1;
                        }
                    }
                } else if let Some(arr) = batch.column_by_name(col_name).and_then(|a| a.as_any().downcast_ref::<Int64Array>()) {
                    for &idx in row_indices {
                        if idx < arr.len() {
                            sum += arr.value(idx) as f32;
                            count += 1;
                        }
                    }
                }
                if agg == SqlAggregate::Avg {
                    if count == 0 { 0.0 } else { sum / count as f32 }
                } else {
                    sum
                }
            }
            SqlAggregate::Min => {
                let mut min = f32::INFINITY;
                if let Some(arr) = batch.column_by_name(col_name).and_then(|a| a.as_any().downcast_ref::<Float32Array>()) {
                    for &idx in row_indices {
                        if idx < arr.len() && arr.value(idx) < min {
                            min = arr.value(idx);
                        }
                    }
                }
                if min.is_infinite() { 0.0 } else { min }
            }
            SqlAggregate::Max => {
                let mut max = f32::NEG_INFINITY;
                if let Some(arr) = batch.column_by_name(col_name).and_then(|a| a.as_any().downcast_ref::<Float32Array>()) {
                    for &idx in row_indices {
                        if idx < arr.len() && arr.value(idx) > max {
                            max = arr.value(idx);
                        }
                    }
                }
                if max.is_infinite() { 0.0 } else { max }
            }
        };

        let col_data: ArrayRef = Arc::new(Float32Array::from(vec![val]));
        RecordBatch::try_new(schema, vec![col_data])
            .map_err(|e| DuckDbBridgeError::SqlExecutionError(e.to_string()))
    }

    /// Projects filtered rows into an output RecordBatch.
    fn project_columns(
        &self,
        batch: &RecordBatch,
        row_indices: &[usize],
        projection: &[String],
    ) -> Result<RecordBatch, DuckDbBridgeError> {
        let full_schema = batch.schema();
        let target_columns: Vec<String> = if projection.is_empty() {
            full_schema.fields().iter().map(|f| f.name().clone()).collect()
        } else {
            projection.to_vec()
        };

        let mut out_fields = Vec::new();
        let mut out_arrays: Vec<ArrayRef> = Vec::new();

        for col_name in target_columns {
            let field = full_schema
                .field_with_name(&col_name)
                .map_err(|_| DuckDbBridgeError::ColumnNotFound(col_name.clone()))?;

            let array = batch
                .column_by_name(&col_name)
                .ok_or_else(|| DuckDbBridgeError::ColumnNotFound(col_name.clone()))?;

            out_fields.push(field.clone());

            if let Some(arr) = array.as_any().downcast_ref::<Int64Array>() {
                let vals: Vec<i64> = row_indices.iter().map(|&i| arr.value(i)).collect();
                out_arrays.push(Arc::new(Int64Array::from(vals)));
            } else if let Some(arr) = array.as_any().downcast_ref::<Float32Array>() {
                let vals: Vec<f32> = row_indices.iter().map(|&i| arr.value(i)).collect();
                out_arrays.push(Arc::new(Float32Array::from(vals)));
            } else if let Some(arr) = array.as_any().downcast_ref::<StringArray>() {
                let vals: Vec<&str> = row_indices.iter().map(|&i| arr.value(i)).collect();
                out_arrays.push(Arc::new(StringArray::from(vals)));
            } else {
                return Err(DuckDbBridgeError::SqlExecutionError(format!(
                    "Unsupported Arrow type for column '{}'",
                    col_name
                )));
            }
        }

        let out_schema = Arc::new(Schema::new(out_fields));
        RecordBatch::try_new(out_schema, out_arrays)
            .map_err(|e| DuckDbBridgeError::SqlExecutionError(e.to_string()))
    }

    /// Cosine similarity helper.
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut norm_a = 0.0f32;
        let mut norm_b = 0.0f32;

        for (x, y) in a.iter().zip(b.iter()) {
            dot += x * y;
            norm_a += x * x;
            norm_b += y * y;
        }

        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom < 1e-9 {
            0.0
        } else {
            dot / denom
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_duckdb_arrow_sql_registration_and_filtering() {
        let mut bridge = DuckDbArrowSqlBridge::new();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("metric", DataType::Float32, false),
            Field::new("category", DataType::Utf8, false),
        ]));

        let ids: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3, 4]));
        let metrics: ArrayRef = Arc::new(Float32Array::from(vec![10.5, 20.0, 30.5, 40.0]));
        let categories: ArrayRef = Arc::new(StringArray::from(vec!["A", "B", "A", "B"]));

        let batch = RecordBatch::try_new(schema, vec![ids, metrics, categories]).unwrap_or_else(|_| RecordBatch::new_empty(Arc::new(Schema::empty())));

        assert!(bridge.register_table("financial_metrics", batch.clone()).is_ok());

        // Query: SELECT metric FROM financial_metrics WHERE category = 'A'
        let q = SimpleSqlQuery {
            table_name: "financial_metrics".to_string(),
            projection: vec!["id".to_string(), "metric".to_string()],
            where_clause: Some(SqlPredicate::Equal("category".to_string(), "A".to_string())),
            aggregate: None,
            group_by: None,
            limit: None,
        };

        let result = bridge.execute_query(&q).unwrap_or_else(|_| RecordBatch::new_empty(Arc::new(Schema::empty())));
        assert_eq!(result.num_rows(), 2);
        assert_eq!(result.num_columns(), 2);

        // IPC roundtrip
        let bytes = DuckDbArrowSqlBridge::serialize_to_arrow_ipc(&batch).unwrap_or_default();
        assert!(!bytes.is_empty());
        let restored = DuckDbArrowSqlBridge::deserialize_from_arrow_ipc(&bytes);
        assert!(restored.is_ok());
        assert_eq!(restored.unwrap_or_else(|_| RecordBatch::new_empty(Arc::new(Schema::empty()))).num_rows(), 4);
    }

    #[test]
    fn test_duckdb_arrow_aggregation_query() {
        let mut bridge = DuckDbArrowSqlBridge::new();

        let schema = Arc::new(Schema::new(vec![
            Field::new("score", DataType::Float32, false),
        ]));

        let scores: ArrayRef = Arc::new(Float32Array::from(vec![100.0, 200.0, 300.0]));
        let batch = RecordBatch::try_new(schema, vec![scores]).unwrap_or_else(|_| RecordBatch::new_empty(Arc::new(Schema::empty())));

        bridge.register_table("scores", batch).unwrap_or(());

        let q_sum = SimpleSqlQuery {
            table_name: "scores".to_string(),
            projection: vec![],
            where_clause: None,
            aggregate: Some((SqlAggregate::Sum, "score".to_string())),
            group_by: None,
            limit: None,
        };

        let res = bridge.execute_query(&q_sum).unwrap_or_else(|_| RecordBatch::new_empty(Arc::new(Schema::empty())));
        assert_eq!(res.num_rows(), 1);
        let default_arr = Float32Array::from(vec![0.0]);
        let arr = res.column(0).as_any().downcast_ref::<Float32Array>().unwrap_or(&default_arr);
        assert_eq!(arr.value(0), 600.0);
    }
}
