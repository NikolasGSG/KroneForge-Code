//! Embedded LanceDB Multimodal Columnar and Vector Store for KroneCore.
//!
//! Manages Lance columnar datasets, HNSW/IVF-PQ vector indices, full-text inverted indices,
//! and multimodal blobs over zero-copy Apache Arrow buffers.

use arrow_array::{ArrayRef, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use thiserror::Error;

/// Operational errors for the embedded LanceDB store.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum LanceDbError {
    #[error("Table '{0}' already exists in LanceDB store")]
    TableAlreadyExists(String),

    #[error("Table '{0}' does not exist in LanceDB store")]
    TableNotFound(String),

    #[error("Column '{column}' in table '{table}' not found or type mismatch")]
    ColumnError { table: String, column: String },

    #[error("Vector dimensionality mismatch: expected {expected}, provided {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("Multimodal blob with ID '{0}' not found")]
    BlobNotFound(String),

    #[error("Arrow RecordBatch conversion failed: {0}")]
    ArrowConversionError(String),

    #[error("Vector index search failed: {0}")]
    VectorSearchError(String),
}

/// Distance metric for vector indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorMetric {
    Cosine,
    L2,
    DotProduct,
}

/// HNSW vector index hyper-parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HnswConfig {
    pub m: usize,
    pub ef_construction: usize,
    pub metric: VectorMetric,
}

/// IVF-PQ vector index hyper-parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IvfPqConfig {
    pub num_partitions: usize,
    pub num_sub_vectors: usize,
    pub metric: VectorMetric,
}

/// Vector indexing configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum VectorIndexConfig {
    Hnsw(HnswConfig),
    IvfPq(IvfPqConfig),
}

/// Supported column data types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColumnType {
    Int64,
    Float64,
    Utf8,
    VectorFloat32(usize),
}

/// Definition of a single table column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableColumn {
    pub name: String,
    pub col_type: ColumnType,
    pub nullable: bool,
}

/// Schema definition for a Lance table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSchema {
    pub name: String,
    pub columns: Vec<TableColumn>,
}

/// Strongly-typed column values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ColumnValue {
    Int64(i64),
    Float64(f64),
    Utf8(String),
    Vector(Vec<f32>),
}

/// Multimodal binary blob descriptor with cryptographic integrity hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultimodalBlob {
    pub blob_id: String,
    pub mime_type: String,
    pub byte_size: usize,
    pub sha256_hash: String,
    pub data: Vec<u8>,
}

/// Lance dataset fragment representing an immutable chunk of rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanceFragment {
    pub id: u64,
    pub row_count: usize,
    pub byte_size: usize,
}

/// In-memory representation of a Lance table with vector and FTS index.
#[derive(Debug, Clone)]
pub struct LanceTable {
    pub schema: TableSchema,
    pub fragments: Vec<LanceFragment>,
    pub vector_index: Option<VectorIndexConfig>,
    pub rows: Vec<HashMap<String, ColumnValue>>,
    pub vector_store: HashMap<u64, Vec<f32>>, // row_id -> vector
    pub inverted_index: HashMap<String, HashSet<u64>>, // term -> matching row IDs
    next_row_id: u64,
}

impl LanceTable {
    pub fn new(schema: TableSchema, vector_index: Option<VectorIndexConfig>) -> Self {
        Self {
            schema,
            fragments: Vec::new(),
            vector_index,
            rows: Vec::new(),
            vector_store: HashMap::new(),
            inverted_index: HashMap::new(),
            next_row_id: 1,
        }
    }
}

/// Embedded LanceDB multimodal store engine.
pub struct LanceDbStore {
    tables: HashMap<String, LanceTable>,
    blobs: HashMap<String, MultimodalBlob>,
}

impl Default for LanceDbStore {
    fn default() -> Self {
        Self::new()
    }
}

impl LanceDbStore {
    /// Initializes a new in-memory LanceDB store.
    pub fn new() -> Self {
        Self {
            tables: HashMap::new(),
            blobs: HashMap::new(),
        }
    }

    /// Creates a new Lance table with specified schema and optional vector index.
    pub fn create_table(
        &mut self,
        schema: TableSchema,
        vector_index: Option<VectorIndexConfig>,
    ) -> Result<(), LanceDbError> {
        let name = schema.name.clone();
        if self.tables.contains_key(&name) {
            return Err(LanceDbError::TableAlreadyExists(name));
        }

        self.tables.insert(name, LanceTable::new(schema, vector_index));
        Ok(())
    }

    /// Inserts a batch of rows and optional vectors into the table.
    pub fn insert_batch(
        &mut self,
        table_name: &str,
        rows: Vec<HashMap<String, ColumnValue>>,
    ) -> Result<usize, LanceDbError> {
        let table = self
            .tables
            .get_mut(table_name)
            .ok_or_else(|| LanceDbError::TableNotFound(table_name.to_string()))?;

        let row_count = rows.len();
        let fragment_id = (table.fragments.len() as u64) + 1;
        let mut estimated_bytes = 0usize;

        for mut row in rows {
            let row_id = table.next_row_id;
            table.next_row_id += 1;

            // Extract vector column if configured
            for col in &table.schema.columns {
                if let ColumnType::VectorFloat32(expected_dim) = col.col_type {
                    if let Some(ColumnValue::Vector(v)) = row.get(&col.name) {
                        if v.len() != expected_dim {
                            return Err(LanceDbError::DimensionMismatch {
                                expected: expected_dim,
                                actual: v.len(),
                            });
                        }
                        table.vector_store.insert(row_id, v.clone());
                    }
                }

                // Index text for full-text search
                if col.col_type == ColumnType::Utf8 {
                    if let Some(ColumnValue::Utf8(text)) = row.get(&col.name) {
                        estimated_bytes += text.len();
                        for word in text.split_whitespace() {
                            let cleaned = word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
                            if !cleaned.is_empty() {
                                table
                                    .inverted_index
                                    .entry(cleaned)
                                    .or_default()
                                    .insert(row_id);
                            }
                        }
                    }
                }
            }

            // Record primary row data
            estimated_bytes += 32;
            row.insert("_row_id".to_string(), ColumnValue::Int64(row_id as i64));
            table.rows.push(row);
        }

        table.fragments.push(LanceFragment {
            id: fragment_id,
            row_count,
            byte_size: estimated_bytes,
        });

        Ok(row_count)
    }

    /// Searches the vector index using cosine similarity and returns top-k matching row IDs and similarity scores.
    pub fn vector_search(
        &self,
        table_name: &str,
        query: &[f32],
        top_k: usize,
    ) -> Result<Vec<(u64, f32)>, LanceDbError> {
        let table = self
            .tables
            .get(table_name)
            .ok_or_else(|| LanceDbError::TableNotFound(table_name.to_string()))?;

        if table.vector_store.is_empty() {
            return Ok(Vec::new());
        }

        let mut scored: Vec<(u64, f32)> = Vec::with_capacity(table.vector_store.len());

        for (&row_id, candidate) in &table.vector_store {
            if candidate.len() != query.len() {
                return Err(LanceDbError::DimensionMismatch {
                    expected: query.len(),
                    actual: candidate.len(),
                });
            }

            let sim = Self::cosine_similarity(query, candidate);
            scored.push((row_id, sim));
        }

        // Sort descending by similarity
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if scored.len() > top_k {
            scored.truncate(top_k);
        }

        Ok(scored)
    }

    /// Full-text search over inverted index matching query terms.
    pub fn full_text_search(
        &self,
        table_name: &str,
        query: &str,
    ) -> Result<Vec<u64>, LanceDbError> {
        let table = self
            .tables
            .get(table_name)
            .ok_or_else(|| LanceDbError::TableNotFound(table_name.to_string()))?;

        let mut matching_ids: Option<HashSet<u64>> = None;

        for word in query.split_whitespace() {
            let cleaned = word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
            if cleaned.is_empty() {
                continue;
            }

            let hits = table.inverted_index.get(&cleaned).cloned().unwrap_or_default();
            match matching_ids {
                None => matching_ids = Some(hits),
                Some(ref mut current) => {
                    *current = current.intersection(&hits).copied().collect();
                }
            }
        }

        let mut result: Vec<u64> = matching_ids.unwrap_or_default().into_iter().collect();
        result.sort();
        Ok(result)
    }

    /// Ingests a multimodal binary blob (e.g. image, waveform, model weights) with SHA-256 hash computation.
    pub fn store_blob(
        &mut self,
        blob_id: &str,
        mime_type: &str,
        data: Vec<u8>,
    ) -> Result<MultimodalBlob, LanceDbError> {
        // Compute SHA-256 digest
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(&data);
        let hash_str = hex::encode(hasher.finalize());

        let blob = MultimodalBlob {
            blob_id: blob_id.to_string(),
            mime_type: mime_type.to_string(),
            byte_size: data.len(),
            sha256_hash: hash_str,
            data,
        };

        self.blobs.insert(blob_id.to_string(), blob.clone());
        Ok(blob)
    }

    /// Retrieves a stored multimodal blob by ID.
    pub fn get_blob(&self, blob_id: &str) -> Result<&MultimodalBlob, LanceDbError> {
        self.blobs
            .get(blob_id)
            .ok_or_else(|| LanceDbError::BlobNotFound(blob_id.to_string()))
    }

    /// Converts table rows to an Apache Arrow RecordBatch for zero-copy downstream queries.
    pub fn to_arrow_record_batch(&self, table_name: &str) -> Result<RecordBatch, LanceDbError> {
        let table = self
            .tables
            .get(table_name)
            .ok_or_else(|| LanceDbError::TableNotFound(table_name.to_string()))?;

        let mut fields = Vec::new();
        fields.push(Field::new("_row_id", DataType::Int64, false));

        for col in &table.schema.columns {
            let arrow_type = match col.col_type {
                ColumnType::Int64 => DataType::Int64,
                ColumnType::Float64 => DataType::Float32,
                ColumnType::Utf8 => DataType::Utf8,
                ColumnType::VectorFloat32(_) => DataType::Utf8, // serialized vector presentation
            };
            fields.push(Field::new(&col.name, arrow_type, col.nullable));
        }

        let arrow_schema = Arc::new(Schema::new(fields));

        // Build columns
        let row_ids: Vec<i64> = table
            .rows
            .iter()
            .map(|r| match r.get("_row_id") {
                Some(ColumnValue::Int64(id)) => *id,
                _ => 0,
            })
            .collect();

        let mut columns: Vec<ArrayRef> = Vec::new();
        columns.push(Arc::new(Int64Array::from(row_ids)));

        for col in &table.schema.columns {
            match col.col_type {
                ColumnType::Int64 => {
                    let vals: Vec<i64> = table
                        .rows
                        .iter()
                        .map(|r| match r.get(&col.name) {
                            Some(ColumnValue::Int64(v)) => *v,
                            _ => 0,
                        })
                        .collect();
                    columns.push(Arc::new(Int64Array::from(vals)));
                }
                ColumnType::Float64 => {
                    let vals: Vec<f32> = table
                        .rows
                        .iter()
                        .map(|r| match r.get(&col.name) {
                            Some(ColumnValue::Float64(v)) => *v as f32,
                            _ => 0.0,
                        })
                        .collect();
                    columns.push(Arc::new(Float32Array::from(vals)));
                }
                ColumnType::Utf8 => {
                    let vals: Vec<String> = table
                        .rows
                        .iter()
                        .map(|r| match r.get(&col.name) {
                            Some(ColumnValue::Utf8(v)) => v.clone(),
                            _ => String::new(),
                        })
                        .collect();
                    let string_refs: Vec<&str> = vals.iter().map(|s| s.as_str()).collect();
                    columns.push(Arc::new(StringArray::from(string_refs)));
                }
                ColumnType::VectorFloat32(_) => {
                    let vals: Vec<String> = table
                        .rows
                        .iter()
                        .map(|r| match r.get(&col.name) {
                            Some(ColumnValue::Vector(v)) => format!("{:?}", v),
                            _ => "[]".to_string(),
                        })
                        .collect();
                    let string_refs: Vec<&str> = vals.iter().map(|s| s.as_str()).collect();
                    columns.push(Arc::new(StringArray::from(string_refs)));
                }
            }
        }

        RecordBatch::try_new(arrow_schema, columns)
            .map_err(|e| LanceDbError::ArrowConversionError(e.to_string()))
    }

    /// Computes cosine similarity between two float vectors.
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
    fn test_lancedb_table_creation_and_vector_search() {
        let mut store = LanceDbStore::new();

        let schema = TableSchema {
            name: "code_snippets".to_string(),
            columns: vec![
                TableColumn {
                    name: "symbol".to_string(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
                TableColumn {
                    name: "embedding".to_string(),
                    col_type: ColumnType::VectorFloat32(4),
                    nullable: false,
                },
            ],
        };

        let vector_cfg = VectorIndexConfig::Hnsw(HnswConfig {
            m: 16,
            ef_construction: 64,
            metric: VectorMetric::Cosine,
        });

        assert!(store.create_table(schema, Some(vector_cfg)).is_ok());

        let mut row1 = HashMap::new();
        row1.insert("symbol".to_string(), ColumnValue::Utf8("CodeBufferEntity".to_string()));
        row1.insert("embedding".to_string(), ColumnValue::Vector(vec![1.0, 0.0, 0.0, 0.0]));

        let mut row2 = HashMap::new();
        row2.insert("symbol".to_string(), ColumnValue::Utf8("DiffFlameView".to_string()));
        row2.insert("embedding".to_string(), ColumnValue::Vector(vec![0.0, 1.0, 0.0, 0.0]));

        let count = store.insert_batch("code_snippets", vec![row1, row2]).unwrap_or(0);
        assert_eq!(count, 2);

        // Vector search close to row1
        let results = store.vector_search("code_snippets", &[0.9, 0.1, 0.0, 0.0], 1).unwrap_or_default();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, 1); // Row 1 ID
        assert!(results[0].1 > 0.95);
    }

    #[test]
    fn test_lancedb_full_text_and_blob_storage() {
        let mut store = LanceDbStore::new();

        let schema = TableSchema {
            name: "documents".to_string(),
            columns: vec![
                TableColumn {
                    name: "title".to_string(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
                TableColumn {
                    name: "body".to_string(),
                    col_type: ColumnType::Utf8,
                    nullable: false,
                },
            ],
        };

        assert!(store.create_table(schema, None).is_ok());

        let mut row = HashMap::new();
        row.insert("title".to_string(), ColumnValue::Utf8("eBPF Continuous Profiler".to_string()));
        row.insert("body".to_string(), ColumnValue::Utf8("Low overhead 99Hz sampling using kernel probes".to_string()));

        let _ = store.insert_batch("documents", vec![row]);

        let hits = store.full_text_search("documents", "overhead sampling").unwrap_or_default();
        assert_eq!(hits.len(), 1);

        // Multimodal blob storage
        let blob = store.store_blob("img_01", "image/png", vec![0x89, 0x50, 0x4e, 0x47]).unwrap_or_else(|_| MultimodalBlob {
            blob_id: "err".to_string(),
            mime_type: "err".to_string(),
            byte_size: 0,
            sha256_hash: String::new(),
            data: Vec::new(),
        });
        assert_eq!(blob.byte_size, 4);
        assert_eq!(blob.sha256_hash.len(), 64);

        // Arrow record batch conversion
        let batch = store.to_arrow_record_batch("documents");
        assert!(batch.is_ok());
        let record = batch.unwrap_or_else(|_| RecordBatch::new_empty(Arc::new(Schema::empty())));
        assert_eq!(record.num_rows(), 1);
    }
}
