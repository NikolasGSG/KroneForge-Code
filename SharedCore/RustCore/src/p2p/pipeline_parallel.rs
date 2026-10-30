//! Native Distributed Pipeline Parallel Runtime.
//! Feature 52: Coordinates micro-batch forward activation handoffs and layer sharding
//! schedules across distributed cluster nodes with minimal pipeline bubble overhead.

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Configuration for a discrete pipeline parallel execution stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineStageConfig {
    pub stage_id: usize,
    pub node_id: String,
    pub start_layer: usize,
    pub end_layer: usize,
    pub total_layers: usize,
    pub prev_stage_endpoint: Option<String>,
    pub next_stage_endpoint: Option<String>,
}

/// Metadata header preceding activation tensor payloads across network handoffs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationHeader {
    pub batch_id: u64,
    pub micro_batch_index: usize,
    pub stage_id: usize,
    pub hidden_dim: usize,
    pub seq_len: usize,
    pub element_count: usize,
}

/// Active in-memory buffer tracking in-flight activation states.
#[derive(Debug, Clone)]
pub struct ActivationBuffer {
    pub header: ActivationHeader,
    pub tensor_values: Vec<f32>,
    pub received_timestamp: u64,
}

/// Thread-safe Pipeline Parallel Coordinator managing micro-batch handoffs.
#[derive(Clone)]
pub struct PipelineParallelRuntime {
    local_stage: Arc<RwLock<Option<PipelineStageConfig>>>,
    in_flight_activations: Arc<RwLock<HashMap<(u64, usize), ActivationBuffer>>>,
}

impl Default for PipelineParallelRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineParallelRuntime {
    pub fn new() -> Self {
        Self {
            local_stage: Arc::new(RwLock::new(None)),
            in_flight_activations: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Sets local node's stage parameters.
    pub fn configure_local_stage(&self, config: PipelineStageConfig) {
        let mut stage_lock = self.local_stage.write();
        *stage_lock = Some(config);
    }

    /// Calculates theoretical pipeline bubble fraction for 1F1B or GPipe:
    /// Bubble = (stages - 1) / (num_microbatches + stages - 1)
    pub fn calculate_bubble_overhead(num_stages: usize, num_microbatches: usize) -> f64 {
        if num_stages <= 1 || num_microbatches == 0 {
            return 0.0;
        }
        let numerator = (num_stages - 1) as f64;
        let denominator = (num_microbatches + num_stages - 1) as f64;
        numerator / denominator
    }

    /// Serializes an activation tensor alongside its header into a contiguous byte buffer.
    pub fn serialize_activation(
        &self,
        batch_id: u64,
        micro_batch_index: usize,
        hidden_dim: usize,
        seq_len: usize,
        tensor_data: &[f32],
    ) -> Result<Vec<u8>, String> {
        let stage_id = self.local_stage.read().as_ref().map(|s| s.stage_id).unwrap_or(0);

        if tensor_data.len() != hidden_dim * seq_len {
            return Err(format!(
                "Tensor element count mismatch: expected {}, got {}",
                hidden_dim * seq_len,
                tensor_data.len()
            ));
        }

        let header = ActivationHeader {
            batch_id,
            micro_batch_index,
            stage_id,
            hidden_dim,
            seq_len,
            element_count: tensor_data.len(),
        };

        let header_json = serde_json::to_string(&header)
            .map_err(|e| format!("Failed to serialize activation header: {}", e))?;
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u32;

        let total_size = 4 + header_bytes.len() + (tensor_data.len() * 4);
        let mut out = Vec::with_capacity(total_size);

        out.extend_from_slice(&header_len.to_be_bytes());
        out.extend_from_slice(header_bytes);

        for val in tensor_data {
            out.extend_from_slice(&val.to_bits().to_be_bytes());
        }

        Ok(out)
    }

    /// Deserializes a network activation payload into header and float vector.
    pub fn deserialize_activation(&self, raw_bytes: &[u8]) -> Result<(ActivationHeader, Vec<f32>), String> {
        if raw_bytes.len() < 4 {
            return Err("Byte slice too short for activation framing".to_string());
        }

        let header_len = u32::from_be_bytes([raw_bytes[0], raw_bytes[1], raw_bytes[2], raw_bytes[3]]) as usize;
        if raw_bytes.len() < 4 + header_len {
            return Err("Incomplete activation header payload".to_string());
        }

        let header_slice = &raw_bytes[4..4 + header_len];
        let header: ActivationHeader = serde_json::from_slice(header_slice)
            .map_err(|e| format!("Invalid activation header JSON: {}", e))?;

        let tensor_bytes = &raw_bytes[4 + header_len..];
        let expected_bytes = header.element_count * 4;

        if tensor_bytes.len() != expected_bytes {
            return Err(format!(
                "Tensor payload byte length mismatch: expected {}, got {}",
                expected_bytes,
                tensor_bytes.len()
            ));
        }

        let mut tensor_data = Vec::with_capacity(header.element_count);
        for chunk in tensor_bytes.chunks_exact(4) {
            let bits = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            tensor_data.push(f32::from_bits(bits));
        }

        // Store in active in-flight map
        {
            let mut map = self.in_flight_activations.write();
            map.insert(
                (header.batch_id, header.micro_batch_index),
                ActivationBuffer {
                    header: header.clone(),
                    tensor_values: tensor_data.clone(),
                    received_timestamp: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs(),
                },
            );
        }

        Ok((header, tensor_data))
    }

    /// Retrieves and clears a completed activation buffer for consumption by local layers.
    pub fn pop_activation(&self, batch_id: u64, micro_batch_index: usize) -> Option<ActivationBuffer> {
        let mut map = self.in_flight_activations.write();
        map.remove(&(batch_id, micro_batch_index))
    }
}
