//! Parca pprof Columnar Storage Engine for KroneCore.
//!
//! Stores raw continuous CPU, off-CPU (fgprof), and heap profile data in label-indexed
//! columnar buffers across Git branches, commits, and sovereign versions.
//! Provides sub-millisecond differential profile querying and regression analysis.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

/// Profile storage and query errors.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ProfileStoreError {
    #[error("Profile with ID {0} not found in column store")]
    ProfileNotFound(String),

    #[error("Label mismatch: {0}")]
    LabelMismatch(String),

    #[error("Invalid pprof binary packet: {0}")]
    InvalidPprofData(String),
}

/// The metric type of a continuous profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProfileMetricType {
    CpuTimeNanos,
    OffCpuTimeNanos,
    AllocBytes,
    InUseBytes,
}

/// Metadata labels associated with a profile capture.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProfileLabels {
    pub branch: String,
    pub commit_sha: String,
    pub version: String,
    pub service: String,
}

/// A folded stack trace key representation: "main;tokio::run;worker".
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StackTraceKey(pub String);

/// Columnar representation of stacked samples.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ColumnarProfileData {
    pub timestamps_ns: Vec<u64>,
    pub stack_ids: Vec<u32>,
    pub values: Vec<i64>,
    pub dictionary: Vec<StackTraceKey>,
}

/// A stored continuous profile document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredProfile {
    pub profile_id: String,
    pub metric_type: ProfileMetricType,
    pub labels: ProfileLabels,
    pub total_samples: u64,
    pub total_value: i64,
    pub data: ColumnarProfileData,
}

/// Differential comparison between two profiles (e.g. Commit A vs Commit B).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DifferentialProfileReport {
    pub base_profile_id: String,
    pub head_profile_id: String,
    pub total_base_value: i64,
    pub total_head_value: i64,
    pub net_delta: i64,
    pub pct_change: f64,
    /// Stack trace -> (base_val, head_val, delta)
    pub stack_deltas: BTreeMap<String, (i64, i64, i64)>,
}

/// Parca-inspired label-indexed columnar profile storage engine.
pub struct ParcaPprofColumnStore {
    profiles: HashMap<String, StoredProfile>,
    index_by_commit: HashMap<String, Vec<String>>,
    index_by_branch: HashMap<String, Vec<String>>,
}

impl Default for ParcaPprofColumnStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ParcaPprofColumnStore {
    pub fn new() -> Self {
        Self {
            profiles: HashMap::new(),
            index_by_commit: HashMap::new(),
            index_by_branch: HashMap::new(),
        }
    }

    /// Ingests a structured profile into the columnar store.
    pub fn ingest_profile(
        &mut self,
        profile_id: &str,
        metric: ProfileMetricType,
        labels: ProfileLabels,
        samples: &[(StackTraceKey, i64, u64)], // (stack, value, timestamp)
    ) -> Result<String, ProfileStoreError> {
        let mut dict_map: HashMap<StackTraceKey, u32> = HashMap::new();
        let mut dictionary = Vec::new();
        let mut stack_ids = Vec::with_capacity(samples.len());
        let mut values = Vec::with_capacity(samples.len());
        let mut timestamps_ns = Vec::with_capacity(samples.len());
        let mut total_val: i64 = 0;

        for (stack, val, ts) in samples {
            let stack_id = if let Some(&id) = dict_map.get(stack) {
                id
            } else {
                let id = dictionary.len() as u32;
                dict_map.insert(stack.clone(), id);
                dictionary.push(stack.clone());
                id
            };

            stack_ids.push(stack_id);
            values.push(*val);
            timestamps_ns.push(*ts);
            total_val = total_val.saturating_add(*val);
        }

        let total_samples = samples.len() as u64;
        let stored = StoredProfile {
            profile_id: profile_id.to_string(),
            metric_type: metric,
            labels: labels.clone(),
            total_samples,
            total_value: total_val,
            data: ColumnarProfileData {
                timestamps_ns,
                stack_ids,
                values,
                dictionary,
            },
        };

        self.index_by_commit
            .entry(labels.commit_sha.clone())
            .or_default()
            .push(profile_id.to_string());
        self.index_by_branch
            .entry(labels.branch.clone())
            .or_default()
            .push(profile_id.to_string());

        self.profiles.insert(profile_id.to_string(), stored);
        Ok(profile_id.to_string())
    }

    /// Computes differential comparison between a base commit profile and head commit profile.
    pub fn compute_differential(
        &self,
        base_id: &str,
        head_id: &str,
    ) -> Result<DifferentialProfileReport, ProfileStoreError> {
        let base = self
            .profiles
            .get(base_id)
            .ok_or_else(|| ProfileStoreError::ProfileNotFound(base_id.to_string()))?;
        let head = self
            .profiles
            .get(head_id)
            .ok_or_else(|| ProfileStoreError::ProfileNotFound(head_id.to_string()))?;

        let mut base_aggregates: HashMap<String, i64> = HashMap::new();
        for (idx, &stack_id) in base.data.stack_ids.iter().enumerate() {
            if let Some(stack_key) = base.data.dictionary.get(stack_id as usize) {
                let val = base.data.values.get(idx).copied().unwrap_or(0);
                *base_aggregates.entry(stack_key.0.clone()).or_insert(0) += val;
            }
        }

        let mut head_aggregates: HashMap<String, i64> = HashMap::new();
        for (idx, &stack_id) in head.data.stack_ids.iter().enumerate() {
            if let Some(stack_key) = head.data.dictionary.get(stack_id as usize) {
                let val = head.data.values.get(idx).copied().unwrap_or(0);
                *head_aggregates.entry(stack_key.0.clone()).or_insert(0) += val;
            }
        }

        let mut all_keys: std::collections::BTreeSet<String> = BTreeSet::new();
        all_keys.extend(base_aggregates.keys().cloned());
        all_keys.extend(head_aggregates.keys().cloned());

        let mut stack_deltas = BTreeMap::new();
        for key in all_keys {
            let b = base_aggregates.get(&key).copied().unwrap_or(0);
            let h = head_aggregates.get(&key).copied().unwrap_or(0);
            stack_deltas.insert(key, (b, h, h - b));
        }

        let net_delta = head.total_value - base.total_value;
        let pct_change = if base.total_value == 0 {
            0.0
        } else {
            (net_delta as f64 / base.total_value as f64) * 100.0
        };

        Ok(DifferentialProfileReport {
            base_profile_id: base_id.to_string(),
            head_profile_id: head_id.to_string(),
            total_base_value: base.total_value,
            total_head_value: head.total_value,
            net_delta,
            pct_change,
            stack_deltas,
        })
    }
}

use std::collections::BTreeSet;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parca_pprof_column_store_differential() {
        let mut store = ParcaPprofColumnStore::new();

        let labels_base = ProfileLabels {
            branch: "main".to_string(),
            commit_sha: "abc1234".to_string(),
            version: "v3.0.0".to_string(),
            service: "krone_engine".to_string(),
        };

        let samples_base = vec![
            (StackTraceKey("main;parse_ast".to_string()), 1000, 100),
            (StackTraceKey("main;render_frame".to_string()), 2000, 101),
        ];

        store
            .ingest_profile("prof_base", ProfileMetricType::CpuTimeNanos, labels_base, &samples_base)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("Failed to ingest base"));

        let labels_head = ProfileLabels {
            branch: "feature/fast-ast".to_string(),
            commit_sha: "def5678".to_string(),
            version: "v3.1.0".to_string(),
            service: "krone_engine".to_string(),
        };

        let samples_head = vec![
            (StackTraceKey("main;parse_ast".to_string()), 400, 200), // 60% faster!
            (StackTraceKey("main;render_frame".to_string()), 2000, 201),
        ];

        store
            .ingest_profile("prof_head", ProfileMetricType::CpuTimeNanos, labels_head, &samples_head)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("Failed to ingest head"));

        let diff = store
            .compute_differential("prof_base", "prof_head")
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("Failed diff"));

        assert_eq!(diff.total_base_value, 3000);
        assert_eq!(diff.total_head_value, 2400);
        assert_eq!(diff.net_delta, -600);
        assert_eq!(diff.pct_change, -20.0);

        let ast_delta = diff.stack_deltas.get("main;parse_ast").copied().unwrap_or((0, 0, 0));
        assert_eq!(ast_delta, (1000, 400, -600));
    }
}
