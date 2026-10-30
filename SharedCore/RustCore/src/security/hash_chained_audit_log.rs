//! Tamper-Evident Hash-Chained Append-Only Audit Database (audit.db).
//!
//! Cryptographically binds chronological workspace events (MCP tool calls, TEE quotes,
//! MLS epoch transitions) into an immutable, verifiable hash chain.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Operational errors for hash-chained audit log operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum AuditLogError {
    #[error("Non-monotonic sequence number: expected {expected}, actual {actual}")]
    NonMonotonicSequence { expected: u64, actual: u64 },

    #[error("Hash chain broken at index {sequence_id}: recorded prev_hash '{recorded}' != actual '{expected}'")]
    HashChainBroken {
        sequence_id: u64,
        expected: String,
        recorded: String,
    },

    #[error("Entry hash verification mismatch at sequence {sequence_id}: recorded '{recorded}' != computed '{computed}'")]
    InvalidEntryHash {
        sequence_id: u64,
        computed: String,
        recorded: String,
    },

    #[error("Audit log is empty: no records present")]
    EmptyAuditLog,
}

/// Immutable record within the tamper-evident hash-chained audit ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditLogEntry {
    pub sequence_id: u64,
    pub timestamp_ms: u64,
    pub event_type: String,
    pub actor: String,
    pub payload_json: String,
    pub prev_hash_hex: String,
    pub current_hash_hex: String,
}

/// Audit verification report summarizing ledger integrity status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditVerificationReport {
    pub total_records: u64,
    pub head_hash_hex: String,
    pub is_tamper_free: bool,
    pub verified_at_ms: u64,
}

/// Append-only hash-chained audit engine.
pub struct HashChainedAuditLog {
    entries: Vec<AuditLogEntry>,
}

impl Default for HashChainedAuditLog {
    fn default() -> Self {
        Self::new()
    }
}

impl HashChainedAuditLog {
    pub const GENESIS_HASH: &'static str =
        "0000000000000000000000000000000000000000000000000000000000000000";

    /// Initializes an empty audit log.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Appends a new event entry into the immutable ledger, binding it to the previous hash.
    pub fn append(
        &mut self,
        timestamp_ms: u64,
        event_type: impl Into<String>,
        actor: impl Into<String>,
        payload_json: impl Into<String>,
    ) -> Result<&AuditLogEntry, AuditLogError> {
        let seq = self.entries.len() as u64;
        let prev_hash = if let Some(last) = self.entries.last() {
            last.current_hash_hex.clone()
        } else {
            Self::GENESIS_HASH.to_string()
        };

        let ev_type = event_type.into();
        let act = actor.into();
        let payload = payload_json.into();

        let current_hash = Self::compute_hash(seq, timestamp_ms, &ev_type, &act, &payload, &prev_hash);

        let entry = AuditLogEntry {
            sequence_id: seq,
            timestamp_ms,
            event_type: ev_type,
            actor: act,
            payload_json: payload,
            prev_hash_hex: prev_hash,
            current_hash_hex: current_hash,
        };

        self.entries.push(entry);
        let last_idx = self.entries.len().saturating_sub(1);
        self.entries.get(last_idx).ok_or(AuditLogError::EmptyAuditLog)
    }

    /// Cryptographically computes the SHA-256 digest of an entry.
    pub fn compute_hash(
        sequence_id: u64,
        timestamp_ms: u64,
        event_type: &str,
        actor: &str,
        payload_json: &str,
        prev_hash_hex: &str,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(sequence_id.to_le_bytes());
        hasher.update(timestamp_ms.to_le_bytes());
        hasher.update(event_type.as_bytes());
        hasher.update(actor.as_bytes());
        hasher.update(payload_json.as_bytes());
        hasher.update(prev_hash_hex.as_bytes());
        hex::encode(hasher.finalize())
    }

    /// Formally verifies all links and contents of the entire hash chain from genesis to head.
    pub fn verify_integrity(&self) -> Result<AuditVerificationReport, AuditLogError> {
        if self.entries.is_empty() {
            return Err(AuditLogError::EmptyAuditLog);
        }

        let mut expected_prev = Self::GENESIS_HASH.to_string();

        for (idx, entry) in self.entries.iter().enumerate() {
            let seq = idx as u64;
            if entry.sequence_id != seq {
                return Err(AuditLogError::NonMonotonicSequence {
                    expected: seq,
                    actual: entry.sequence_id,
                });
            }

            if entry.prev_hash_hex != expected_prev {
                return Err(AuditLogError::HashChainBroken {
                    sequence_id: seq,
                    expected: expected_prev,
                    recorded: entry.prev_hash_hex.clone(),
                });
            }

            let computed = Self::compute_hash(
                entry.sequence_id,
                entry.timestamp_ms,
                &entry.event_type,
                &entry.actor,
                &entry.payload_json,
                &entry.prev_hash_hex,
            );

            if computed != entry.current_hash_hex {
                return Err(AuditLogError::InvalidEntryHash {
                    sequence_id: seq,
                    computed,
                    recorded: entry.current_hash_hex.clone(),
                });
            }

            expected_prev = entry.current_hash_hex.clone();
        }

        let head_hash = self.entries.last().map(|e| e.current_hash_hex.clone()).unwrap_or_default();

        Ok(AuditVerificationReport {
            total_records: self.entries.len() as u64,
            head_hash_hex: head_hash,
            is_tamper_free: true,
            verified_at_ms: 1_700_000_000,
        })
    }

    /// Returns all logged entries as an immutable slice.
    pub fn entries(&self) -> &[AuditLogEntry] {
        &self.entries
    }

    /// Total count of recorded events.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the log is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_chained_audit_log_append_and_verify() {
        let mut log = HashChainedAuditLog::new();

        log.append(
            1_000_000,
            "tee_attestation",
            "enclave_supervisor",
            r#"{"platform":"AmdSevSnp","status":"verified"}"#,
        )
        .unwrap_or(&AuditLogEntry {
            sequence_id: 0,
            timestamp_ms: 0,
            event_type: String::new(),
            actor: String::new(),
            payload_json: String::new(),
            prev_hash_hex: String::new(),
            current_hash_hex: String::new(),
        });

        log.append(
            1_001_000,
            "mcp_tool_execution",
            "developer_alice",
            r#"{"tool":"cargo_test","result":"passed"}"#,
        )
        .unwrap_or(&AuditLogEntry {
            sequence_id: 0,
            timestamp_ms: 0,
            event_type: String::new(),
            actor: String::new(),
            payload_json: String::new(),
            prev_hash_hex: String::new(),
            current_hash_hex: String::new(),
        });

        assert_eq!(log.len(), 2);
        let report = log.verify_integrity();
        assert!(report.is_ok());

        let rep = report.unwrap_or_else(|_| AuditVerificationReport {
            total_records: 0,
            head_hash_hex: String::new(),
            is_tamper_free: false,
            verified_at_ms: 0,
        });

        assert_eq!(rep.total_records, 2);
        assert!(rep.is_tamper_free);
    }

    #[test]
    fn test_audit_log_detects_payload_tampering() {
        let mut log = HashChainedAuditLog::new();
        log.append(1_000, "evt1", "actor1", "{}").unwrap_or(&AuditLogEntry {
            sequence_id: 0,
            timestamp_ms: 0,
            event_type: String::new(),
            actor: String::new(),
            payload_json: String::new(),
            prev_hash_hex: String::new(),
            current_hash_hex: String::new(),
        });

        // Simulate illicit post-hoc database mutation
        if let Some(entry) = log.entries.get_mut(0) {
            entry.payload_json = r#"{"tampered":true}"#.to_string();
        }

        assert!(matches!(
            log.verify_integrity(),
            Err(AuditLogError::InvalidEntryHash { .. })
        ));
    }
}
