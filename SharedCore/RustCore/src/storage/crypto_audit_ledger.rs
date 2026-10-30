//! Cryptographic Merkle-Chained Tamper-Evident Audit Ledger.
//! Feature 62: Append-only immutable ledger computing SHA-256 block hash chains
//! and Merkle roots for verification of code modifications and autonomous executions.

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A single atomic auditable event entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEvent {
    pub event_id: String,
    pub event_type: String, // "file_patch", "model_inference", "sandbox_exec", "p2p_rebalance"
    pub actor: String,
    pub target_resource: String,
    pub payload_hash: String,
    pub timestamp: u64,
}

impl AuditEvent {
    pub fn compute_hash(&self) -> String {
        let serialized = format!(
            "{}:{}:{}:{}:{}:{}",
            self.event_id, self.event_type, self.actor, self.target_resource, self.payload_hash, self.timestamp
        );
        crate::ast::syntax_patch::compute_sha256(serialized.as_bytes())
    }
}

/// Header for a block of audit events in the Merkle chain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockHeader {
    pub index: u64,
    pub timestamp: u64,
    pub previous_hash: String,
    pub merkle_root: String,
    pub event_count: u32,
}

/// A sealed block of audit events with verification hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditBlock {
    pub header: BlockHeader,
    pub events: Vec<AuditEvent>,
    pub block_hash: String,
}

impl AuditBlock {
    pub fn compute_hash(&self) -> String {
        let serialized = format!(
            "{}:{}:{}:{}:{}",
            self.header.index,
            self.header.timestamp,
            self.header.previous_hash,
            self.header.merkle_root,
            self.header.event_count
        );
        crate::ast::syntax_patch::compute_sha256(serialized.as_bytes())
    }
}

/// Pure-Rust Merkle Tree Root Calculator.
pub fn compute_merkle_root(leaf_hashes: &[String]) -> String {
    if leaf_hashes.is_empty() {
        return "0000000000000000000000000000000000000000000000000000000000000000".to_string();
    }
    if leaf_hashes.len() == 1 {
        return leaf_hashes[0].clone();
    }

    let mut current_level = leaf_hashes.to_vec();

    while current_level.len() > 1 {
        let mut next_level = Vec::new();
        for chunk in current_level.chunks(2) {
            if chunk.len() == 2 {
                let combined = format!("{}{}", chunk[0], chunk[1]);
                next_level.push(crate::ast::syntax_patch::compute_sha256(combined.as_bytes()));
            } else {
                // Odd number of elements: duplicate last hash
                let combined = format!("{}{}", chunk[0], chunk[0]);
                next_level.push(crate::ast::syntax_patch::compute_sha256(combined.as_bytes()));
            }
        }
        current_level = next_level;
    }

    current_level[0].clone()
}

/// Thread-safe Cryptographic Audit Ledger manager.
#[derive(Clone)]
pub struct CryptoAuditLedger {
    storage_file: Option<PathBuf>,
    chain: Arc<RwLock<Vec<AuditBlock>>>,
    pending_events: Arc<RwLock<Vec<AuditEvent>>>,
}

impl CryptoAuditLedger {
    pub fn new(storage_file: Option<PathBuf>) -> Self {
        let mut ledger = Self {
            storage_file,
            chain: Arc::new(RwLock::new(Vec::new())),
            pending_events: Arc::new(RwLock::new(Vec::new())),
        };

        // Create genesis block if chain is empty
        ledger.init_genesis_block();
        ledger
    }

    fn init_genesis_block(&mut self) {
        let mut chain_lock = self.chain.write();
        if chain_lock.is_empty() {
            let genesis_header = BlockHeader {
                index: 0,
                timestamp: 1700000000,
                previous_hash: "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
                merkle_root: "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
                event_count: 0,
            };
            let mut block = AuditBlock {
                header: genesis_header,
                events: Vec::new(),
                block_hash: String::new(),
            };
            block.block_hash = block.compute_hash();
            chain_lock.push(block);
        }
    }

    /// Appends an event to the pending batch.
    pub fn record_event(&self, event: AuditEvent) {
        let mut pending = self.pending_events.write();
        pending.push(event);
    }

    /// Seals pending events into a new block, appending it to the cryptographic chain.
    pub fn seal_block(&self) -> Result<AuditBlock, String> {
        let mut pending = self.pending_events.write();
        if pending.is_empty() {
            return Err("No pending events to seal".to_string());
        }

        let events = std::mem::take(&mut *pending);
        let leaf_hashes: Vec<String> = events.iter().map(|e| e.compute_hash()).collect();
        let merkle_root = compute_merkle_root(&leaf_hashes);

        let mut chain_lock = self.chain.write();
        let last_block = chain_lock.last().ok_or_else(|| "Missing genesis block".to_string())?;

        let new_header = BlockHeader {
            index: last_block.header.index + 1,
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            previous_hash: last_block.block_hash.clone(),
            merkle_root,
            event_count: events.len() as u32,
        };

        let mut new_block = AuditBlock {
            header: new_header,
            events,
            block_hash: String::new(),
        };
        new_block.block_hash = new_block.compute_hash();

        // Persist to disk if configured
        if let Some(ref path) = self.storage_file {
            if let Ok(serialized) = serde_json::to_string(&new_block) {
                if let Some(parent) = path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
                    let _ = writeln!(file, "{}", serialized);
                }
            }
        }

        chain_lock.push(new_block.clone());
        Ok(new_block)
    }

    /// Verifies the cryptographic integrity of the entire chain from genesis to tip.
    pub fn verify_integrity(&self) -> Result<bool, String> {
        let chain_lock = self.chain.read();
        if chain_lock.is_empty() {
            return Err("Chain is empty".to_string());
        }

        for (i, block) in chain_lock.iter().enumerate() {
            // Verify block hash
            let computed_hash = block.compute_hash();
            if computed_hash != block.block_hash {
                return Err(format!("Block {} hash corrupted: expected {}, computed {}", i, block.block_hash, computed_hash));
            }

            // Verify previous hash link (except genesis)
            if i > 0 {
                let prev_block = &chain_lock[i - 1];
                if block.header.previous_hash != prev_block.block_hash {
                    return Err(format!("Block {} previous hash link broken", i));
                }
            }

            // Verify Merkle root if block contains events
            if !block.events.is_empty() {
                let leaf_hashes: Vec<String> = block.events.iter().map(|e| e.compute_hash()).collect();
                let computed_root = compute_merkle_root(&leaf_hashes);
                if computed_root != block.header.merkle_root {
                    return Err(format!("Block {} Merkle root mismatch", i));
                }
            }
        }

        Ok(true)
    }
}
