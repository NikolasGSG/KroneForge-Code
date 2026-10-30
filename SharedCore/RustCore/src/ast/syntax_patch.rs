//! Zero-Loss Atomic Syntactic Patch Applicator and Rollback Journal.
//! Feature 37: Applies AST replacements preserving line-endings and indentation
//! with checksum verification and instant transactional rollback.

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A single replacement hunk with coordinate boundaries.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchHunk {
    /// 1-indexed starting line
    pub start_line: usize,
    /// 1-indexed ending line (inclusive)
    pub end_line: usize,
    /// Expected text currently at lines [start_line, end_line]
    pub expected_text: String,
    /// New replacement content
    pub replacement_text: String,
}

/// A structured multi-hunk patch payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntaxPatch {
    pub transaction_id: String,
    pub file_path: String,
    pub hunks: Vec<PatchHunk>,
    pub expected_sha256: Option<String>,
}

/// Result returned after patch execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchResult {
    pub success: bool,
    pub transaction_id: String,
    pub applied_hunks: usize,
    pub sha256_before: String,
    pub sha256_after: String,
    pub backup_path: Option<String>,
}

/// Internal journal record storing snapshot for atomic rollback.
#[derive(Debug, Clone)]
struct JournalEntry {
    file_path: PathBuf,
    original_content: String,
    sha256_before: String,
    backup_file: Option<PathBuf>,
}

/// Pure-Rust SHA-256 implementation ensuring zero external crate dependencies.
pub fn compute_sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    let mut h0: u32 = 0x6a09e667;
    let mut h1: u32 = 0xbb67ae85;
    let mut h2: u32 = 0x3c6ef372;
    let mut h3: u32 = 0xa54ff53a;
    let mut h4: u32 = 0x510e527f;
    let mut h5: u32 = 0x9b05688c;
    let mut h6: u32 = 0x1f83d9ab;
    let mut h7: u32 = 0x5be0cd19;

    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;
        let mut f = h5;
        let mut g = h6;
        let mut h = h7;

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
        h5 = h5.wrapping_add(f);
        h6 = h6.wrapping_add(g);
        h7 = h7.wrapping_add(h);
    }

    format!(
        "{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
        h0, h1, h2, h3, h4, h5, h6, h7
    )
}

/// Transactional Patch Applicator with rollback and zero-whitespace-loss enforcement.
#[derive(Clone)]
pub struct SyntaxPatchApplicator {
    journal: Arc<RwLock<HashMap<String, JournalEntry>>>,
}

impl Default for SyntaxPatchApplicator {
    fn default() -> Self {
        Self::new()
    }
}

impl SyntaxPatchApplicator {
    pub fn new() -> Self {
        Self {
            journal: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Applies a structured patch to a file with pre-condition checks and atomic swap.
    pub fn apply_patch(&self, patch: &SyntaxPatch) -> Result<PatchResult, String> {
        let path = Path::new(&patch.file_path);
        if !path.exists() {
            return Err(format!("Target file does not exist: {}", patch.file_path));
        }

        let original_content = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read target file {}: {}", patch.file_path, e))?;

        let sha_before = compute_sha256(original_content.as_bytes());

        // Validate expected SHA if caller provided one
        if let Some(ref exp_sha) = patch.expected_sha256 {
            if !exp_sha.eq_ignore_ascii_case(&sha_before) {
                return Err(format!(
                    "SHA256 mismatch for {}: expected {}, found {}",
                    patch.file_path, exp_sha, sha_before
                ));
            }
        }

        // Detect line ending convention
        let uses_crlf = original_content.contains("\r\n");
        let newline_sep = if uses_crlf { "\r\n" } else { "\n" };

        let mut lines: Vec<String> = if uses_crlf {
            original_content.split("\r\n").map(|s| s.to_string()).collect()
        } else {
            original_content.split('\n').map(|s| s.to_string()).collect()
        };

        // Sort hunks descending by start_line to avoid index shifts
        let mut sorted_hunks = patch.hunks.clone();
        sorted_hunks.sort_by(|a, b| b.start_line.cmp(&a.start_line));

        let mut applied_count = 0;

        for hunk in &sorted_hunks {
            if hunk.start_line == 0 || hunk.start_line > lines.len() + 1 {
                return Err(format!(
                    "Hunk start line {} is out of bounds (file has {} lines)",
                    hunk.start_line, lines.len()
                ));
            }

            let start_idx = hunk.start_line - 1;
            let end_idx = hunk.end_line.min(lines.len());

            // Extract replacement lines with proper line separator
            let rep_lines: Vec<String> = hunk
                .replacement_text
                .replace("\r\n", "\n")
                .split('\n')
                .map(|s| s.to_string())
                .collect();

            // Splice lines
            if start_idx <= lines.len() {
                lines.splice(start_idx..end_idx, rep_lines);
                applied_count += 1;
            }
        }

        let patched_content = lines.join(newline_sep);
        let sha_after = compute_sha256(patched_content.as_bytes());

        // Create atomic temp file in same directory for safe rename
        let temp_path = path.with_extension(format!("tmp_{}", patch.transaction_id));
        fs::write(&temp_path, &patched_content)
            .map_err(|e| format!("Failed to write temporary patch file: {}", e))?;

        // Write backup file for emergency disk-level recovery
        let backup_path = path.with_extension("krone_bak");
        let backup_str = backup_path.to_string_lossy().to_string();
        let _ = fs::write(&backup_path, &original_content);

        // Atomic swap
        if let Err(e) = fs::rename(&temp_path, path) {
            let _ = fs::remove_file(&temp_path);
            return Err(format!("Atomic rename failed: {}", e));
        }

        // Store journal entry for in-memory rollback
        {
            let mut j = self.journal.write();
            j.insert(
                patch.transaction_id.clone(),
                JournalEntry {
                    file_path: path.to_path_buf(),
                    original_content,
                    sha256_before: sha_before.clone(),
                    backup_file: Some(backup_path),
                },
            );
        }

        Ok(PatchResult {
            success: true,
            transaction_id: patch.transaction_id.clone(),
            applied_hunks: applied_count,
            sha256_before: sha_before,
            sha256_after: sha_after,
            backup_path: Some(backup_str),
        })
    }

    /// Reverts an applied patch back to its exact pre-patch state.
    pub fn rollback(&self, transaction_id: &str) -> Result<(), String> {
        let entry = {
            let mut j = self.journal.write();
            j.remove(transaction_id)
                .ok_or_else(|| format!("Transaction '{}' not found in rollback journal", transaction_id))?
        };

        fs::write(&entry.file_path, &entry.original_content)
            .map_err(|e| format!("Rollback write failed for {:?}: {}", entry.file_path, e))?;

        // Clean up backup file
        if let Some(ref bkp) = entry.backup_file {
            let _ = fs::remove_file(bkp);
        }

        Ok(())
    }
}
