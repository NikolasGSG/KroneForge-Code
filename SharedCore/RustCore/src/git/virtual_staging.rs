use crate::git::hunk_parser::{HunkParser, ParsedHunk};
use crate::git::shadow_branch::ShadowBranchManager;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum VirtualFileStatus {
    Unmodified,
    FullyStaged,
    PartiallyStaged,
    RolledBack,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualFileEntry {
    pub relative_path: String,
    pub original_content: String,
    pub virtual_content: String,
    pub original_sha256: String,
    pub virtual_sha256: String,
    pub hunks: Vec<ParsedHunk>,
    pub accepted_hunk_ids: HashSet<String>,
    pub status: VirtualFileStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualStagingSummary {
    pub total_files: usize,
    pub fully_staged_count: usize,
    pub partially_staged_count: usize,
    pub total_hunks: usize,
    pub accepted_hunks: usize,
    pub files: Vec<VirtualFileEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApplyResult {
    pub relative_path: String,
    pub success: bool,
    pub backup_path: Option<String>,
    pub error: Option<String>,
}

#[derive(Clone)]
pub struct VirtualStagingArea {
    workspace_root: PathBuf,
    entries: Arc<RwLock<HashMap<String, VirtualFileEntry>>>,
}

impl VirtualStagingArea {
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            workspace_root,
            entries: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    fn compute_sha256(data: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(data);
        hex::encode(hasher.finalize())
    }

    pub fn stage_file_content(
        &self,
        relative_path: &str,
        new_content: &str,
    ) -> Result<VirtualFileEntry, String> {
        let normalized = relative_path.replace('\\', "/");
        let full_path = self.workspace_root.join(&normalized);

        let original_content = if full_path.exists() {
            fs::read_to_string(&full_path)
                .map_err(|e| format!("Failed to read original file {:?}: {}", full_path, e))?
        } else {
            String::new()
        };

        let orig_sha = Self::compute_sha256(original_content.as_bytes());
        let virt_sha = Self::compute_sha256(new_content.as_bytes());

        let hunks = HunkParser::compute_myers_diff(&normalized, &original_content, new_content);
        let accepted_hunk_ids: HashSet<String> = hunks.iter().map(|h| h.id.clone()).collect();

        let status = if orig_sha == virt_sha {
            VirtualFileStatus::Unmodified
        } else {
            VirtualFileStatus::FullyStaged
        };

        let entry = VirtualFileEntry {
            relative_path: normalized.clone(),
            original_content,
            virtual_content: new_content.to_string(),
            original_sha256: orig_sha,
            virtual_sha256: virt_sha,
            hunks,
            accepted_hunk_ids,
            status,
        };

        {
            let mut write_guard = self.entries.write();
            write_guard.insert(normalized, entry.clone());
        }

        Ok(entry)
    }

    pub fn toggle_hunk_acceptance(
        &self,
        relative_path: &str,
        hunk_id: &str,
        accepted: bool,
    ) -> Result<VirtualFileEntry, String> {
        let normalized = relative_path.replace('\\', "/");
        let mut write_guard = self.entries.write();
        let entry = write_guard
            .get_mut(&normalized)
            .ok_or_else(|| format!("File '{}' is not currently staged", normalized))?;

        if accepted {
            entry.accepted_hunk_ids.insert(hunk_id.to_string());
        } else {
            entry.accepted_hunk_ids.remove(hunk_id);
        }

        for h in &mut entry.hunks {
            if h.id == hunk_id {
                h.is_staged = accepted;
            }
        }

        // Recalculate virtual content based on accepted hunks
        let reconstructed = HunkParser::apply_selected_hunks(
            &entry.original_content,
            &entry.hunks,
            &entry.accepted_hunk_ids,
        )?;

        entry.virtual_content = reconstructed;
        entry.virtual_sha256 = Self::compute_sha256(entry.virtual_content.as_bytes());

        let total_hunks = entry.hunks.len();
        let accepted_count = entry.accepted_hunk_ids.len();

        entry.status = if accepted_count == total_hunks {
            VirtualFileStatus::FullyStaged
        } else if accepted_count == 0 {
            VirtualFileStatus::Unmodified
        } else {
            VirtualFileStatus::PartiallyStaged
        };

        Ok(entry.clone())
    }

    pub fn get_file_entry(&self, relative_path: &str) -> Option<VirtualFileEntry> {
        let normalized = relative_path.replace('\\', "/");
        self.entries.read().get(&normalized).cloned()
    }

    pub fn get_summary(&self) -> VirtualStagingSummary {
        let read_guard = self.entries.read();
        let mut fully_staged_count = 0;
        let mut partially_staged_count = 0;
        let mut total_hunks = 0;
        let mut accepted_hunks = 0;
        let mut files = Vec::new();

        for entry in read_guard.values() {
            match entry.status {
                VirtualFileStatus::FullyStaged => fully_staged_count += 1,
                VirtualFileStatus::PartiallyStaged => partially_staged_count += 1,
                _ => {}
            }
            total_hunks += entry.hunks.len();
            accepted_hunks += entry.accepted_hunk_ids.len();
            files.push(entry.clone());
        }

        VirtualStagingSummary {
            total_files: files.len(),
            fully_staged_count,
            partially_staged_count,
            total_hunks,
            accepted_hunks,
            files,
        }
    }

    pub fn rollback_file(&self, relative_path: &str) -> Result<(), String> {
        let normalized = relative_path.replace('\\', "/");
        let mut write_guard = self.entries.write();
        write_guard.remove(&normalized);
        Ok(())
    }

    pub fn rollback_all(&self) {
        let mut write_guard = self.entries.write();
        write_guard.clear();
    }

    pub fn apply_to_disk(&self, relative_path: &str, create_backup: bool) -> ApplyResult {
        let normalized = relative_path.replace('\\', "/");
        let entry_opt = self.get_file_entry(&normalized);

        let entry = match entry_opt {
            Some(e) => e,
            None => {
                return ApplyResult {
                    relative_path: normalized,
                    success: false,
                    backup_path: None,
                    error: Some("File is not staged".to_string()),
                }
            }
        };

        let full_path = self.workspace_root.join(&normalized);
        if let Some(parent) = full_path.parent() {
            let _ = fs::create_dir_all(parent);
        }

        let mut backup_str = None;
        if create_backup && full_path.exists() {
            let backup_path = full_path.with_extension("krone_bak");
            if let Ok(_) = fs::copy(&full_path, &backup_path) {
                backup_str = Some(backup_path.to_string_lossy().to_string());
            }
        }

        match fs::write(&full_path, &entry.virtual_content) {
            Ok(_) => {
                self.rollback_file(&normalized).ok();
                ApplyResult {
                    relative_path: normalized,
                    success: true,
                    backup_path: backup_str,
                    error: None,
                }
            }
            Err(e) => ApplyResult {
                relative_path: normalized,
                success: false,
                backup_path: backup_str,
                error: Some(format!("Failed to write file to disk: {}", e)),
            },
        }
    }

    pub fn apply_all_to_disk(&self, create_backup: bool) -> Vec<ApplyResult> {
        let paths: Vec<String> = self.entries.read().keys().cloned().collect();
        let mut results = Vec::new();
        for path in paths {
            results.push(self.apply_to_disk(&path, create_backup));
        }
        results
    }

    pub fn commit_to_shadow_branch(
        &self,
        base_branch: &str,
        task_id: &str,
        commit_message: &str,
    ) -> Result<String, String> {
        let branch_info = ShadowBranchManager::create_shadow_branch(&self.workspace_root, base_branch, task_id)?;
        let files_map: HashMap<String, String> = self
            .entries
            .read()
            .iter()
            .map(|(p, entry)| (p.clone(), entry.virtual_content.clone()))
            .collect();

        ShadowBranchManager::commit_virtual_files(
            &self.workspace_root,
            &branch_info.shadow_ref,
            &files_map,
            commit_message,
        )
    }
}
