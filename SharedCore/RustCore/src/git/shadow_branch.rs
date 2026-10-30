use crate::git::native_engine::NativeGitEngine;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShadowBranchInfo {
    pub shadow_ref: String,
    pub base_commit: String,
    pub latest_commit: Option<String>,
    pub task_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeReport {
    pub success: bool,
    pub applied_files: Vec<String>,
    pub failed_files: Vec<String>,
    pub shadow_ref: String,
}

pub struct ShadowBranchManager;

impl ShadowBranchManager {
    pub fn create_shadow_branch(
        repo_root: &Path,
        base_branch: &str,
        task_id: &str,
    ) -> Result<ShadowBranchInfo, String> {
        let base_commit = NativeGitEngine::get_ref_commit(repo_root, base_branch)?;
        let sanitized_task = task_id.replace(['/', '\\', ' '], "-");
        let shadow_ref = format!("refs/heads/krone-shadow/{}", sanitized_task);

        NativeGitEngine::update_ref(repo_root, &shadow_ref, &base_commit)?;

        Ok(ShadowBranchInfo {
            shadow_ref,
            base_commit,
            latest_commit: None,
            task_id: task_id.to_string(),
        })
    }

    pub fn commit_virtual_files(
        repo_root: &Path,
        shadow_ref: &str,
        files: &HashMap<String, String>,
        commit_message: &str,
    ) -> Result<String, String> {
        let parent_commit = NativeGitEngine::get_ref_commit(repo_root, shadow_ref).ok();

        let mut tree_entries = Vec::new();
        for (rel_path, content) in files {
            let blob_sha = NativeGitEngine::write_blob_object(repo_root, content.as_bytes())?;
            tree_entries.push(("100644".to_string(), blob_sha, rel_path.as_str()));
        }

        let tree_sha = NativeGitEngine::create_tree_object(repo_root, &tree_entries)?;
        let commit_sha = NativeGitEngine::create_commit_object(
            repo_root,
            &tree_sha,
            parent_commit.as_deref(),
            commit_message,
        )?;

        NativeGitEngine::update_ref(repo_root, shadow_ref, &commit_sha)?;
        Ok(commit_sha)
    }

    pub fn get_shadow_diff(
        repo_root: &Path,
        shadow_ref: &str,
        base_ref: Option<&str>,
    ) -> Result<String, String> {
        let base = base_ref.unwrap_or("HEAD");
        let range = format!("{}..{}", base, shadow_ref);
        let out = std::process::Command::new("git")
            .current_dir(repo_root)
            .args(["diff", &range])
            .output()
            .map_err(|e| format!("Failed to run git diff {}: {}", range, e))?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).to_string();
            return Err(format!("git diff error: {}", stderr));
        }

        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    }

    pub fn apply_shadow_files_to_disk(
        repo_root: &Path,
        shadow_ref: &str,
        files_to_apply: Option<Vec<String>>,
    ) -> Result<MergeReport, String> {
        let shadow_commit = NativeGitEngine::get_ref_commit(repo_root, shadow_ref)?;

        let tree_ls_out = std::process::Command::new("git")
            .current_dir(repo_root)
            .args(["ls-tree", "-r", &shadow_commit])
            .output()
            .map_err(|e| format!("Failed to read shadow tree: {}", e))?;

        if !tree_ls_out.status.success() {
            return Err("Failed to list files in shadow tree".to_string());
        }

        let ls_text = String::from_utf8_lossy(&tree_ls_out.stdout);
        let filter_set: Option<std::collections::HashSet<String>> = files_to_apply.map(|f| f.into_iter().collect());

        let mut applied_files = Vec::new();
        let mut failed_files = Vec::new();

        for line in ls_text.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 4 {
                let blob_sha = parts[2];
                let file_path = parts[3];

                if let Some(ref set) = filter_set {
                    if !set.contains(file_path) {
                        continue;
                    }
                }

                match NativeGitEngine::read_blob_object(repo_root, blob_sha) {
                    Ok(content) => {
                        let disk_path = repo_root.join(file_path);
                        if let Some(parent) = disk_path.parent() {
                            let _ = fs::create_dir_all(parent);
                        }
                        if let Err(_) = fs::write(&disk_path, content) {
                            failed_files.push(file_path.to_string());
                        } else {
                            applied_files.push(file_path.to_string());
                        }
                    }
                    Err(_) => {
                        failed_files.push(file_path.to_string());
                    }
                }
            }
        }

        Ok(MergeReport {
            success: failed_files.is_empty(),
            applied_files,
            failed_files,
            shadow_ref: shadow_ref.to_string(),
        })
    }

    pub fn delete_shadow_branch(repo_root: &Path, shadow_ref: &str) -> Result<(), String> {
        NativeGitEngine::delete_ref(repo_root, shadow_ref)
    }
}
