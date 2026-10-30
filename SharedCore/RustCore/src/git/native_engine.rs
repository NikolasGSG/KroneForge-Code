use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::{Command, Stdio};
use std::io::Write;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitFileStatus {
    pub path: String,
    pub index_status: char,
    pub worktree_status: char,
    pub is_staged: bool,
    pub is_modified: bool,
    pub is_untracked: bool,
    pub is_deleted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitStatusSummary {
    pub is_clean: bool,
    pub current_branch: String,
    pub head_commit: Option<String>,
    pub files: Vec<GitFileStatus>,
    pub total_staged: usize,
    pub total_unstaged: usize,
    pub total_untracked: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitBranchInfo {
    pub name: String,
    pub is_current: bool,
    pub commit_hash: String,
}

pub struct NativeGitEngine;

impl NativeGitEngine {
    fn run_git_cmd(repo_root: &Path, args: &[&str]) -> Result<String, String> {
        let output = Command::new("git")
            .current_dir(repo_root)
            .args(args)
            .output()
            .map_err(|e| format!("Failed to spawn git with args {:?}: {}", args, e))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(format!("git {:?} failed: {}", args, stderr));
        }

        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    }

    fn run_git_cmd_stdin(repo_root: &Path, args: &[&str], input: &[u8]) -> Result<String, String> {
        let mut child = Command::new("git")
            .current_dir(repo_root)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn git {:?}: {}", args, e))?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(input)
                .map_err(|e| format!("Failed to write to git stdin: {}", e))?;
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("Failed to wait for git {:?}: {}", args, e))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(format!("git {:?} failed: {}", args, stderr));
        }

        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    }

    pub fn is_git_repo(repo_root: &Path) -> bool {
        Command::new("git")
            .current_dir(repo_root)
            .args(["rev-parse", "--is-inside-work-tree"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    pub fn get_current_branch(repo_root: &Path) -> Result<String, String> {
        let out = Self::run_git_cmd(repo_root, &["rev-parse", "--abbrev-ref", "HEAD"])?;
        Ok(out.trim().to_string())
    }

    pub fn get_head_commit(repo_root: &Path) -> Result<String, String> {
        let out = Self::run_git_cmd(repo_root, &["rev-parse", "HEAD"])?;
        Ok(out.trim().to_string())
    }

    pub fn get_status(repo_root: &Path) -> Result<GitStatusSummary, String> {
        let current_branch = Self::get_current_branch(repo_root).unwrap_or_else(|_| "HEAD".to_string());
        let head_commit = Self::get_head_commit(repo_root).ok();

        let raw_status = Self::run_git_cmd(repo_root, &["status", "--porcelain=v1", "-uall"])?;
        let mut files = Vec::new();
        let mut total_staged = 0;
        let mut total_unstaged = 0;
        let mut total_untracked = 0;

        for line in raw_status.lines() {
            if line.len() < 3 {
                continue;
            }

            let index_status = line.chars().next().unwrap_or(' ');
            let worktree_status = line.chars().nth(1).unwrap_or(' ');
            let file_path = line[3..].trim().to_string();

            let is_staged = index_status != ' ' && index_status != '?';
            let is_untracked = index_status == '?' && worktree_status == '?';
            let is_modified = worktree_status == 'M' || index_status == 'M';
            let is_deleted = worktree_status == 'D' || index_status == 'D';

            if is_staged {
                total_staged += 1;
            }
            if worktree_status != ' ' && !is_untracked {
                total_unstaged += 1;
            }
            if is_untracked {
                total_untracked += 1;
            }

            files.push(GitFileStatus {
                path: file_path,
                index_status,
                worktree_status,
                is_staged,
                is_modified,
                is_untracked,
                is_deleted,
            });
        }

        let is_clean = files.is_empty();

        Ok(GitStatusSummary {
            is_clean,
            current_branch,
            head_commit,
            files,
            total_staged,
            total_unstaged,
            total_untracked,
        })
    }

    pub fn get_diff(repo_root: &Path, file_path: Option<&str>, staged: bool) -> Result<String, String> {
        let mut args = vec!["diff"];
        if staged {
            args.push("--cached");
        }
        if let Some(path) = file_path {
            args.push("--");
            args.push(path);
        }
        Self::run_git_cmd(repo_root, &args)
    }

    pub fn get_branches(repo_root: &Path) -> Result<Vec<GitBranchInfo>, String> {
        let out = Self::run_git_cmd(repo_root, &["branch", "--format=%(refname:short)|%(HEAD)|%(objectname)"])?;
        let mut branches = Vec::new();

        for line in out.lines() {
            let parts: Vec<&str> = line.split('|').collect();
            if parts.len() >= 3 {
                branches.push(GitBranchInfo {
                    name: parts[0].trim().to_string(),
                    is_current: parts[1].trim() == "*",
                    commit_hash: parts[2].trim().to_string(),
                });
            }
        }

        Ok(branches)
    }

    pub fn write_blob_object(repo_root: &Path, content: &[u8]) -> Result<String, String> {
        let out = Self::run_git_cmd_stdin(repo_root, &["hash-object", "-w", "--stdin"], content)?;
        Ok(out.trim().to_string())
    }

    pub fn read_blob_object(repo_root: &Path, sha: &str) -> Result<String, String> {
        Self::run_git_cmd(repo_root, &["cat-file", "-p", sha])
    }

    pub fn create_tree_object(repo_root: &Path, tree_entries: &[(String, String, &str)]) -> Result<String, String> {
        // tree_entries: (mode, blob_sha, path)
        let mut input = String::new();
        for (mode, sha, path) in tree_entries {
            input.push_str(&format!("{} blob {}\t{}\n", mode, sha, path));
        }

        let out = Self::run_git_cmd_stdin(repo_root, &["mktree"], input.as_bytes())?;
        Ok(out.trim().to_string())
    }

    pub fn create_commit_object(
        repo_root: &Path,
        tree_sha: &str,
        parent_sha: Option<&str>,
        message: &str,
    ) -> Result<String, String> {
        let mut args = vec!["commit-tree", tree_sha, "-m", message];
        if let Some(parent) = parent_sha {
            args.push("-p");
            args.push(parent);
        }
        let out = Self::run_git_cmd(repo_root, &args)?;
        Ok(out.trim().to_string())
    }

    pub fn update_ref(repo_root: &Path, ref_name: &str, commit_sha: &str) -> Result<(), String> {
        Self::run_git_cmd(repo_root, &["update-ref", ref_name, commit_sha])?;
        Ok(())
    }

    pub fn delete_ref(repo_root: &Path, ref_name: &str) -> Result<(), String> {
        Self::run_git_cmd(repo_root, &["update-ref", "-d", ref_name])?;
        Ok(())
    }

    pub fn get_ref_commit(repo_root: &Path, ref_name: &str) -> Result<String, String> {
        let out = Self::run_git_cmd(repo_root, &["rev-parse", ref_name])?;
        Ok(out.trim().to_string())
    }
}
