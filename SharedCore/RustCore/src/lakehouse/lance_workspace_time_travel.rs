//! Copy-on-Write Lance Dataset Manifest Version Controller for KroneCore.
//!
//! Enables instant atomic rollback, time-travel queries, and cross-artifact branch diffing
//! across source code, spreadsheets, documents, and slide decks.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use thiserror::Error;

/// Operational errors for workspace dataset time-travel.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum TimeTravelError {
    #[error("Manifest version {0} does not exist")]
    VersionNotFound(u64),

    #[error("Branch '{0}' does not exist")]
    BranchNotFound(String),

    #[error("Branch '{0}' already exists")]
    BranchAlreadyExists(String),

    #[error("Cannot checkout non-existent commit or empty branch")]
    InvalidCheckoutTarget,

    #[error("Time travel manifest conflict: {0}")]
    ManifestConflict(String),
}

/// Workspace artifact domain for manifest tagging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkspaceArtifactType {
    Code,
    Spreadsheet,
    Document,
    SlideDeck,
}

/// An immutable manifest commit point capturing the CoW dataset state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestCommit {
    pub version: u64,
    pub timestamp_ms: u64,
    pub parent_version: Option<u64>,
    pub branch: String,
    pub author: String,
    pub message: String,
    pub artifact_type: WorkspaceArtifactType,
    pub fragment_ids: Vec<u64>,
    pub content_sha256: String,
}

/// Differential comparison between two manifest commit versions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionDiff {
    pub base_version: u64,
    pub target_version: u64,
    pub added_fragments: Vec<u64>,
    pub removed_fragments: Vec<u64>,
    pub retained_fragments: Vec<u64>,
    pub is_identical: bool,
}

/// Controller managing Lance dataset manifest versions, branches, and diffing.
pub struct LanceWorkspaceTimeTravel {
    commits: BTreeMap<u64, ManifestCommit>,
    branches: HashMap<String, u64>,
    active_branch: String,
    current_head: u64,
    next_version: u64,
}

impl Default for LanceWorkspaceTimeTravel {
    fn default() -> Self {
        Self::new()
    }
}

impl LanceWorkspaceTimeTravel {
    /// Initializes a new workspace time-travel controller rooted at version 0 on the "main" branch.
    pub fn new() -> Self {
        let initial_commit = ManifestCommit {
            version: 0,
            timestamp_ms: 0,
            parent_version: None,
            branch: "main".to_string(),
            author: "system".to_string(),
            message: "Initial root workspace manifest".to_string(),
            artifact_type: WorkspaceArtifactType::Code,
            fragment_ids: Vec::new(),
            content_sha256: "0".repeat(64),
        };

        let mut commits = BTreeMap::new();
        commits.insert(0, initial_commit);

        let mut branches = HashMap::new();
        branches.insert("main".to_string(), 0);

        Self {
            commits,
            branches,
            active_branch: "main".to_string(),
            current_head: 0,
            next_version: 1,
        }
    }

    /// Records a new atomic manifest commit advancing the current branch.
    pub fn commit(
        &mut self,
        artifact_type: WorkspaceArtifactType,
        message: &str,
        author: &str,
        fragment_ids: Vec<u64>,
        content_sha256: &str,
    ) -> Result<u64, TimeTravelError> {
        let version = self.next_version;
        self.next_version += 1;

        let commit = ManifestCommit {
            version,
            timestamp_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
            parent_version: Some(self.current_head),
            branch: self.active_branch.clone(),
            author: author.to_string(),
            message: message.to_string(),
            artifact_type,
            fragment_ids,
            content_sha256: content_sha256.to_string(),
        };

        self.commits.insert(version, commit);
        self.branches.insert(self.active_branch.clone(), version);
        self.current_head = version;

        Ok(version)
    }

    /// Checks out a specific manifest version, rolling back the workspace view atomically.
    pub fn checkout_version(&mut self, version: u64) -> Result<&ManifestCommit, TimeTravelError> {
        if !self.commits.contains_key(&version) {
            return Err(TimeTravelError::VersionNotFound(version));
        }

        self.current_head = version;
        self.commits
            .get(&version)
            .ok_or(TimeTravelError::VersionNotFound(version))
    }

    /// Creates a new named branch pointing to the specified manifest commit version.
    pub fn create_branch(&mut self, branch_name: &str, start_version: u64) -> Result<(), TimeTravelError> {
        if self.branches.contains_key(branch_name) {
            return Err(TimeTravelError::BranchAlreadyExists(branch_name.to_string()));
        }

        if !self.commits.contains_key(&start_version) {
            return Err(TimeTravelError::VersionNotFound(start_version));
        }

        self.branches.insert(branch_name.to_string(), start_version);
        Ok(())
    }

    /// Switches the active branch and updates current head pointer.
    pub fn switch_branch(&mut self, branch_name: &str) -> Result<u64, TimeTravelError> {
        let head = self
            .branches
            .get(branch_name)
            .copied()
            .ok_or_else(|| TimeTravelError::BranchNotFound(branch_name.to_string()))?;

        self.active_branch = branch_name.to_string();
        self.current_head = head;
        Ok(head)
    }

    /// Computes structural fragment differential between two manifest versions.
    pub fn diff_versions(
        &self,
        base_version: u64,
        target_version: u64,
    ) -> Result<VersionDiff, TimeTravelError> {
        let base_commit = self
            .commits
            .get(&base_version)
            .ok_or(TimeTravelError::VersionNotFound(base_version))?;

        let target_commit = self
            .commits
            .get(&target_version)
            .ok_or(TimeTravelError::VersionNotFound(target_version))?;

        let base_set: HashSet<u64> = base_commit.fragment_ids.iter().copied().collect();
        let target_set: HashSet<u64> = target_commit.fragment_ids.iter().copied().collect();

        let mut added: Vec<u64> = target_set.difference(&base_set).copied().collect();
        let mut removed: Vec<u64> = base_set.difference(&target_set).copied().collect();
        let mut retained: Vec<u64> = target_set.intersection(&base_set).copied().collect();

        added.sort();
        removed.sort();
        retained.sort();

        let is_identical = added.is_empty() && removed.is_empty() && base_commit.content_sha256 == target_commit.content_sha256;

        Ok(VersionDiff {
            base_version,
            target_version,
            added_fragments: added,
            removed_fragments: removed,
            retained_fragments: retained,
            is_identical,
        })
    }

    /// Returns the history of manifest commits along the current lineage up to limit.
    pub fn history(&self, limit: usize) -> Vec<ManifestCommit> {
        let mut result = Vec::new();
        let mut curr = Some(self.current_head);

        while let Some(v) = curr {
            if let Some(commit) = self.commits.get(&v) {
                result.push(commit.clone());
                if result.len() >= limit {
                    break;
                }
                curr = commit.parent_version;
            } else {
                break;
            }
        }

        result
    }

    /// Returns the currently active branch name.
    pub fn active_branch(&self) -> &str {
        &self.active_branch
    }

    /// Returns the current head version.
    pub fn current_head(&self) -> u64 {
        self.current_head
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lance_time_travel_commit_branch_diff() {
        let mut controller = LanceWorkspaceTimeTravel::new();
        assert_eq!(controller.current_head(), 0);

        // Commit 1: Add initial code fragments
        let v1 = controller
            .commit(
                WorkspaceArtifactType::Code,
                "Add AST parser and token stream",
                "developer",
                vec![101, 102],
                "a1b2c3d4",
            )
            .unwrap_or(0);
        assert_eq!(v1, 1);
        assert_eq!(controller.current_head(), 1);

        // Commit 2: Add sheet and new fragment
        let v2 = controller
            .commit(
                WorkspaceArtifactType::Spreadsheet,
                "Create revenue model sheet",
                "analyst",
                vec![101, 102, 103],
                "e5f6g7h8",
            )
            .unwrap_or(0);
        assert_eq!(v2, 2);

        // Diff v1 vs v2
        let diff = controller.diff_versions(v1, v2).unwrap_or_else(|_| VersionDiff {
            base_version: 0,
            target_version: 0,
            added_fragments: Vec::new(),
            removed_fragments: Vec::new(),
            retained_fragments: Vec::new(),
            is_identical: true,
        });

        assert_eq!(diff.added_fragments, vec![103]);
        assert_eq!(diff.removed_fragments, Vec::<u64>::new());
        assert_eq!(diff.retained_fragments, vec![101, 102]);
        assert!(!diff.is_identical);

        // Branching
        assert!(controller.create_branch("experiment", v1).is_ok());
        assert_eq!(controller.switch_branch("experiment").unwrap_or(0), v1);
        assert_eq!(controller.current_head(), v1);

        // Rollback on main
        assert_eq!(controller.switch_branch("main").unwrap_or(0), v2);
        assert!(controller.checkout_version(v1).is_ok());
        assert_eq!(controller.current_head(), v1);
    }
}
