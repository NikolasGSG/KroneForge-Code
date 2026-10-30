use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeKind {
    File,
    Directory,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MerkleNode {
    pub name: String,
    pub relative_path: String,
    pub hash: String,
    pub size_bytes: u64,
    pub modified_timestamp_ms: u64,
    pub kind: NodeKind,
    pub children: BTreeMap<String, MerkleNode>,
}

impl MerkleNode {
    pub fn new_file(
        name: String,
        relative_path: String,
        hash: String,
        size_bytes: u64,
        modified_timestamp_ms: u64,
    ) -> Self {
        Self {
            name,
            relative_path,
            hash,
            size_bytes,
            modified_timestamp_ms,
            kind: NodeKind::File,
            children: BTreeMap::new(),
        }
    }

    pub fn new_directory(
        name: String,
        relative_path: String,
        children: BTreeMap<String, MerkleNode>,
        modified_timestamp_ms: u64,
    ) -> Self {
        let (hash, size_bytes) = Self::compute_directory_hash_and_size(&children);
        Self {
            name,
            relative_path,
            hash,
            size_bytes,
            modified_timestamp_ms,
            kind: NodeKind::Directory,
            children,
        }
    }

    pub fn compute_directory_hash_and_size(children: &BTreeMap<String, MerkleNode>) -> (String, u64) {
        if children.is_empty() {
            let mut hasher = Sha256::new();
            hasher.update(b"empty_directory");
            return (hex::encode(hasher.finalize()), 0);
        }

        let mut hasher = Sha256::new();
        let mut total_size: u64 = 0;

        for (child_name, child_node) in children {
            hasher.update(child_name.as_bytes());
            hasher.update(b":");
            hasher.update(child_node.hash.as_bytes());
            hasher.update(b":");
            hasher.update(&child_node.size_bytes.to_le_bytes());
            hasher.update(b";");
            total_size = total_size.saturating_add(child_node.size_bytes);
        }

        (hex::encode(hasher.finalize()), total_size)
    }

    pub fn recompute_hash(&mut self) {
        if self.kind == NodeKind::Directory {
            for child in self.children.values_mut() {
                child.recompute_hash();
            }
            let (hash, size_bytes) = Self::compute_directory_hash_and_size(&self.children);
            self.hash = hash;
            self.size_bytes = size_bytes;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffKind {
    Added,
    Modified,
    Deleted,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiffEntry {
    pub relative_path: String,
    pub kind: DiffKind,
    pub old_hash: Option<String>,
    pub new_hash: Option<String>,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TreeDiff {
    pub root_changed: bool,
    pub old_root_hash: String,
    pub new_root_hash: String,
    pub entries: Vec<DiffEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MerkleTree {
    pub root: MerkleNode,
    pub total_files: usize,
    pub total_directories: usize,
    pub total_size_bytes: u64,
    pub generation_timestamp_ms: u64,
}

impl MerkleTree {
    pub fn new(root: MerkleNode, timestamp_ms: u64) -> Self {
        let mut total_files = 0;
        let mut total_directories = 0;
        let mut total_size_bytes = 0;

        Self::count_stats(&root, &mut total_files, &mut total_directories, &mut total_size_bytes);

        Self {
            root,
            total_files,
            total_directories,
            total_size_bytes,
            generation_timestamp_ms: timestamp_ms,
        }
    }

    fn count_stats(node: &MerkleNode, files: &mut usize, dirs: &mut usize, total_bytes: &mut u64) {
        match node.kind {
            NodeKind::File => {
                *files += 1;
                *total_bytes = total_bytes.saturating_add(node.size_bytes);
            }
            NodeKind::Directory => {
                *dirs += 1;
                for child in node.children.values() {
                    Self::count_stats(child, files, dirs, total_bytes);
                }
            }
        }
    }

    pub fn root_hash(&self) -> &str {
        &self.root.hash
    }

    pub fn find_node(&self, relative_path: &Path) -> Option<&MerkleNode> {
        let normalized = relative_path.to_string_lossy().replace('\\', "/");
        let trimmed = normalized.trim_matches('/');
        if trimmed.is_empty() || trimmed == "." {
            return Some(&self.root);
        }

        let components: Vec<&str> = trimmed.split('/').collect();
        let mut current = &self.root;

        for component in components {
            if let Some(next) = current.children.get(component) {
                current = next;
            } else {
                return None;
            }
        }

        Some(current)
    }

    pub fn diff(&self, other: &MerkleTree) -> TreeDiff {
        let mut entries = Vec::new();

        if self.root.hash == other.root.hash {
            return TreeDiff {
                root_changed: false,
                old_root_hash: self.root.hash.clone(),
                new_root_hash: other.root.hash.clone(),
                entries,
            };
        }

        Self::diff_nodes(&self.root, &other.root, &mut entries);

        TreeDiff {
            root_changed: true,
            old_root_hash: self.root.hash.clone(),
            new_root_hash: other.root.hash.clone(),
            entries,
        }
    }

    fn diff_nodes(old_node: &MerkleNode, new_node: &MerkleNode, entries: &mut Vec<DiffEntry>) {
        if old_node.hash == new_node.hash {
            return;
        }

        if old_node.kind == NodeKind::File && new_node.kind == NodeKind::File {
            entries.push(DiffEntry {
                relative_path: new_node.relative_path.clone(),
                kind: DiffKind::Modified,
                old_hash: Some(old_node.hash.clone()),
                new_hash: Some(new_node.hash.clone()),
                size_bytes: new_node.size_bytes,
            });
            return;
        }

        if old_node.kind != new_node.kind {
            entries.push(DiffEntry {
                relative_path: old_node.relative_path.clone(),
                kind: DiffKind::Deleted,
                old_hash: Some(old_node.hash.clone()),
                new_hash: None,
                size_bytes: old_node.size_bytes,
            });
            entries.push(DiffEntry {
                relative_path: new_node.relative_path.clone(),
                kind: DiffKind::Added,
                old_hash: None,
                new_hash: Some(new_node.hash.clone()),
                size_bytes: new_node.size_bytes,
            });
            return;
        }

        // Compare children directories
        let mut all_keys: std::collections::BTreeSet<&String> = old_node.children.keys().collect();
        all_keys.extend(new_node.children.keys());

        for key in all_keys {
            match (old_node.children.get(key), new_node.children.get(key)) {
                (Some(old_child), Some(new_child)) => {
                    Self::diff_nodes(old_child, new_child, entries);
                }
                (None, Some(new_child)) => {
                    Self::collect_added(new_child, entries);
                }
                (Some(old_child), None) => {
                    Self::collect_deleted(old_child, entries);
                }
                (None, None) => {}
            }
        }
    }

    fn collect_added(node: &MerkleNode, entries: &mut Vec<DiffEntry>) {
        match node.kind {
            NodeKind::File => {
                entries.push(DiffEntry {
                    relative_path: node.relative_path.clone(),
                    kind: DiffKind::Added,
                    old_hash: None,
                    new_hash: Some(node.hash.clone()),
                    size_bytes: node.size_bytes,
                });
            }
            NodeKind::Directory => {
                for child in node.children.values() {
                    Self::collect_added(child, entries);
                }
            }
        }
    }

    fn collect_deleted(node: &MerkleNode, entries: &mut Vec<DiffEntry>) {
        match node.kind {
            NodeKind::File => {
                entries.push(DiffEntry {
                    relative_path: node.relative_path.clone(),
                    kind: DiffKind::Deleted,
                    old_hash: Some(node.hash.clone()),
                    new_hash: None,
                    size_bytes: node.size_bytes,
                });
            }
            NodeKind::Directory => {
                for child in node.children.values() {
                    Self::collect_deleted(child, entries);
                }
            }
        }
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_merkle_tree_diff_detection() {
        let file_a1 = MerkleNode::new_file(
            "file1.txt".to_string(),
            "dir/file1.txt".to_string(),
            "hash1111".to_string(),
            100,
            1000,
        );
        let mut children_v1 = BTreeMap::new();
        children_v1.insert("file1.txt".to_string(), file_a1);

        let root_v1 = MerkleNode::new_directory(
            "root".to_string(),
            "".to_string(),
            children_v1,
            1000,
        );
        let tree_v1 = MerkleTree::new(root_v1, 1000);

        let file_a2 = MerkleNode::new_file(
            "file1.txt".to_string(),
            "dir/file1.txt".to_string(),
            "hash2222".to_string(),
            120,
            2000,
        );
        let file_b = MerkleNode::new_file(
            "file2.txt".to_string(),
            "dir/file2.txt".to_string(),
            "hash3333".to_string(),
            50,
            2000,
        );
        let mut children_v2 = BTreeMap::new();
        children_v2.insert("file1.txt".to_string(), file_a2);
        children_v2.insert("file2.txt".to_string(), file_b);

        let root_v2 = MerkleNode::new_directory(
            "root".to_string(),
            "".to_string(),
            children_v2,
            2000,
        );
        let tree_v2 = MerkleTree::new(root_v2, 2000);

        assert_ne!(tree_v1.root_hash(), tree_v2.root_hash());

        let diff = tree_v1.diff(&tree_v2);
        assert!(diff.root_changed);
        assert_eq!(diff.entries.len(), 2);

        let mod_entry = diff.entries.iter().find(|e| e.kind == DiffKind::Modified).unwrap();
        assert_eq!(mod_entry.relative_path, "dir/file1.txt");

        let add_entry = diff.entries.iter().find(|e| e.kind == DiffKind::Added).unwrap();
        assert_eq!(add_entry.relative_path, "dir/file2.txt");
    }
}
