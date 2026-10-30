use crate::merkle::tree::{MerkleNode, MerkleTree, NodeKind, TreeDiff};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexerConfig {
    pub ignored_directories: HashSet<String>,
    pub ignored_extensions: HashSet<String>,
    pub max_file_size_bytes: u64,
}

impl Default for IndexerConfig {
    fn default() -> Self {
        let mut ignored_directories = HashSet::new();
        ignored_directories.insert(".git".to_string());
        ignored_directories.insert("target".to_string());
        ignored_directories.insert("node_modules".to_string());
        ignored_directories.insert(".svelte-kit".to_string());
        ignored_directories.insert(".venv".to_string());
        ignored_directories.insert("dist".to_string());
        ignored_directories.insert("build".to_string());
        ignored_directories.insert("__pycache__".to_string());
        ignored_directories.insert(".idea".to_string());
        ignored_directories.insert(".vscode".to_string());

        let mut ignored_extensions = HashSet::new();
        ignored_extensions.insert("tmp".to_string());
        ignored_extensions.insert("log".to_string());
        ignored_extensions.insert("lock".to_string());

        Self {
            ignored_directories,
            ignored_extensions,
            max_file_size_bytes: 100 * 1024 * 1024, // 100MB limit
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub root_hash: String,
    pub file_count: usize,
    pub dir_count: usize,
    pub total_size_bytes: u64,
    pub duration_ms: u64,
}

#[derive(Clone)]
pub struct WorkspaceMerkleIndexer {
    root_path: PathBuf,
    config: IndexerConfig,
    active_tree: Arc<RwLock<Option<MerkleTree>>>,
}

impl WorkspaceMerkleIndexer {
    pub fn new(root_path: PathBuf, config: Option<IndexerConfig>) -> Self {
        Self {
            root_path,
            config: config.unwrap_or_default(),
            active_tree: Arc::new(RwLock::new(None)),
        }
    }

    pub fn current_tree(&self) -> Option<MerkleTree> {
        self.active_tree.read().clone()
    }

    pub fn current_root_hash(&self) -> Option<String> {
        self.active_tree.read().as_ref().map(|t| t.root.hash.clone())
    }

    pub fn full_index(&self) -> Result<(MerkleTree, IndexStats), String> {
        let start_time = SystemTime::now();

        if !self.root_path.exists() {
            return Err(format!("Workspace root does not exist: {:?}", self.root_path));
        }

        let mut additional_ignores = self.parse_gitignore();
        for dir in &self.config.ignored_directories {
            additional_ignores.insert(dir.clone());
        }

        let root_node = self.index_directory_recursive(&self.root_path, "", &additional_ignores)?;
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let tree = MerkleTree::new(root_node, timestamp_ms);
        let duration_ms = start_time
            .elapsed()
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let stats = IndexStats {
            root_hash: tree.root.hash.clone(),
            file_count: tree.total_files,
            dir_count: tree.total_directories,
            total_size_bytes: tree.total_size_bytes,
            duration_ms,
        };

        {
            let mut write_guard = self.active_tree.write();
            *write_guard = Some(tree.clone());
        }

        self.persist_cache(&tree);

        Ok((tree, stats))
    }

    pub fn incremental_update(&self, touched_relative_paths: &[String]) -> Result<TreeDiff, String> {
        let previous_tree = match self.current_tree() {
            Some(t) => t,
            None => return self.full_index().map(|(t, _)| TreeDiff {
                root_changed: true,
                old_root_hash: String::new(),
                new_root_hash: t.root.hash,
                entries: Vec::new(),
            }),
        };

        let mut updated_root = previous_tree.root.clone();

        for rel_path_str in touched_relative_paths {
            let normalized = rel_path_str.replace('\\', "/");
            let trimmed = normalized.trim_matches('/');
            let full_path = self.root_path.join(trimmed);

            if full_path.exists() && full_path.is_file() {
                if let Ok(metadata) = fs::metadata(&full_path) {
                    if metadata.len() <= self.config.max_file_size_bytes {
                        let hash = Self::compute_file_sha256(&full_path).unwrap_or_default();
                        let modified_ms = metadata
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0);

                        let file_node = MerkleNode::new_file(
                            full_path.file_name().unwrap_or_default().to_string_lossy().to_string(),
                            trimmed.to_string(),
                            hash,
                            metadata.len(),
                            modified_ms,
                        );

                        Self::insert_or_update_path(&mut updated_root, trimmed, file_node);
                    }
                }
            } else if !full_path.exists() {
                Self::remove_path(&mut updated_root, trimmed);
            }
        }

        updated_root.recompute_hash();

        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let new_tree = MerkleTree::new(updated_root, timestamp_ms);
        let diff = previous_tree.diff(&new_tree);

        {
            let mut write_guard = self.active_tree.write();
            *write_guard = Some(new_tree.clone());
        }

        self.persist_cache(&new_tree);

        Ok(diff)
    }

    fn insert_or_update_path(root: &mut MerkleNode, relative_path: &str, node: MerkleNode) {
        let segments: Vec<&str> = relative_path.split('/').collect();
        if segments.is_empty() {
            return;
        }

        let mut current = root;
        for i in 0..segments.len() - 1 {
            let segment = segments[i];
            let next_path = segments[0..=i].join("/");

            current = current.children.entry(segment.to_string()).or_insert_with(|| {
                MerkleNode::new_directory(segment.to_string(), next_path, BTreeMap::new(), 0)
            });
        }

        let file_name = segments[segments.len() - 1];
        current.children.insert(file_name.to_string(), node);
    }

    fn remove_path(root: &mut MerkleNode, relative_path: &str) {
        let segments: Vec<&str> = relative_path.split('/').collect();
        if segments.is_empty() {
            return;
        }

        Self::remove_path_recursive(root, &segments, 0);
    }

    fn remove_path_recursive(current: &mut MerkleNode, segments: &[&str], depth: usize) -> bool {
        if depth >= segments.len() {
            return false;
        }

        let segment = segments[depth];
        if depth == segments.len() - 1 {
            current.children.remove(segment);
            return current.children.is_empty();
        }

        if let Some(child) = current.children.get_mut(segment) {
            let should_prune = Self::remove_path_recursive(child, segments, depth + 1);
            if should_prune {
                current.children.remove(segment);
            }
        }

        current.children.is_empty()
    }

    fn index_directory_recursive(
        &self,
        current_dir: &Path,
        rel_prefix: &str,
        ignores: &HashSet<String>,
    ) -> Result<MerkleNode, String> {
        let entries = fs::read_dir(current_dir)
            .map_err(|e| format!("Failed to read dir {:?}: {}", current_dir, e))?;

        let mut children = BTreeMap::new();
        let dir_name = if rel_prefix.is_empty() {
            "root".to_string()
        } else {
            current_dir
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "dir".to_string())
        };

        let dir_metadata = fs::metadata(current_dir).ok();
        let dir_modified_ms = dir_metadata
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        for entry in entries.flatten() {
            let file_name = entry.file_name().to_string_lossy().to_string();

            if ignores.contains(&file_name) || file_name.starts_with('.') && file_name != ".gitignore" {
                continue;
            }

            let entry_path = entry.path();
            let child_rel_path = if rel_prefix.is_empty() {
                file_name.clone()
            } else {
                format!("{}/{}", rel_prefix, file_name)
            };

            if let Ok(file_type) = entry.file_type() {
                if file_type.is_dir() {
                    let child_node = self.index_directory_recursive(&entry_path, &child_rel_path, ignores)?;
                    children.insert(file_name, child_node);
                } else if file_type.is_file() {
                    if let Some(ext) = entry_path.extension().and_then(|e| e.to_str()) {
                        if self.config.ignored_extensions.contains(ext) {
                            continue;
                        }
                    }

                    if let Ok(metadata) = entry.metadata() {
                        let size = metadata.len();
                        if size > self.config.max_file_size_bytes {
                            continue;
                        }

                        let modified_ms = metadata
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0);

                        let hash = Self::compute_file_sha256(&entry_path).unwrap_or_default();
                        let file_node = MerkleNode::new_file(
                            file_name.clone(),
                            child_rel_path,
                            hash,
                            size,
                            modified_ms,
                        );

                        children.insert(file_name, file_node);
                    }
                }
            }
        }

        Ok(MerkleNode::new_directory(
            dir_name,
            rel_prefix.to_string(),
            children,
            dir_modified_ms,
        ))
    }

    pub fn compute_file_sha256(path: &Path) -> Result<String, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open file {:?}: {}", path, e))?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 64 * 1024];

        loop {
            let bytes_read = reader
                .read(&mut buffer)
                .map_err(|e| format!("Failed to read {:?}: {}", path, e))?;
            if bytes_read == 0 {
                break;
            }
            hasher.update(&buffer[..bytes_read]);
        }

        Ok(hex::encode(hasher.finalize()))
    }

    fn parse_gitignore(&self) -> HashSet<String> {
        let mut ignores = HashSet::new();
        let gitignore_path = self.root_path.join(".gitignore");
        if gitignore_path.exists() {
            if let Ok(content) = fs::read_to_string(&gitignore_path) {
                for line in content.lines() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() && !trimmed.starts_with('#') {
                        let clean = trimmed.trim_start_matches('/').trim_end_matches('/');
                        if !clean.contains('/') && !clean.contains('*') {
                            ignores.insert(clean.to_string());
                        }
                    }
                }
            }
        }
        ignores
    }

    fn persist_cache(&self, tree: &MerkleTree) {
        let cache_dir = self.root_path.join(".kroneforge");
        let _ = fs::create_dir_all(&cache_dir);
        let cache_file = cache_dir.join("merkle_cache.json");
        if let Ok(json_str) = tree.to_json() {
            let _ = fs::write(cache_file, json_str);
        }
    }
}
