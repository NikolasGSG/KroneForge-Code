use krone_core::merkle::{IndexStats, TreeDiff, WorkspaceMerkleIndexer};
use parking_lot::Mutex;
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tauri::{AppHandle, Emitter};

static ACTIVE_WATCHER: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);
static INDEXERS: Mutex<Option<HashMap<String, WorkspaceMerkleIndexer>>> = Mutex::new(None);

fn get_or_create_indexer(path_str: &str) -> WorkspaceMerkleIndexer {
    let mut guard = INDEXERS.lock();
    if guard.is_none() {
        *guard = Some(HashMap::new());
    }
    let map = guard.as_mut().unwrap();
    if let Some(indexer) = map.get(path_str) {
        indexer.clone()
    } else {
        let indexer = WorkspaceMerkleIndexer::new(PathBuf::from(path_str), None);
        map.insert(path_str.to_string(), indexer.clone());
        indexer
    }
}

#[tauri::command]
pub async fn merkle_index_workspace(workspace_path: String) -> Result<serde_json::Value, String> {
    let indexer = get_or_create_indexer(&workspace_path);
    let (tree, stats) = indexer.full_index()?;

    Ok(json!({
        "root_hash": stats.root_hash,
        "file_count": stats.file_count,
        "dir_count": stats.dir_count,
        "total_size_bytes": stats.total_size_bytes,
        "duration_ms": stats.duration_ms,
        "root_node": tree.root
    }))
}

#[tauri::command]
pub async fn merkle_get_diff(
    workspace_path: String,
    _cached_root_hash: Option<String>,
) -> Result<serde_json::Value, String> {
    let indexer = get_or_create_indexer(&workspace_path);
    let previous_tree = indexer.current_tree();

    let (new_tree, _) = indexer.full_index()?;

    let diff = match previous_tree {
        Some(prev) => prev.diff(&new_tree),
        None => TreeDiff {
            root_changed: true,
            old_root_hash: String::new(),
            new_root_hash: new_tree.root.hash.clone(),
            entries: Vec::new(),
        },
    };

    Ok(json!(diff))
}

#[tauri::command]
pub async fn merkle_incremental_update(
    workspace_path: String,
    touched_files: Vec<String>,
) -> Result<serde_json::Value, String> {
    let indexer = get_or_create_indexer(&workspace_path);
    let diff = indexer.incremental_update(&touched_files)?;
    Ok(json!(diff))
}

#[tauri::command]
pub async fn merkle_watch_start(app: AppHandle, workspace_path: String) -> Result<(), String> {
    // Stop any existing watcher
    merkle_watch_stop().await?;

    let indexer = get_or_create_indexer(&workspace_path);
    let is_running = Arc::new(AtomicBool::new(true));

    {
        let mut guard = ACTIVE_WATCHER.lock();
        *guard = Some(is_running.clone());
    }

    let running_flag = is_running.clone();
    let app_handle = app.clone();

    tokio::spawn(async move {
        // Initial indexing
        let mut last_hash = indexer.current_root_hash().unwrap_or_default();

        while running_flag.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(500)).await;

            if !running_flag.load(Ordering::SeqCst) {
                break;
            }

            if let Ok((tree, _stats)) = indexer.full_index() {
                if !last_hash.is_empty() && last_hash != tree.root.hash {
                    let _ = app_handle.emit(
                        "merkle-tree-changed",
                        json!({
                            "workspace_path": workspace_path,
                            "old_root_hash": last_hash,
                            "new_root_hash": tree.root.hash,
                            "total_files": tree.total_files
                        }),
                    );
                }
                last_hash = tree.root.hash;
            }
        }
    });

    Ok(())
}

#[tauri::command]
pub async fn merkle_watch_stop() -> Result<(), String> {
    let mut guard = ACTIVE_WATCHER.lock();
    if let Some(flag) = guard.take() {
        flag.store(false, Ordering::SeqCst);
    }
    Ok(())
}
