use krone_core::git::{
    NativeGitEngine, ShadowBranchManager, VirtualStagingArea,
};
use parking_lot::Mutex;
use serde_json::json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

static STAGING_AREAS: Mutex<Option<HashMap<String, VirtualStagingArea>>> = Mutex::new(None);

fn get_or_create_staging(workspace_path: &str) -> VirtualStagingArea {
    let mut guard = STAGING_AREAS.lock();
    if guard.is_none() {
        *guard = Some(HashMap::new());
    }
    let map = guard.as_mut().unwrap();
    if let Some(staging) = map.get(workspace_path) {
        staging.clone()
    } else {
        let staging = VirtualStagingArea::new(PathBuf::from(workspace_path));
        map.insert(workspace_path.to_string(), staging.clone());
        staging
    }
}

#[tauri::command]
pub async fn git_native_get_status(workspace_path: String) -> Result<serde_json::Value, String> {
    let p = Path::new(&workspace_path);
    if !NativeGitEngine::is_git_repo(p) {
        return Err("Target directory is not a Git repository".to_string());
    }
    let status = NativeGitEngine::get_status(p)?;
    Ok(json!(status))
}

#[tauri::command]
pub async fn git_native_get_diff(
    workspace_path: String,
    file_path: Option<String>,
    staged: bool,
) -> Result<String, String> {
    let p = Path::new(&workspace_path);
    if !NativeGitEngine::is_git_repo(p) {
        return Err("Target directory is not a Git repository".to_string());
    }
    NativeGitEngine::get_diff(p, file_path.as_deref(), staged)
}

#[tauri::command]
pub async fn git_native_get_branches(workspace_path: String) -> Result<serde_json::Value, String> {
    let p = Path::new(&workspace_path);
    if !NativeGitEngine::is_git_repo(p) {
        return Err("Target directory is not a Git repository".to_string());
    }
    let branches = NativeGitEngine::get_branches(p)?;
    Ok(json!(branches))
}

#[tauri::command]
pub async fn virtual_stage_file_edit(
    workspace_path: String,
    relative_path: String,
    new_content: String,
) -> Result<serde_json::Value, String> {
    let staging = get_or_create_staging(&workspace_path);
    let entry = staging.stage_file_content(&relative_path, &new_content)?;
    Ok(json!(entry))
}

#[tauri::command]
pub async fn virtual_stage_hunk_toggle(
    workspace_path: String,
    relative_path: String,
    hunk_id: String,
    stage: bool,
) -> Result<serde_json::Value, String> {
    let staging = get_or_create_staging(&workspace_path);
    let entry = staging.toggle_hunk_acceptance(&relative_path, &hunk_id, stage)?;
    Ok(json!(entry))
}

#[tauri::command]
pub async fn virtual_get_status(workspace_path: String) -> Result<serde_json::Value, String> {
    let staging = get_or_create_staging(&workspace_path);
    let summary = staging.get_summary();
    Ok(json!(summary))
}

#[tauri::command]
pub async fn virtual_get_file_diff(
    workspace_path: String,
    relative_path: String,
) -> Result<serde_json::Value, String> {
    let staging = get_or_create_staging(&workspace_path);
    match staging.get_file_entry(&relative_path) {
        Some(entry) => Ok(json!(entry)),
        None => Err(format!("File '{}' is not staged virtually", relative_path)),
    }
}

#[tauri::command]
pub async fn virtual_apply_to_disk(
    workspace_path: String,
    relative_path: Option<String>,
    create_backup: bool,
) -> Result<serde_json::Value, String> {
    let staging = get_or_create_staging(&workspace_path);
    if let Some(ref rel) = relative_path {
        let res = staging.apply_to_disk(rel, create_backup);
        Ok(json!(res))
    } else {
        let results = staging.apply_all_to_disk(create_backup);
        Ok(json!(results))
    }
}

#[tauri::command]
pub async fn virtual_rollback(
    workspace_path: String,
    relative_path: Option<String>,
) -> Result<(), String> {
    let staging = get_or_create_staging(&workspace_path);
    if let Some(ref rel) = relative_path {
        staging.rollback_file(rel)?;
    } else {
        staging.rollback_all();
    }
    Ok(())
}

#[tauri::command]
pub async fn virtual_commit_shadow(
    workspace_path: String,
    base_branch: String,
    task_id: String,
    commit_message: String,
) -> Result<serde_json::Value, String> {
    let staging = get_or_create_staging(&workspace_path);
    let commit_sha = staging.commit_to_shadow_branch(&base_branch, &task_id, &commit_message)?;
    Ok(json!({
        "success": true,
        "commit_sha": commit_sha,
        "task_id": task_id,
        "base_branch": base_branch
    }))
}

#[tauri::command]
pub async fn shadow_branch_diff(
    workspace_path: String,
    shadow_ref: String,
    base_ref: Option<String>,
) -> Result<String, String> {
    let p = Path::new(&workspace_path);
    ShadowBranchManager::get_shadow_diff(p, &shadow_ref, base_ref.as_deref())
}
