use krone_core::ast::tab_to_jump::{TabToJumpCalculator, TabToJumpTarget};
use serde_json::json;

#[tauri::command]
pub async fn calculate_tab_to_jump(
    current_file: String,
    current_line: usize,
    target_file: String,
    target_line: usize,
) -> Result<serde_json::Value, String> {
    let target = TabToJumpTarget {
        current_file,
        current_line,
        target_file,
        target_line,
    };
    let result = TabToJumpCalculator::calculate(&target);
    Ok(json!(result))
}

#[tauri::command]
pub async fn compute_kept_rate_ipc(
    suggested: String,
    accepted: String,
) -> Result<serde_json::Value, String> {
    let s_clean = suggested.trim();
    let a_clean = accepted.trim();

    let total_chars = s_clean.len();
    let accepted_chars = a_clean.len();

    let char_kept_rate = if total_chars == 0 {
        1.0
    } else {
        (accepted_chars as f64 / total_chars as f64).min(1.0)
    };

    let is_fully_accepted = s_clean == a_clean;

    Ok(json!({
        "total_suggested_chars": total_chars,
        "accepted_chars": accepted_chars,
        "char_kept_rate": char_kept_rate,
        "is_fully_accepted": is_fully_accepted
    }))
}
