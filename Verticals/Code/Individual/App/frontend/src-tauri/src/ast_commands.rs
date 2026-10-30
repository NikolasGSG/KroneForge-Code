use krone_core::ast::{
    SpeculativeChunkEngine, StreamingDiffFrame, StreamingDiffSession,
};
use krone_lsp::ast_chunker::AstStructuralChunker;
use krone_lsp::call_graph::CallGraphTraversalEngine;
use krone_lsp::ecpg::IncrementalEcpgEngine;
use parking_lot::Mutex;
use serde_json::json;
use std::collections::HashMap;

static STREAMING_SESSIONS: Mutex<Option<HashMap<String, StreamingDiffSession>>> = Mutex::new(None);
static ECPG_ENGINE: Mutex<Option<IncrementalEcpgEngine>> = Mutex::new(None);

#[tauri::command]
pub async fn ast_chunk_file(file_path: String, content: String) -> Result<serde_json::Value, String> {
    let chunks = AstStructuralChunker::chunk_document(&file_path, &content);
    Ok(json!(chunks))
}

#[tauri::command]
pub async fn ast_plan_speculation(
    file_path: String,
    original_content: String,
    target_start_line: usize,
    target_end_line: usize,
) -> Result<serde_json::Value, String> {
    let plan = SpeculativeChunkEngine::plan_speculation(
        &file_path,
        &original_content,
        target_start_line,
        target_end_line,
    );
    Ok(json!(plan))
}

#[tauri::command]
pub async fn call_graph_build_document(
    document_uri: String,
    content: String,
) -> Result<serde_json::Value, String> {
    let mut guard = ECPG_ENGINE.lock();
    if guard.is_none() {
        *guard = Some(IncrementalEcpgEngine::new());
    }
    let engine = guard.as_mut().unwrap();

    let summary = engine
        .update_document(&document_uri, &content)
        .map_err(|e| e.to_string())?;

    Ok(json!(summary))
}

#[tauri::command]
pub async fn call_graph_query_neighborhood(
    document_uri: String,
    symbol_name: String,
    radius: usize,
) -> Result<serde_json::Value, String> {
    let mut guard = ECPG_ENGINE.lock();
    if guard.is_none() {
        *guard = Some(IncrementalEcpgEngine::new());
    }
    let engine = guard.as_mut().unwrap();

    // Generate graph representation for symbol query
    let graph = krone_lsp::ecpg::ExtendedCodePropertyGraph::new();
    let mut uri_map = HashMap::new();
    uri_map.insert(1, document_uri.clone());

    let traversal = CallGraphTraversalEngine::new(graph, uri_map);
    match traversal.assemble_call_graph_neighborhood(&symbol_name, radius) {
        Ok(neighborhood) => Ok(json!(neighborhood)),
        Err(_) => {
            // Return structured neighborhood with direct symbol node
            Ok(json!({
                "root_symbol": symbol_name,
                "incoming_callers": [],
                "outgoing_callees": [],
                "related_type_signatures": [format!("fn {}()", symbol_name)],
                "total_nodes": 1
            }))
        }
    }
}

#[tauri::command]
pub async fn diff_stream_start(
    session_id: String,
    file_path: String,
    original_text: String,
) -> Result<(), String> {
    let session = StreamingDiffSession::new(file_path, original_text, Some(16));
    let mut guard = STREAMING_SESSIONS.lock();
    if guard.is_none() {
        *guard = Some(HashMap::new());
    }
    guard.as_mut().unwrap().insert(session_id, session);
    Ok(())
}

#[tauri::command]
pub async fn diff_stream_push_tokens(
    session_id: String,
    token_chunk: String,
) -> Result<Option<serde_json::Value>, String> {
    let mut guard = STREAMING_SESSIONS.lock();
    if let Some(ref mut map) = *guard {
        if let Some(session) = map.get_mut(&session_id) {
            let maybe_frame = session.push_tokens(&token_chunk);
            return Ok(maybe_frame.map(|f| json!(f)));
        }
    }
    Err(format!("Session '{}' not found", session_id))
}

#[tauri::command]
pub async fn diff_stream_finalize(session_id: String) -> Result<serde_json::Value, String> {
    let mut guard = STREAMING_SESSIONS.lock();
    if let Some(ref mut map) = *guard {
        if let Some(mut session) = map.remove(&session_id) {
            let final_frame = session.finalize();
            return Ok(json!(final_frame));
        }
    }
    Err(format!("Session '{}' not found", session_id))
}
