pub mod diagnostics;
pub mod semantic_tokens;
pub mod code_actions;

use tower_lsp::jsonrpc::Result;
use tower_lsp::lsp_types::*;
use tower_lsp::{Client, LanguageServer, LspService, Server};

use std::collections::HashMap;
use std::time::Duration;
use tokio::sync::RwLock;

#[derive(Debug)]
struct Backend {
    client: Client,
    document_map: RwLock<HashMap<String, String>>,
    http_client: reqwest::Client,
}

impl Backend {
    fn new(client: Client) -> Self {
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_millis(3000))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            client,
            document_map: RwLock::new(HashMap::new()),
            http_client,
        }
    }

    fn resolve_ai_engine_port(&self) -> u16 {
        let lock_path = std::env::temp_dir().join("krone_ipc").join(".krone_ipc.lock");
        if let Ok(lock_str) = std::fs::read_to_string(&lock_path) {
            // Parse canonical JSON lockfile format
            if let Ok(json_val) = serde_json::from_str::<serde_json::Value>(&lock_str) {
                if let Some(p) = json_val.get("port").and_then(|v| v.as_u64()) {
                    return p as u16;
                }
            }
            // Fallback for raw plaintext integer
            if let Ok(p) = lock_str.trim().parse::<u16>() {
                return p;
            }
        }
        8000 // Standard AI Engine HTTP port
    }
}

#[tower_lsp::async_trait]
impl LanguageServer for Backend {
    async fn initialize(&self, _: InitializeParams) -> Result<InitializeResult> {
        Ok(InitializeResult {
            capabilities: ServerCapabilities {
                text_document_sync: Some(TextDocumentSyncCapability::Kind(
                    TextDocumentSyncKind::FULL,
                )),
                completion_provider: Some(CompletionOptions {
                    resolve_provider: Some(false),
                    trigger_characters: Some(vec![
                        ".".to_string(),
                        ":".to_string(),
                        "(".to_string(),
                        " ".to_string(),
                    ]),
                    ..Default::default()
                }),
                code_action_provider: Some(CodeActionProviderCapability::Simple(true)),
                semantic_tokens_provider: Some(
                    SemanticTokensServerCapabilities::SemanticTokensRegistrationOptions(
                        SemanticTokensRegistrationOptions {
                            text_document_registration_options: TextDocumentRegistrationOptions {
                                document_selector: None,
                            },
                            semantic_tokens_options: SemanticTokensOptions {
                                work_done_progress_options: WorkDoneProgressOptions::default(),
                                legend: semantic_tokens::SemanticTokensEngine::get_legend(),
                                range: None,
                                full: Some(SemanticTokensFullOptions::Bool(true)),
                            },
                            static_registration_options: StaticRegistrationOptions::default(),
                        },
                    ),
                ),
                ..Default::default()
            },
            ..Default::default()
        })
    }

    async fn initialized(&self, _: InitializedParams) {
        self.client
            .log_message(MessageType::INFO, "Krone AI Language Server initialized")
            .await;
    }

    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }

    async fn did_open(&self, params: DidOpenTextDocumentParams) {
        let mut map = self.document_map.write().await;
        map.insert(params.text_document.uri.to_string(), params.text_document.text);

        self.client
            .log_message(
                MessageType::LOG,
                format!("File indexed in LSP: {}", params.text_document.uri),
            )
            .await;
    }

    async fn did_change(&self, params: DidChangeTextDocumentParams) {
        if let Some(change) = params.content_changes.into_iter().last() {
            let mut map = self.document_map.write().await;
            map.insert(params.text_document.uri.to_string(), change.text);
        }
    }

    async fn did_close(&self, params: DidCloseTextDocumentParams) {
        let mut map = self.document_map.write().await;
        map.remove(&params.text_document.uri.to_string());
    }

    async fn completion(&self, params: CompletionParams) -> Result<Option<CompletionResponse>> {
        let uri = params.text_document_position.text_document.uri.to_string();
        let file_path = params
            .text_document_position
            .text_document
            .uri
            .path()
            .to_string();
        let pos = params.text_document_position.position;

        let current_buffer = {
            let map = self.document_map.read().await;
            map.get(&uri).cloned().unwrap_or_default()
        };

        if current_buffer.is_empty() {
            return Ok(None);
        }

        let port = self.resolve_ai_engine_port();
        let url = format!("http://127.0.0.1:{}/api/ide/autocomplete", port);

        // Structured payload matching AutocompleteRequest in routers/ide.py
        let payload = serde_json::json!({
            "document_content": current_buffer,
            "cursor_position": {
                "line": pos.line,
                "character": pos.character
            },
            "file_path": file_path,
            "context_files": []
        });

        match self.http_client.post(&url).json(&payload).send().await {
            Ok(response) => {
                if let Ok(json_resp) = response.json::<serde_json::Value>().await {
                    let mut items = Vec::new();

                    // Check for single completion or prediction
                    if let Some(text) = json_resp
                        .get("completion")
                        .or_else(|| json_resp.get("prediction"))
                        .and_then(|v| v.as_str())
                    {
                        if !text.is_empty() {
                            items.push(CompletionItem::new_simple("krone-ai".to_string(), text.to_string()));
                        }
                    }

                    // Check for array of suggestions
                    if let Some(arr) = json_resp.get("completions").and_then(|v| v.as_array()) {
                        for (idx, entry) in arr.iter().enumerate() {
                            if let Some(s) = entry.as_str() {
                                items.push(CompletionItem::new_simple(
                                    format!("krone-ai-{}", idx + 1),
                                    s.to_string(),
                                ));
                            }
                        }
                    }

                    if !items.is_empty() {
                        return Ok(Some(CompletionResponse::Array(items)));
                    }
                }
                Ok(None)
            }
            Err(e) => {
                self.client
                    .log_message(
                        MessageType::LOG,
                        format!("Krone AI Engine autocomplete poll failed: {}", e),
                    )
                    .await;
                Ok(None)
            }
        }
    }

    async fn code_action(&self, params: CodeActionParams) -> Result<Option<CodeActionResponse>> {
        let uri = &params.text_document.uri;
        let selected_text = {
            let map = self.document_map.read().await;
            map.get(&uri.to_string()).cloned().unwrap_or_default()
        };
        let actions = code_actions::CodeActionEngine::generate_actions(
            uri,
            params.range,
            &params.context.diagnostics,
            &selected_text,
        );
        Ok(Some(actions))
    }

    async fn semantic_tokens_full(
        &self,
        params: SemanticTokensParams,
    ) -> Result<Option<SemanticTokensResult>> {
        let uri = params.text_document.uri.to_string();
        let content = {
            let map = self.document_map.read().await;
            map.get(&uri).cloned().unwrap_or_default()
        };
        if content.is_empty() {
            return Ok(None);
        }
        let tokens = semantic_tokens::SemanticTokensEngine::compute_tokens(&content, "generic");
        Ok(Some(SemanticTokensResult::Tokens(tokens)))
    }
}

#[tokio::main]
async fn main() {
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();

    let (service, socket) = LspService::new(Backend::new);
    Server::new(stdin, stdout, socket).serve(service).await;
}
