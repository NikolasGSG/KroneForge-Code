//! Autonomous AI Refactoring Quick-Fix and CodeAction Provider.
//! Feature 43: Surfaces contextual AI remediation actions, property-test generation,
//! and AST self-healing patches directly inside the IDE editor.

use std::collections::HashMap;
use tower_lsp::lsp_types::*;

pub struct CodeActionEngine;

impl CodeActionEngine {
    /// Generates contextual CodeActions based on active diagnostics, cursor position, and selections.
    pub fn generate_actions(
        uri: &Url,
        range: Range,
        diagnostics: &[Diagnostic],
        selected_text: &str,
    ) -> Vec<CodeActionOrCommand> {
        let mut actions = Vec::new();

        // 1. Diagnostic-Driven Quick-Fixes
        for diag in diagnostics {
            if range.start.line <= diag.range.end.line && range.end.line >= diag.range.start.line {
                // If this is a compiler or linter diagnostic
                let fix_title = format!("Krone AI: Self-Heal diagnostic '{}'", diag.message.chars().take(40).collect::<String>());

                let action = CodeAction {
                    title: fix_title,
                    kind: Some(CodeActionKind::QUICKFIX),
                    diagnostics: Some(vec![diag.clone()]),
                    edit: None,
                    command: Some(Command {
                        title: "Trigger Krone Self-Healing Architect".to_string(),
                        command: "krone.architect.self_heal".to_string(),
                        arguments: Some(vec![
                            serde_json::to_value(uri.to_string()).unwrap_or_default(),
                            serde_json::to_value(diag.range).unwrap_or_default(),
                            serde_json::to_value(diag.message.clone()).unwrap_or_default(),
                        ]),
                    }),
                    is_preferred: Some(true),
                    disabled: None,
                    data: None,
                };
                actions.push(CodeActionOrCommand::CodeAction(action));
            }
        }

        // 2. Selection-Driven Refactoring Actions
        if !selected_text.trim().is_empty() {
            // Action A: Refactor via Graph-of-Thought
            actions.push(CodeActionOrCommand::CodeAction(CodeAction {
                title: "Krone AI: Refactor via Graph-of-Thought (GoT)".to_string(),
                kind: Some(CodeActionKind::REFACTOR_REWRITE),
                diagnostics: None,
                edit: None,
                command: Some(Command {
                    title: "Execute GoT Refactoring DAG".to_string(),
                    command: "krone.reasoning.got_refactor".to_string(),
                    arguments: Some(vec![
                        serde_json::to_value(uri.to_string()).unwrap_or_default(),
                        serde_json::to_value(range).unwrap_or_default(),
                        serde_json::to_value(selected_text).unwrap_or_default(),
                    ]),
                }),
                is_preferred: None,
                disabled: None,
                data: None,
            }));

            // Action B: Synthesize Unit & Edge Tests
            actions.push(CodeActionOrCommand::CodeAction(CodeAction {
                title: "Krone AI: Synthesize Property Edge Tests for Selection".to_string(),
                kind: Some(CodeActionKind::REFACTOR),
                diagnostics: None,
                edit: None,
                command: Some(Command {
                    title: "Generate Automated Test Harness".to_string(),
                    command: "krone.specialists.synthesize_tests".to_string(),
                    arguments: Some(vec![
                        serde_json::to_value(uri.to_string()).unwrap_or_default(),
                        serde_json::to_value(range).unwrap_or_default(),
                        serde_json::to_value(selected_text).unwrap_or_default(),
                    ]),
                }),
                is_preferred: None,
                disabled: None,
                data: None,
            }));

            // Action C: Adversarial Red-Team Security Scan
            actions.push(CodeActionOrCommand::CodeAction(CodeAction {
                title: "Krone AI: Run Adversarial Red-Team Security Audit".to_string(),
                kind: Some(CodeActionKind::SOURCE),
                diagnostics: None,
                edit: None,
                command: Some(Command {
                    title: "Audit Code for Exploits and Injection".to_string(),
                    command: "krone.council.adversarial_scan".to_string(),
                    arguments: Some(vec![
                        serde_json::to_value(uri.to_string()).unwrap_or_default(),
                        serde_json::to_value(range).unwrap_or_default(),
                    ]),
                }),
                is_preferred: None,
                disabled: None,
                data: None,
            }));
        }

        actions
    }

    /// Builds a WorkspaceEdit applying verified text replacements.
    pub fn build_workspace_edit(
        uri: Url,
        replacements: Vec<(Range, String)>,
    ) -> WorkspaceEdit {
        let edits: Vec<TextEdit> = replacements
            .into_iter()
            .map(|(range, new_text)| TextEdit { range, new_text })
            .collect();

        let mut changes = HashMap::new();
        changes.insert(uri, edits);

        WorkspaceEdit {
            changes: Some(changes),
            document_changes: None,
            change_annotations: None,
        }
    }
}
