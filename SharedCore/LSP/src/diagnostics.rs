//! Real-Time Diagnostic Stream and Multi-Language Lint Broadcaster.
//! Feature 41: Parses compiler and linter diagnostics across Rust, Python, and TypeScript
//! and streams them into standardized LSP Diagnostic structures.

use tower_lsp::lsp_types::*;

/// Manages diagnostic parsing and translation for the Language Server.
pub struct DiagnosticEngine;

impl DiagnosticEngine {
    /// Translates raw Rust compiler JSON diagnostics into LSP Diagnostic structures.
    pub fn parse_rustc_json(raw_json: &str) -> Option<(String, Diagnostic)> {
        let val: serde_json::Value = serde_json::from_str(raw_json).ok()?;
        let reason = val.get("reason")?.as_str()?;

        if reason != "compiler-message" {
            return None;
        }

        let message_obj = val.get("message")?;
        let rendered = message_obj.get("rendered")?.as_str()?;
        let level = message_obj.get("level")?.as_str().unwrap_or("error");

        let severity = match level {
            "error" => DiagnosticSeverity::ERROR,
            "warning" => DiagnosticSeverity::WARNING,
            "note" => DiagnosticSeverity::INFORMATION,
            "help" => DiagnosticSeverity::HINT,
            _ => DiagnosticSeverity::ERROR,
        };

        let spans = message_obj.get("spans")?.as_array()?;
        let primary_span = spans.iter().find(|s| s.get("is_primary").and_then(|p| p.as_bool()).unwrap_or(false))
            .or_else(|| spans.first())?;

        let file_name = primary_span.get("file_name")?.as_str()?.to_string();
        let line_start = primary_span.get("line_start")?.as_u64().unwrap_or(1).saturating_sub(1) as u32;
        let line_end = primary_span.get("line_end")?.as_u64().unwrap_or(1).saturating_sub(1) as u32;
        let col_start = primary_span.get("column_start")?.as_u64().unwrap_or(1).saturating_sub(1) as u32;
        let col_end = primary_span.get("column_end")?.as_u64().unwrap_or(1).saturating_sub(1) as u32;

        let code_str = message_obj.get("code")
            .and_then(|c| c.get("code"))
            .and_then(|s| s.as_str())
            .map(|s| NumberOrString::String(s.to_string()));

        let main_msg = message_obj.get("message").and_then(|m| m.as_str()).unwrap_or(rendered);

        let diag = Diagnostic {
            range: Range {
                start: Position::new(line_start, col_start),
                end: Position::new(line_end, col_end),
            },
            severity: Some(severity),
            code: code_str,
            code_description: None,
            source: Some("krone-rustc".to_string()),
            message: main_msg.to_string(),
            related_information: None,
            tags: None,
            data: None,
        };

        Some((file_name, diag))
    }

    /// Parses standard Python flake8/ruff output line format: `path/to/file.py:12:5: E999 SyntaxError`
    pub fn parse_python_lint(line: &str) -> Option<(String, Diagnostic)> {
        let parts: Vec<&str> = line.splitn(4, ':').collect();
        if parts.len() < 4 {
            return None;
        }

        let file_path = parts[0].trim().to_string();
        let line_num: u32 = parts[1].trim().parse().ok()?;
        let col_num: u32 = parts[2].trim().parse().ok()?;
        let msg = parts[3].trim();

        let severity = if msg.starts_with('E') || msg.starts_with('F') {
            DiagnosticSeverity::ERROR
        } else if msg.starts_with('W') {
            DiagnosticSeverity::WARNING
        } else {
            DiagnosticSeverity::INFORMATION
        };

        let code = msg.split_whitespace().next().map(|c| NumberOrString::String(c.to_string()));

        let diag = Diagnostic {
            range: Range {
                start: Position::new(line_num.saturating_sub(1), col_num.saturating_sub(1)),
                end: Position::new(line_num.saturating_sub(1), col_num.saturating_sub(1) + 10),
            },
            severity: Some(severity),
            code,
            code_description: None,
            source: Some("krone-ruff".to_string()),
            message: msg.to_string(),
            related_information: None,
            tags: None,
            data: None,
        };

        Some((file_path, diag))
    }

    /// Generates an LSP diagnostic from Krone Red-Team Adversarial Verifier findings.
    pub fn create_security_diagnostic(
        file_path: &str,
        line: u32,
        description: &str,
        cwe: &str,
    ) -> (String, Diagnostic) {
        let diag = Diagnostic {
            range: Range {
                start: Position::new(line.saturating_sub(1), 0),
                end: Position::new(line.saturating_sub(1), 100),
            },
            severity: Some(DiagnosticSeverity::ERROR),
            code: Some(NumberOrString::String(cwe.to_string())),
            code_description: None,
            source: Some("krone-adversarial-council".to_string()),
            message: format!("[SECURITY VIOLATION] {}: {}", cwe, description),
            related_information: None,
            tags: None,
            data: None,
        };

        (file_path.to_string(), diag)
    }
}
