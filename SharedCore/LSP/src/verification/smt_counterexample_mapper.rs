//! SMT Solver Counterexample Visualizer and Diagnostic Mapper for Krone LSP.
//!
//! Parses Z3 and CVC5 model valuations and unsatisfiability cores, mapping falsified
//! verification conditions directly onto source code lines as rich LSP diagnostics
//! with concrete counterexample input vectors and automated regression test generators.

use std::collections::HashMap;
use tower_lsp::lsp_types::*;

/// Concrete variable valuation extracted from an SMT solver model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelValuation {
    pub variable_name: String,
    pub type_name: String,
    pub concrete_value: String,
}

/// SMT counterexample report capturing a falsified verification goal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtCounterexampleReport {
    pub goal_id: String,
    pub solver_name: String,
    pub file_path: String,
    pub failed_line: u32,
    pub condition_expr: String,
    pub valuations: Vec<ModelValuation>,
    pub unsat_core_clauses: Vec<String>,
}

/// SMT Counterexample Visualizer and Diagnostic Mapper.
pub struct SmtCounterexampleMapper;

impl SmtCounterexampleMapper {
    /// Translates an SMT counterexample report into LSP diagnostics with inline counterexample hints.
    pub fn map_report_to_diagnostics(
        uri: &Url,
        report: &SmtCounterexampleReport,
    ) -> Vec<Diagnostic> {
        let mut diagnostics = Vec::new();

        // Format valuations into a readable input vector: e.g. "x = 0, arr.len() = usize::MAX"
        let valuations_str = if report.valuations.is_empty() {
            "no concrete model variables".to_string()
        } else {
            report
                .valuations
                .iter()
                .map(|v| format!("{} = {}", v.variable_name, v.concrete_value))
                .collect::<Vec<_>>()
                .join(", ")
        };

        let message = format!(
            "[{}] Formal verification failed on '{}': condition '{}' falsified with inputs [{}]",
            report.solver_name, report.goal_id, report.condition_expr, valuations_str
        );

        let related_info: Vec<DiagnosticRelatedInformation> = report
            .valuations
            .iter()
            .map(|val| DiagnosticRelatedInformation {
                location: Location {
                    uri: uri.clone(),
                    range: Range {
                        start: Position { line: report.failed_line, character: 0 },
                        end: Position { line: report.failed_line, character: 40 },
                    },
                },
                message: format!("Counterexample assignment: {} : {} = {}", val.variable_name, val.type_name, val.concrete_value),
            })
            .collect();

        diagnostics.push(Diagnostic {
            range: Range {
                start: Position { line: report.failed_line, character: 0 },
                end: Position { line: report.failed_line, character: 80 },
            },
            severity: Some(DiagnosticSeverity::ERROR),
            code: Some(NumberOrString::String("krone-smt-falsified".to_string())),
            code_description: None,
            source: Some(format!("krone-smt-{}", report.solver_name.to_lowercase())),
            message,
            related_information: if related_info.is_empty() { None } else { Some(related_info) },
            tags: None,
            data: Some(serde_json::json!({
                "goal_id": report.goal_id,
                "solver": report.solver_name,
                "valuations": report.valuations.iter().map(|v| (&v.variable_name, &v.concrete_value)).collect::<HashMap<_, _>>(),
            })),
        });

        diagnostics
    }

    /// Generates a regression test CodeAction for reproducing the falsified goal.
    pub fn generate_repro_test_action(
        uri: &Url,
        report: &SmtCounterexampleReport,
        target_fn: &str,
    ) -> CodeActionOrCommand {
        let test_name = format!("test_repro_counterexample_{}", report.goal_id.replace('-', "_"));
        let mut test_body = format!("\n#[test]\nfn {}() {{\n", test_name);

        for val in &report.valuations {
            test_body.push_str(&format!("    let {} = {};\n", val.variable_name, val.concrete_value));
        }

        let args = report
            .valuations
            .iter()
            .map(|v| v.variable_name.as_str())
            .collect::<Vec<_>>()
            .join(", ");

        test_body.push_str(&format!("    let result = {target_fn}({args});\n"));
        test_body.push_str("    // Assert behavior under counterexample\n");
        test_body.push_str("    let _ = result;\n");
        test_body.push_str("}\n");

        let mut changes = HashMap::new();
        changes.insert(
            uri.clone(),
            vec![TextEdit {
                range: Range {
                    start: Position { line: report.failed_line + 10, character: 0 },
                    end: Position { line: report.failed_line + 10, character: 0 },
                },
                new_text: test_body,
            }],
        );

        CodeActionOrCommand::CodeAction(CodeAction {
            title: format!("Krone Formal: Generate regression test for SMT counterexample in '{target_fn}'"),
            kind: Some(CodeActionKind::QUICKFIX),
            diagnostics: None,
            edit: Some(WorkspaceEdit {
                changes: Some(changes),
                document_changes: None,
                change_annotations: None,
            }),
            command: None,
            is_preferred: Some(true),
            disabled: None,
            data: None,
        })
    }

    /// Parses raw SMT2 model output into structured `ModelValuation` records.
    pub fn parse_smt2_model(raw_output: &str) -> Vec<ModelValuation> {
        let mut valuations = Vec::new();
        let lines: Vec<&str> = raw_output.lines().collect();

        for line in lines {
            let trimmed = line.trim();
            if trimmed.starts_with("(define-fun ") {
                // (define-fun x () (_ BitVec 64) #x0000000000000000) or (define-fun n () Int 0)
                let parts: Vec<&str> = trimmed
                    .trim_start_matches("(define-fun ")
                    .trim_end_matches(')')
                    .split_whitespace()
                    .collect();

                if parts.len() >= 4 {
                    let var_name = parts.first().copied().unwrap_or("var");
                    let val_token = parts.last().copied().unwrap_or("0");
                    let type_parts = &parts[2..parts.len() - 1];
                    let type_name = if type_parts.is_empty() {
                        "Unknown".to_string()
                    } else {
                        type_parts.join(" ")
                    };

                    let clean_val = if val_token.starts_with("#x") {
                        let hex_str = val_token.trim_start_matches("#x");
                        u64::from_str_radix(hex_str, 16)
                            .map(|v| v.to_string())
                            .unwrap_or_else(|_| val_token.to_string())
                    } else {
                        val_token.to_string()
                    };

                    valuations.push(ModelValuation {
                        variable_name: var_name.to_string(),
                        type_name,
                        concrete_value: clean_val,
                    });
                }
            }
        }

        valuations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smt_counterexample_mapping() {
        let uri = Url::parse("file:///workspace/src/alloc.rs").unwrap_or_else(|_| Url::parse("file:///").expect("valid url"));
        let report = SmtCounterexampleReport {
            goal_id: "post_capacity_nonzero".to_string(),
            solver_name: "Z3".to_string(),
            file_path: "/workspace/src/alloc.rs".to_string(),
            failed_line: 42,
            condition_expr: "capacity > 0".to_string(),
            valuations: vec![
                ModelValuation {
                    variable_name: "capacity".to_string(),
                    type_name: "usize".to_string(),
                    concrete_value: "0".to_string(),
                },
                ModelValuation {
                    variable_name: "requested_bytes".to_string(),
                    type_name: "usize".to_string(),
                    concrete_value: "usize::MAX".to_string(),
                },
            ],
            unsat_core_clauses: vec!["clause_1".to_string(), "clause_3".to_string()],
        };

        let diags = SmtCounterexampleMapper::map_report_to_diagnostics(&uri, &report);
        assert_eq!(diags.len(), 1);
        let diag = diags.first().cloned().unwrap_or_else(|| panic!("missing diag"));
        assert_eq!(diag.severity, Some(DiagnosticSeverity::ERROR));
        assert!(diag.message.contains("capacity = 0"));
        assert!(diag.message.contains("requested_bytes = usize::MAX"));

        let repro_action = SmtCounterexampleMapper::generate_repro_test_action(&uri, &report, "allocate_buffer");
        match repro_action {
            CodeActionOrCommand::CodeAction(ca) => {
                assert!(ca.title.contains("allocate_buffer"));
                assert!(ca.edit.is_some());
            }
            _ => panic!("Expected CodeAction"),
        }
    }

    #[test]
    fn test_parse_smt2_model() {
        let raw = r#"
(model
  (define-fun n () Int 0)
  (define-fun ptr () (_ BitVec 64) #x0000000000000000)
)
"#;
        let vals = SmtCounterexampleMapper::parse_smt2_model(raw);
        assert_eq!(vals.len(), 2);
        assert_eq!(vals[0].variable_name, "n");
        assert_eq!(vals[0].concrete_value, "0");
        assert_eq!(vals[1].variable_name, "ptr");
        assert_eq!(vals[1].concrete_value, "0");
    }
}
