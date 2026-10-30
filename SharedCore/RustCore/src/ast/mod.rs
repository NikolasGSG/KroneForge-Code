//! Native AST Indexer and Syntactic Diff Engine.
//! Feature 36: Multi-language syntax parsing, symbol resolution, and AST-level diff analysis.

pub mod syntax_patch;
pub mod streaming_diff;
pub mod speculative_chunk;
pub mod tab_to_jump;

pub use streaming_diff::*;
pub use speculative_chunk::*;
pub use tab_to_jump::*;

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Supported syntactic node kinds across Rust, Python, and TypeScript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AstNodeKind {
    Module,
    Function,
    AsyncFunction,
    Method,
    Class,
    Struct,
    Enum,
    Trait,
    ImplBlock,
    Interface,
    Import,
    Export,
    Variable,
    Comment,
    Block,
    Unknown,
}

/// 1-indexed source code coordinate span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSpan {
    pub start_line: usize,
    pub start_col: usize,
    pub end_line: usize,
    pub end_col: usize,
}

impl SourceSpan {
    pub fn new(start_line: usize, start_col: usize, end_line: usize, end_col: usize) -> Self {
        Self {
            start_line,
            start_col,
            end_line,
            end_col,
        }
    }

    pub fn single_line(line: usize, start_col: usize, end_col: usize) -> Self {
        Self {
            start_line: line,
            start_col,
            end_line: line,
            end_col,
        }
    }

    pub fn contains_line(&self, line: usize) -> bool {
        line >= self.start_line && line <= self.end_line
    }
}

/// Represents an analyzed node in the abstract syntax hierarchy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstNode {
    pub id: String,
    pub name: String,
    pub kind: AstNodeKind,
    pub span: SourceSpan,
    pub signature: Option<String>,
    pub docstring: Option<String>,
    pub children: Vec<AstNode>,
    pub content_hash: u64,
}

impl AstNode {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        kind: AstNodeKind,
        span: SourceSpan,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            kind,
            span,
            signature: None,
            docstring: None,
            children: Vec::new(),
            content_hash: 0,
        }
    }

    pub fn with_signature(mut self, sig: impl Into<String>) -> Self {
        self.signature = Some(sig.into());
        self
    }

    pub fn with_docstring(mut self, doc: impl Into<String>) -> Self {
        self.docstring = Some(doc.into());
        self
    }

    pub fn add_child(&mut self, child: AstNode) {
        self.children.push(child);
    }
}

/// A parsed document representation containing roots and symbol indices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstDocument {
    pub file_path: String,
    pub language: String,
    pub root_nodes: Vec<AstNode>,
    pub line_count: usize,
}

impl AstDocument {
    pub fn new(file_path: impl Into<String>, language: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
            language: language.into(),
            root_nodes: Vec::new(),
            line_count: 0,
        }
    }

    /// Recursively search for a symbol by exact name.
    pub fn find_symbol(&self, name: &str) -> Option<&AstNode> {
        for node in &self.root_nodes {
            if let Some(found) = Self::search_node(node, name) {
                return Some(found);
            }
        }
        None
    }

    fn search_node<'a>(node: &'a AstNode, name: &str) -> Option<&'a AstNode> {
        if node.name == name {
            return Some(node);
        }
        for child in &node.children {
            if let Some(found) = Self::search_node(child, name) {
                return Some(found);
            }
        }
        None
    }

    /// Finds the innermost symbol enclosing a target line number.
    pub fn find_enclosing_symbol(&self, line: usize) -> Option<&AstNode> {
        for node in &self.root_nodes {
            if node.span.contains_line(line) {
                return Some(Self::find_deepest_enclosing(node, line));
            }
        }
        None
    }

    fn find_deepest_enclosing<'a>(node: &'a AstNode, line: usize) -> &'a AstNode {
        for child in &node.children {
            if child.span.contains_line(line) {
                return Self::find_deepest_enclosing(child, line);
            }
        }
        node
    }
}

/// Kinds of syntactic changes detected by AST comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AstDiffKind {
    Added,
    Removed,
    ModifiedSignature,
    ModifiedBody,
    Renamed,
}

/// A single granular change entry between two AST trees.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstDiffItem {
    pub kind: AstDiffKind,
    pub node_id: String,
    pub node_name: String,
    pub node_kind: AstNodeKind,
    pub old_span: Option<SourceSpan>,
    pub new_span: Option<SourceSpan>,
    pub details: String,
}

/// Comprehensive diff report summarizing code modifications.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstDiffReport {
    pub file_path: String,
    pub changes: Vec<AstDiffItem>,
    pub added_count: usize,
    pub removed_count: usize,
    pub modified_count: usize,
}

/// Fast multi-language lexical and AST parser.
pub struct AstParser;

impl AstParser {
    /// Parses source text into an AstDocument based on file extension.
    pub fn parse_file(file_path: &str, content: &str) -> Result<AstDocument, String> {
        let ext = file_path.rsplit('.').next().unwrap_or("").to_lowercase();
        let lang = match ext.as_str() {
            "rs" => "rust",
            "py" => "python",
            "ts" | "tsx" => "typescript",
            "js" | "jsx" => "javascript",
            _ => "generic",
        };

        let mut doc = AstDocument::new(file_path, lang);
        let lines: Vec<&str> = content.lines().collect();
        doc.line_count = lines.len();

        match lang {
            "rust" => Self::parse_rust_symbols(&mut doc, &lines),
            "python" => Self::parse_python_symbols(&mut doc, &lines),
            "typescript" | "javascript" => Self::parse_ts_symbols(&mut doc, &lines),
            _ => Self::parse_generic_symbols(&mut doc, &lines),
        }

        Ok(doc)
    }

    fn parse_rust_symbols(doc: &mut AstDocument, lines: &[&str]) {
        for (idx, line) in lines.iter().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();

            if trimmed.starts_with("//") || trimmed.is_empty() {
                continue;
            }

            // Detect functions
            if trimmed.starts_with("fn ") || trimmed.starts_with("pub fn ") || trimmed.starts_with("async fn ") || trimmed.starts_with("pub async fn ") {
                let name = Self::extract_word_after(trimmed, "fn ");
                let kind = if trimmed.contains("async ") {
                    AstNodeKind::AsyncFunction
                } else {
                    AstNodeKind::Function
                };
                let mut node = AstNode::new(format!("fn_{}_{}", name, line_no), name, kind, SourceSpan::single_line(line_no, 1, line.len()));
                node.signature = Some(trimmed.to_string());
                doc.root_nodes.push(node);
            }
            // Detect structs
            else if trimmed.starts_with("struct ") || trimmed.starts_with("pub struct ") {
                let name = Self::extract_word_after(trimmed, "struct ");
                let node = AstNode::new(format!("struct_{}_{}", name, line_no), name, AstNodeKind::Struct, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            }
            // Detect enums
            else if trimmed.starts_with("enum ") || trimmed.starts_with("pub enum ") {
                let name = Self::extract_word_after(trimmed, "enum ");
                let node = AstNode::new(format!("enum_{}_{}", name, line_no), name, AstNodeKind::Enum, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            }
            // Detect traits
            else if trimmed.starts_with("trait ") || trimmed.starts_with("pub trait ") {
                let name = Self::extract_word_after(trimmed, "trait ");
                let node = AstNode::new(format!("trait_{}_{}", name, line_no), name, AstNodeKind::Trait, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            }
            // Detect impl blocks
            else if trimmed.starts_with("impl ") {
                let name = Self::extract_word_after(trimmed, "impl ");
                let node = AstNode::new(format!("impl_{}_{}", name, line_no), name, AstNodeKind::ImplBlock, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            }
        }
    }

    fn parse_python_symbols(doc: &mut AstDocument, lines: &[&str]) {
        for (idx, line) in lines.iter().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();

            if trimmed.starts_with('#') || trimmed.is_empty() {
                continue;
            }

            if trimmed.starts_with("def ") || trimmed.starts_with("async def ") {
                let name = Self::extract_word_after(trimmed, "def ");
                let is_async = trimmed.starts_with("async ");
                let kind = if is_async {
                    AstNodeKind::AsyncFunction
                } else {
                    AstNodeKind::Function
                };
                let mut node = AstNode::new(format!("py_fn_{}_{}", name, line_no), name, kind, SourceSpan::single_line(line_no, 1, line.len()));
                node.signature = Some(trimmed.to_string());
                doc.root_nodes.push(node);
            } else if trimmed.starts_with("class ") {
                let name = Self::extract_word_after(trimmed, "class ");
                let node = AstNode::new(format!("py_class_{}_{}", name, line_no), name, AstNodeKind::Class, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            }
        }
    }

    fn parse_ts_symbols(doc: &mut AstDocument, lines: &[&str]) {
        for (idx, line) in lines.iter().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();

            if trimmed.starts_with("//") || trimmed.is_empty() {
                continue;
            }

            if trimmed.starts_with("function ") || trimmed.starts_with("export function ") || trimmed.starts_with("async function ") {
                let name = Self::extract_word_after(trimmed, "function ");
                let mut node = AstNode::new(format!("ts_fn_{}_{}", name, line_no), name, AstNodeKind::Function, SourceSpan::single_line(line_no, 1, line.len()));
                node.signature = Some(trimmed.to_string());
                doc.root_nodes.push(node);
            } else if trimmed.starts_with("class ") || trimmed.starts_with("export class ") {
                let name = Self::extract_word_after(trimmed, "class ");
                let node = AstNode::new(format!("ts_class_{}_{}", name, line_no), name, AstNodeKind::Class, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            } else if trimmed.starts_with("interface ") || trimmed.starts_with("export interface ") {
                let name = Self::extract_word_after(trimmed, "interface ");
                let node = AstNode::new(format!("ts_iface_{}_{}", name, line_no), name, AstNodeKind::Interface, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            }
        }
    }

    fn parse_generic_symbols(doc: &mut AstDocument, lines: &[&str]) {
        for (idx, line) in lines.iter().enumerate() {
            let line_no = idx + 1;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with("pub ") || trimmed.starts_with("export ") {
                let name = format!("symbol_line_{}", line_no);
                let node = AstNode::new(name.clone(), name, AstNodeKind::Unknown, SourceSpan::single_line(line_no, 1, line.len()));
                doc.root_nodes.push(node);
            }
        }
    }

    fn extract_word_after(line: &str, keyword: &str) -> String {
        if let Some(pos) = line.find(keyword) {
            let remainder = &line[pos + keyword.len()..];
            let name: String = remainder
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return name;
            }
        }
        "anonymous".to_string()
    }
}

/// AST Syntactic Diff Analyzer.
pub struct AstDiffer;

impl AstDiffer {
    /// Compares old and new AST documents and computes syntactic changes.
    pub fn diff(old_doc: &AstDocument, new_doc: &AstDocument) -> AstDiffReport {
        let mut changes = Vec::new();
        let mut added_count = 0;
        let mut removed_count = 0;
        let mut modified_count = 0;

        let mut old_map: HashMap<&str, &AstNode> = HashMap::new();
        for node in &old_doc.root_nodes {
            old_map.insert(&node.name, node);
        }

        let mut new_map: HashMap<&str, &AstNode> = HashMap::new();
        for node in &new_doc.root_nodes {
            new_map.insert(&node.name, node);
        }

        // Check for modifications and additions
        for (name, new_node) in &new_map {
            if let Some(old_node) = old_map.get(name) {
                if old_node.signature != new_node.signature {
                    modified_count += 1;
                    changes.push(AstDiffItem {
                        kind: AstDiffKind::ModifiedSignature,
                        node_id: new_node.id.clone(),
                        node_name: (*name).to_string(),
                        node_kind: new_node.kind.clone(),
                        old_span: Some(old_node.span),
                        new_span: Some(new_node.span),
                        details: format!(
                            "Signature updated: '{}' -> '{}'",
                            old_node.signature.as_deref().unwrap_or("none"),
                            new_node.signature.as_deref().unwrap_or("none")
                        ),
                    });
                }
            } else {
                added_count += 1;
                changes.push(AstDiffItem {
                    kind: AstDiffKind::Added,
                    node_id: new_node.id.clone(),
                    node_name: (*name).to_string(),
                    node_kind: new_node.kind.clone(),
                    old_span: None,
                    new_span: Some(new_node.span),
                    details: format!("New {} declared: {}", format!("{:?}", new_node.kind), name),
                });
            }
        }

        // Check for removals
        for (name, old_node) in &old_map {
            if !new_map.contains_key(name) {
                removed_count += 1;
                changes.push(AstDiffItem {
                    kind: AstDiffKind::Removed,
                    node_id: old_node.id.clone(),
                    node_name: (*name).to_string(),
                    node_kind: old_node.kind.clone(),
                    old_span: Some(old_node.span),
                    new_span: None,
                    details: format!("Removed {} declaration: {}", format!("{:?}", old_node.kind), name),
                });
            }
        }

        AstDiffReport {
            file_path: new_doc.file_path.clone(),
            changes,
            added_count,
            removed_count,
            modified_count,
        }
    }
}
