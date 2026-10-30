use crate::ast_chunker::languages::SupportedLanguage;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AstChunkKind {
    ImportExport,
    Function,
    Method,
    Class,
    Struct,
    Interface,
    Trait,
    Enum,
    Constructor,
    Header,
    TopLevelDeclaration,
    JsonBlock,
    TomlSection,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AstChunk {
    pub chunk_id: String,
    pub file_path: String,
    pub language: SupportedLanguage,
    pub symbol_name: String,
    pub kind: AstChunkKind,
    pub start_line: usize,
    pub end_line: usize,
    pub start_col: usize,
    pub end_col: usize,
    pub content: String,
    pub signature: String,
    pub parent_symbol: Option<String>,
    pub dependencies: Vec<String>,
    pub estimated_tokens: usize,
}

pub struct AstStructuralChunker;

impl AstStructuralChunker {
    fn compute_chunk_id(file_path: &str, start_line: usize, end_line: usize, symbol: &str) -> String {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        file_path.hash(&mut hasher);
        start_line.hash(&mut hasher);
        end_line.hash(&mut hasher);
        symbol.hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    }

    pub fn chunk_document(file_path: &str, content: &str) -> Vec<AstChunk> {
        let lang = SupportedLanguage::from_file_path(file_path);
        match lang {
            SupportedLanguage::Rust => Self::chunk_rust(file_path, content),
            SupportedLanguage::TypeScript | SupportedLanguage::JavaScript => {
                Self::chunk_typescript(file_path, content, lang)
            }
            SupportedLanguage::Python => Self::chunk_python(file_path, content),
            SupportedLanguage::Go => Self::chunk_go(file_path, content),
            SupportedLanguage::Cpp | SupportedLanguage::C => Self::chunk_c_like(file_path, content, lang),
            SupportedLanguage::Svelte => Self::chunk_svelte(file_path, content),
            SupportedLanguage::Json => Self::chunk_json(file_path, content),
            SupportedLanguage::Toml => Self::chunk_toml(file_path, content),
            SupportedLanguage::Unknown => Self::chunk_fallback(file_path, content),
        }
    }

    fn chunk_rust(file_path: &str, content: &str) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let mut chunks = Vec::new();
        let mut i = 0;
        let mut import_lines = Vec::new();
        let mut import_start = 0;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.starts_with("use ") || trimmed.starts_with("extern crate ") {
                if import_lines.is_empty() {
                    import_start = i + 1;
                }
                import_lines.push(line);
                i += 1;
                continue;
            } else if !import_lines.is_empty() {
                let chunk_text = import_lines.join("\n");
                let end_line = i;
                let id = Self::compute_chunk_id(file_path, import_start, end_line, "imports");
                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: SupportedLanguage::Rust,
                    symbol_name: "imports".to_string(),
                    kind: AstChunkKind::ImportExport,
                    start_line: import_start,
                    end_line,
                    start_col: 0,
                    end_col: import_lines.last().map(|l| l.len()).unwrap_or(0),
                    signature: "use ...".to_string(),
                    content: chunk_text.clone(),
                    parent_symbol: None,
                    dependencies: Self::extract_rust_imports(&chunk_text),
                    estimated_tokens: (chunk_text.len() / 4).max(1),
                });
                import_lines.clear();
            }

            if trimmed.is_empty() || trimmed.starts_with("//") {
                i += 1;
                continue;
            }

            // Check for Rust top-level constructs: fn, struct, enum, trait, impl
            if Self::is_rust_declaration(trimmed) {
                let start_line = i + 1;
                let start_col = line.find(trimmed).unwrap_or(0);
                let (kind, symbol_name, signature) = Self::parse_rust_decl_header(trimmed);

                let (end_line, full_content) = Self::collect_braced_block(&lines, i);
                let id = Self::compute_chunk_id(file_path, start_line, end_line, &symbol_name);

                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: SupportedLanguage::Rust,
                    symbol_name,
                    kind,
                    start_line,
                    end_line,
                    start_col,
                    end_col: lines.get(end_line - 1).map(|l| l.len()).unwrap_or(0),
                    signature,
                    content: full_content.clone(),
                    parent_symbol: None,
                    dependencies: Self::extract_identifiers(&full_content),
                    estimated_tokens: (full_content.len() / 4).max(1),
                });

                i = end_line;
                continue;
            }

            i += 1;
        }

        if !import_lines.is_empty() {
            let chunk_text = import_lines.join("\n");
            let end_line = lines.len();
            let id = Self::compute_chunk_id(file_path, import_start, end_line, "imports");
            chunks.push(AstChunk {
                chunk_id: id,
                file_path: file_path.to_string(),
                language: SupportedLanguage::Rust,
                symbol_name: "imports".to_string(),
                kind: AstChunkKind::ImportExport,
                start_line: import_start,
                end_line,
                start_col: 0,
                end_col: import_lines.last().map(|l| l.len()).unwrap_or(0),
                signature: "use ...".to_string(),
                content: chunk_text.clone(),
                parent_symbol: None,
                dependencies: Self::extract_rust_imports(&chunk_text),
                estimated_tokens: (chunk_text.len() / 4).max(1),
            });
        }

        chunks
    }

    fn chunk_typescript(file_path: &str, content: &str, lang: SupportedLanguage) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let mut chunks = Vec::new();
        let mut i = 0;
        let mut import_lines = Vec::new();
        let mut import_start = 0;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.starts_with("import ") || (trimmed.starts_with("export ") && trimmed.contains(" from ")) {
                if import_lines.is_empty() {
                    import_start = i + 1;
                }
                import_lines.push(line);
                i += 1;
                continue;
            } else if !import_lines.is_empty() {
                let chunk_text = import_lines.join("\n");
                let end_line = i;
                let id = Self::compute_chunk_id(file_path, import_start, end_line, "imports");
                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: lang,
                    symbol_name: "imports".to_string(),
                    kind: AstChunkKind::ImportExport,
                    start_line: import_start,
                    end_line,
                    start_col: 0,
                    end_col: import_lines.last().map(|l| l.len()).unwrap_or(0),
                    signature: "import ...".to_string(),
                    content: chunk_text.clone(),
                    parent_symbol: None,
                    dependencies: Vec::new(),
                    estimated_tokens: (chunk_text.len() / 4).max(1),
                });
                import_lines.clear();
            }

            if trimmed.is_empty() || trimmed.starts_with("//") {
                i += 1;
                continue;
            }

            if Self::is_ts_declaration(trimmed) {
                let start_line = i + 1;
                let start_col = line.find(trimmed).unwrap_or(0);
                let (kind, symbol_name, signature) = Self::parse_ts_decl_header(trimmed);

                let (end_line, full_content) = Self::collect_braced_block(&lines, i);
                let id = Self::compute_chunk_id(file_path, start_line, end_line, &symbol_name);

                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: lang,
                    symbol_name,
                    kind,
                    start_line,
                    end_line,
                    start_col,
                    end_col: lines.get(end_line - 1).map(|l| l.len()).unwrap_or(0),
                    signature,
                    content: full_content.clone(),
                    parent_symbol: None,
                    dependencies: Self::extract_identifiers(&full_content),
                    estimated_tokens: (full_content.len() / 4).max(1),
                });

                i = end_line;
                continue;
            }

            i += 1;
        }

        chunks
    }

    fn chunk_python(file_path: &str, content: &str) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let mut chunks = Vec::new();
        let mut i = 0;
        let mut import_lines = Vec::new();
        let mut import_start = 0;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.starts_with("import ") || trimmed.starts_with("from ") {
                if import_lines.is_empty() {
                    import_start = i + 1;
                }
                import_lines.push(line);
                i += 1;
                continue;
            } else if !import_lines.is_empty() {
                let chunk_text = import_lines.join("\n");
                let end_line = i;
                let id = Self::compute_chunk_id(file_path, import_start, end_line, "imports");
                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: SupportedLanguage::Python,
                    symbol_name: "imports".to_string(),
                    kind: AstChunkKind::ImportExport,
                    start_line: import_start,
                    end_line,
                    start_col: 0,
                    end_col: import_lines.last().map(|l| l.len()).unwrap_or(0),
                    signature: "import ...".to_string(),
                    content: chunk_text.clone(),
                    parent_symbol: None,
                    dependencies: Vec::new(),
                    estimated_tokens: (chunk_text.len() / 4).max(1),
                });
                import_lines.clear();
            }

            if trimmed.is_empty() || trimmed.starts_with('#') {
                i += 1;
                continue;
            }

            if trimmed.starts_with("def ") || trimmed.starts_with("async def ") || trimmed.starts_with("class ") {
                let start_line = i + 1;
                let base_indent = line.len() - line.trim_start().len();
                let is_class = trimmed.starts_with("class ");
                let kind = if is_class { AstChunkKind::Class } else { AstChunkKind::Function };

                let symbol_name = Self::extract_python_name(trimmed);
                let signature = trimmed.split(':').next().unwrap_or(trimmed).to_string();

                let mut end_line = i + 1;
                let mut block_lines = vec![line];
                let mut j = i + 1;

                while j < lines.len() {
                    let next_line = lines[j];
                    let next_trimmed = next_line.trim();
                    if next_trimmed.is_empty() {
                        block_lines.push(next_line);
                        j += 1;
                        continue;
                    }

                    let next_indent = next_line.len() - next_line.trim_start().len();
                    if next_indent <= base_indent {
                        break;
                    }

                    block_lines.push(next_line);
                    end_line = j + 1;
                    j += 1;
                }

                let full_content = block_lines.join("\n");
                let id = Self::compute_chunk_id(file_path, start_line, end_line, &symbol_name);

                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: SupportedLanguage::Python,
                    symbol_name,
                    kind,
                    start_line,
                    end_line,
                    start_col: base_indent,
                    end_col: lines.get(end_line - 1).map(|l| l.len()).unwrap_or(0),
                    signature,
                    content: full_content.clone(),
                    parent_symbol: None,
                    dependencies: Self::extract_identifiers(&full_content),
                    estimated_tokens: (full_content.len() / 4).max(1),
                });

                i = j;
                continue;
            }

            i += 1;
        }

        chunks
    }

    fn chunk_go(file_path: &str, content: &str) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let mut chunks = Vec::new();
        let mut i = 0;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.starts_with("package ") || trimmed.starts_with("import ") {
                let start_line = i + 1;
                let (end_line, full_content) = if trimmed.contains('(') {
                    Self::collect_parenthesized_block(&lines, i)
                } else {
                    (i + 1, line.to_string())
                };

                let id = Self::compute_chunk_id(file_path, start_line, end_line, "package_import");
                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: SupportedLanguage::Go,
                    symbol_name: "package_import".to_string(),
                    kind: AstChunkKind::ImportExport,
                    start_line,
                    end_line,
                    start_col: 0,
                    end_col: line.len(),
                    signature: trimmed.to_string(),
                    content: full_content.clone(),
                    parent_symbol: None,
                    dependencies: Vec::new(),
                    estimated_tokens: (full_content.len() / 4).max(1),
                });

                i = end_line;
                continue;
            }

            if trimmed.starts_with("func ") || trimmed.starts_with("type ") {
                let start_line = i + 1;
                let is_func = trimmed.starts_with("func ");
                let (kind, symbol_name) = if is_func {
                    (AstChunkKind::Function, Self::extract_go_func_name(trimmed))
                } else if trimmed.contains(" struct") {
                    (AstChunkKind::Struct, Self::extract_go_type_name(trimmed))
                } else if trimmed.contains(" interface") {
                    (AstChunkKind::Interface, Self::extract_go_type_name(trimmed))
                } else {
                    (AstChunkKind::TopLevelDeclaration, Self::extract_go_type_name(trimmed))
                };

                let (end_line, full_content) = Self::collect_braced_block(&lines, i);
                let id = Self::compute_chunk_id(file_path, start_line, end_line, &symbol_name);

                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: SupportedLanguage::Go,
                    symbol_name,
                    kind,
                    start_line,
                    end_line,
                    start_col: line.find(trimmed).unwrap_or(0),
                    end_col: lines.get(end_line - 1).map(|l| l.len()).unwrap_or(0),
                    signature: trimmed.to_string(),
                    content: full_content.clone(),
                    parent_symbol: None,
                    dependencies: Self::extract_identifiers(&full_content),
                    estimated_tokens: (full_content.len() / 4).max(1),
                });

                i = end_line;
                continue;
            }

            i += 1;
        }

        chunks
    }

    fn chunk_c_like(file_path: &str, content: &str, lang: SupportedLanguage) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let mut chunks = Vec::new();
        let mut i = 0;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.starts_with("#include") || trimmed.starts_with("#define") {
                let start_line = i + 1;
                let id = Self::compute_chunk_id(file_path, start_line, start_line, "preprocessor");
                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: lang,
                    symbol_name: "preprocessor".to_string(),
                    kind: AstChunkKind::Header,
                    start_line,
                    end_line: start_line,
                    start_col: 0,
                    end_col: line.len(),
                    signature: trimmed.to_string(),
                    content: line.to_string(),
                    parent_symbol: None,
                    dependencies: Vec::new(),
                    estimated_tokens: (line.len() / 4).max(1),
                });
                i += 1;
                continue;
            }

            if (trimmed.starts_with("class ") || trimmed.starts_with("struct ") || trimmed.contains('('))
                && trimmed.ends_with('{')
            {
                let start_line = i + 1;
                let is_class = trimmed.starts_with("class ");
                let is_struct = trimmed.starts_with("struct ");
                let kind = if is_class {
                    AstChunkKind::Class
                } else if is_struct {
                    AstChunkKind::Struct
                } else {
                    AstChunkKind::Function
                };

                let symbol_name = trimmed
                    .split(&[' ', '(', '{'][..])
                    .filter(|s| !s.is_empty())
                    .last()
                    .unwrap_or("c_symbol")
                    .to_string();

                let (end_line, full_content) = Self::collect_braced_block(&lines, i);
                let id = Self::compute_chunk_id(file_path, start_line, end_line, &symbol_name);

                chunks.push(AstChunk {
                    chunk_id: id,
                    file_path: file_path.to_string(),
                    language: lang,
                    symbol_name,
                    kind,
                    start_line,
                    end_line,
                    start_col: line.find(trimmed).unwrap_or(0),
                    end_col: lines.get(end_line - 1).map(|l| l.len()).unwrap_or(0),
                    signature: trimmed.to_string(),
                    content: full_content.clone(),
                    parent_symbol: None,
                    dependencies: Self::extract_identifiers(&full_content),
                    estimated_tokens: (full_content.len() / 4).max(1),
                });

                i = end_line;
                continue;
            }

            i += 1;
        }

        chunks
    }

    fn chunk_svelte(file_path: &str, content: &str) -> Vec<AstChunk> {
        let mut chunks = Vec::new();
        // Separate <script>, <template>, and <style>
        if let Some(script_start) = content.find("<script") {
            if let Some(script_end) = content.find("</script>") {
                let script_content = &content[script_start..script_end + 9];
                let sub_chunks = Self::chunk_typescript(file_path, script_content, SupportedLanguage::TypeScript);
                chunks.extend(sub_chunks);
            }
        }

        let id = Self::compute_chunk_id(file_path, 1, content.lines().count(), "svelte_component");
        chunks.push(AstChunk {
            chunk_id: id,
            file_path: file_path.to_string(),
            language: SupportedLanguage::Svelte,
            symbol_name: "SvelteComponent".to_string(),
            kind: AstChunkKind::Class,
            start_line: 1,
            end_line: content.lines().count().max(1),
            start_col: 0,
            end_col: 0,
            signature: "<script> ... </script>".to_string(),
            content: content.to_string(),
            parent_symbol: None,
            dependencies: Vec::new(),
            estimated_tokens: (content.len() / 4).max(1),
        });

        chunks
    }

    fn chunk_json(file_path: &str, content: &str) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let id = Self::compute_chunk_id(file_path, 1, lines.len(), "json_root");
        vec![AstChunk {
            chunk_id: id,
            file_path: file_path.to_string(),
            language: SupportedLanguage::Json,
            symbol_name: "root".to_string(),
            kind: AstChunkKind::JsonBlock,
            start_line: 1,
            end_line: lines.len().max(1),
            start_col: 0,
            end_col: lines.last().map(|l| l.len()).unwrap_or(0),
            signature: "{}".to_string(),
            content: content.to_string(),
            parent_symbol: None,
            dependencies: Vec::new(),
            estimated_tokens: (content.len() / 4).max(1),
        }]
    }

    fn chunk_toml(file_path: &str, content: &str) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let mut chunks = Vec::new();
        let mut current_section = "root".to_string();
        let mut section_start = 1;
        let mut section_lines: Vec<&str> = Vec::new();

        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                if !section_lines.is_empty() {
                    let end_line = idx;
                    let text = section_lines.join("\n");
                    let id = Self::compute_chunk_id(file_path, section_start, end_line, &current_section);
                    chunks.push(AstChunk {
                        chunk_id: id,
                        file_path: file_path.to_string(),
                        language: SupportedLanguage::Toml,
                        symbol_name: current_section.clone(),
                        kind: AstChunkKind::TomlSection,
                        start_line: section_start,
                        end_line,
                        start_col: 0,
                        end_col: section_lines.last().map(|l| l.len()).unwrap_or(0),
                        signature: format!("[{}]", current_section),
                        content: text.clone(),
                        parent_symbol: None,
                        dependencies: Vec::new(),
                        estimated_tokens: (text.len() / 4).max(1),
                    });
                    section_lines.clear();
                }
                current_section = trimmed.trim_matches(&['[', ']'][..]).to_string();
                section_start = idx + 1;
            }
            section_lines.push(*line);
        }

        if !section_lines.is_empty() {
            let end_line = lines.len();
            let text = section_lines.join("\n");
            let id = Self::compute_chunk_id(file_path, section_start, end_line, &current_section);
            chunks.push(AstChunk {
                chunk_id: id,
                file_path: file_path.to_string(),
                language: SupportedLanguage::Toml,
                symbol_name: current_section.clone(),
                kind: AstChunkKind::TomlSection,
                start_line: section_start,
                end_line,
                start_col: 0,
                end_col: section_lines.last().map(|l| l.len()).unwrap_or(0),
                signature: format!("[{}]", current_section),
                content: text.clone(),
                parent_symbol: None,
                dependencies: Vec::new(),
                estimated_tokens: (text.len() / 4).max(1),
            });
        }

        chunks
    }

    fn chunk_fallback(file_path: &str, content: &str) -> Vec<AstChunk> {
        let lines: Vec<&str> = content.lines().collect();
        let id = Self::compute_chunk_id(file_path, 1, lines.len(), "raw");
        vec![AstChunk {
            chunk_id: id,
            file_path: file_path.to_string(),
            language: SupportedLanguage::Unknown,
            symbol_name: "raw".to_string(),
            kind: AstChunkKind::Other,
            start_line: 1,
            end_line: lines.len().max(1),
            start_col: 0,
            end_col: lines.last().map(|l| l.len()).unwrap_or(0),
            signature: "".to_string(),
            content: content.to_string(),
            parent_symbol: None,
            dependencies: Vec::new(),
            estimated_tokens: (content.len() / 4).max(1),
        }]
    }

    // Helpers
    fn is_rust_declaration(line: &str) -> bool {
        line.starts_with("pub fn ")
            || line.starts_with("fn ")
            || line.starts_with("pub async fn ")
            || line.starts_with("async fn ")
            || line.starts_with("pub struct ")
            || line.starts_with("struct ")
            || line.starts_with("pub enum ")
            || line.starts_with("enum ")
            || line.starts_with("pub trait ")
            || line.starts_with("trait ")
            || line.starts_with("impl ")
    }

    fn parse_rust_decl_header(line: &str) -> (AstChunkKind, String, String) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let mut kind = AstChunkKind::TopLevelDeclaration;
        let mut symbol = "unknown".to_string();

        for (i, p) in parts.iter().enumerate() {
            match *p {
                "fn" => {
                    kind = AstChunkKind::Function;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.split('(').next().unwrap_or(next).to_string();
                    }
                    break;
                }
                "struct" => {
                    kind = AstChunkKind::Struct;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.trim_end_matches('{').to_string();
                    }
                    break;
                }
                "enum" => {
                    kind = AstChunkKind::Enum;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.trim_end_matches('{').to_string();
                    }
                    break;
                }
                "trait" => {
                    kind = AstChunkKind::Trait;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.trim_end_matches('{').to_string();
                    }
                    break;
                }
                "impl" => {
                    kind = AstChunkKind::Class;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = format!("impl_{}", next.trim_end_matches('{'));
                    }
                    break;
                }
                _ => {}
            }
        }

        let signature = line.split('{').next().unwrap_or(line).trim().to_string();
        (kind, symbol, signature)
    }

    fn is_ts_declaration(line: &str) -> bool {
        line.starts_with("export function ")
            || line.starts_with("function ")
            || line.starts_with("export class ")
            || line.starts_with("class ")
            || line.starts_with("export interface ")
            || line.starts_with("interface ")
            || line.starts_with("export type ")
            || line.starts_with("type ")
            || line.starts_with("export const ") && (line.contains("=>") || line.contains("function"))
    }

    fn parse_ts_decl_header(line: &str) -> (AstChunkKind, String, String) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let mut kind = AstChunkKind::TopLevelDeclaration;
        let mut symbol = "unknown".to_string();

        for (i, p) in parts.iter().enumerate() {
            match *p {
                "function" => {
                    kind = AstChunkKind::Function;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.split('(').next().unwrap_or(next).to_string();
                    }
                    break;
                }
                "class" => {
                    kind = AstChunkKind::Class;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.split('{').next().unwrap_or(next).to_string();
                    }
                    break;
                }
                "interface" => {
                    kind = AstChunkKind::Interface;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.split('{').next().unwrap_or(next).to_string();
                    }
                    break;
                }
                "type" => {
                    kind = AstChunkKind::TopLevelDeclaration;
                    if let Some(next) = parts.get(i + 1) {
                        symbol = next.split('=').next().unwrap_or(next).to_string();
                    }
                    break;
                }
                _ => {}
            }
        }

        let signature = line.split('{').next().unwrap_or(line).trim().to_string();
        (kind, symbol, signature)
    }

    fn extract_python_name(line: &str) -> String {
        let trimmed = line.trim();
        let without_kw = if let Some(s) = trimmed.strip_prefix("async def ") {
            s
        } else if let Some(s) = trimmed.strip_prefix("def ") {
            s
        } else if let Some(s) = trimmed.strip_prefix("class ") {
            s
        } else {
            trimmed
        };

        without_kw
            .split(&['(', ':', ' '][..])
            .next()
            .unwrap_or("unknown")
            .to_string()
    }

    fn extract_go_func_name(line: &str) -> String {
        line.trim()
            .trim_start_matches("func ")
            .split('(')
            .next()
            .unwrap_or("unknown")
            .trim()
            .to_string()
    }

    fn extract_go_type_name(line: &str) -> String {
        line.trim()
            .trim_start_matches("type ")
            .split_whitespace()
            .next()
            .unwrap_or("unknown")
            .to_string()
    }

    fn collect_braced_block(lines: &[&str], start_idx: usize) -> (usize, String) {
        let mut depth = 0;
        let mut end_idx = start_idx;
        let mut collected = Vec::new();
        let mut opened = false;

        for (idx, line) in lines.iter().enumerate().skip(start_idx) {
            collected.push(*line);
            end_idx = idx + 1;

            for ch in line.chars() {
                if ch == '{' {
                    depth += 1;
                    opened = true;
                } else if ch == '}' {
                    depth -= 1;
                }
            }

            if opened && depth == 0 {
                break;
            }
        }

        (end_idx, collected.join("\n"))
    }

    fn collect_parenthesized_block(lines: &[&str], start_idx: usize) -> (usize, String) {
        let mut depth = 0;
        let mut end_idx = start_idx;
        let mut collected = Vec::new();
        let mut opened = false;

        for (idx, line) in lines.iter().enumerate().skip(start_idx) {
            collected.push(*line);
            end_idx = idx + 1;

            for ch in line.chars() {
                if ch == '(' {
                    depth += 1;
                    opened = true;
                } else if ch == ')' {
                    depth -= 1;
                }
            }

            if opened && depth == 0 {
                break;
            }
        }

        (end_idx, collected.join("\n"))
    }

    fn extract_rust_imports(content: &str) -> Vec<String> {
        let mut set = HashSet::new();
        for line in content.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("use ") {
                let clean = rest.trim_end_matches(';');
                set.insert(clean.to_string());
            }
        }
        set.into_iter().collect()
    }

    fn extract_identifiers(content: &str) -> Vec<String> {
        let mut set = HashSet::new();
        for word in content.split(&[' ', '(', ')', '{', '}', '[', ']', ';', ',', '.', ':', '<', '>'][..]) {
            let trimmed = word.trim();
            if trimmed.len() > 2 && trimmed.chars().all(|c| c.is_alphanumeric() || c == '_') {
                set.insert(trimmed.to_string());
            }
        }
        set.into_iter().take(30).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rust_chunking_never_splits_function() {
        let code = r#"
use std::collections::HashMap;

pub fn calculate_total(a: i32, b: i32) -> i32 {
    let sum = a + b;
    sum * 2
}

pub struct User {
    pub name: String,
}
"#;
        let chunks = AstStructuralChunker::chunk_document("test.rs", code);
        assert!(!chunks.is_empty());

        let func_chunk = chunks.iter().find(|c| c.symbol_name == "calculate_total").unwrap();
        assert_eq!(func_chunk.kind, AstChunkKind::Function);
        assert!(func_chunk.content.contains("calculate_total"));
        assert!(func_chunk.content.contains("sum * 2"));

        let struct_chunk = chunks.iter().find(|c| c.symbol_name == "User").unwrap();
        assert_eq!(struct_chunk.kind, AstChunkKind::Struct);
    }
}
