//! LSP Semantic Token Provider and High-Fidelity AST Highlight Engine.
//! Feature 42: Computes semantic token legends and delta-encoded token matrices
//! providing rich multi-language syntactic highlighting.

use tower_lsp::lsp_types::*;

/// Represents an unencoded absolute token prior to delta conversion.
#[derive(Debug, Clone)]
pub struct RawToken {
    pub line: u32,
    pub start_col: u32,
    pub length: u32,
    pub token_type_index: u32,
    pub token_modifiers_bitmask: u32,
}

pub struct SemanticTokensEngine;

impl SemanticTokensEngine {
    /// Constructs standard LSP semantic tokens legend.
    pub fn get_legend() -> SemanticTokensLegend {
        let token_types = vec![
            SemanticTokenType::NAMESPACE,
            SemanticTokenType::TYPE,
            SemanticTokenType::CLASS,
            SemanticTokenType::ENUM,
            SemanticTokenType::INTERFACE,
            SemanticTokenType::STRUCT,
            SemanticTokenType::TYPE_PARAMETER,
            SemanticTokenType::PARAMETER,
            SemanticTokenType::VARIABLE,
            SemanticTokenType::PROPERTY,
            SemanticTokenType::ENUM_MEMBER,
            SemanticTokenType::FUNCTION,
            SemanticTokenType::METHOD,
            SemanticTokenType::MACRO,
            SemanticTokenType::KEYWORD,
            SemanticTokenType::MODIFIER,
            SemanticTokenType::COMMENT,
            SemanticTokenType::STRING,
            SemanticTokenType::NUMBER,
            SemanticTokenType::OPERATOR,
        ];

        let token_modifiers = vec![
            SemanticTokenModifier::DECLARATION,
            SemanticTokenModifier::DEFINITION,
            SemanticTokenModifier::READONLY,
            SemanticTokenModifier::STATIC,
            SemanticTokenModifier::DEPRECATED,
            SemanticTokenModifier::ABSTRACT,
            SemanticTokenModifier::ASYNC,
            SemanticTokenModifier::MODIFICATION,
            SemanticTokenModifier::DOCUMENTATION,
            SemanticTokenModifier::DEFAULT_LIBRARY,
        ];

        SemanticTokensLegend {
            token_types,
            token_modifiers,
        }
    }

    /// Converts absolute tokens into LSP 5-tuple delta-encoded format:
    /// [deltaLine, deltaStartChar, length, tokenType, tokenModifiers]
    pub fn encode_tokens(mut raw_tokens: Vec<RawToken>) -> Vec<SemanticToken> {
        raw_tokens.sort_by(|a, b| {
            if a.line != b.line {
                a.line.cmp(&b.line)
            } else {
                a.start_col.cmp(&b.start_col)
            }
        });

        let mut encoded = Vec::with_capacity(raw_tokens.len());
        let mut prev_line = 0;
        let mut prev_col = 0;

        for (i, tok) in raw_tokens.iter().enumerate() {
            let delta_line = if i == 0 { tok.line } else { tok.line - prev_line };
            let delta_start = if i == 0 || delta_line > 0 {
                tok.start_col
            } else {
                tok.start_col - prev_col
            };

            encoded.push(SemanticToken {
                delta_line,
                delta_start,
                length: tok.length,
                token_type: tok.token_type_index,
                token_modifiers_bitset: tok.token_modifiers_bitmask,
            });

            prev_line = tok.line;
            prev_col = tok.start_col;
        }

        encoded
    }

    /// Computes semantic tokens for a given document content.
    pub fn compute_tokens(content: &str, _language_id: &str) -> SemanticTokens {
        let mut raw_tokens = Vec::new();

        for (line_idx, line) in content.lines().enumerate() {
            let line_no = line_idx as u32;
            let mut col = 0;
            let chars: Vec<char> = line.chars().collect();

            while col < chars.len() {
                // Skip whitespace
                if chars[col].is_whitespace() {
                    col += 1;
                    continue;
                }

                // Check for single-line comments
                if col + 1 < chars.len() && chars[col] == '/' && chars[col + 1] == '/' {
                    let len = (chars.len() - col) as u32;
                    raw_tokens.push(RawToken {
                        line: line_no,
                        start_col: col as u32,
                        length: len,
                        token_type_index: 16, // COMMENT
                        token_modifiers_bitmask: 0,
                    });
                    break;
                }

                if chars[col] == '#' {
                    let len = (chars.len() - col) as u32;
                    raw_tokens.push(RawToken {
                        line: line_no,
                        start_col: col as u32,
                        length: len,
                        token_type_index: 16, // COMMENT
                        token_modifiers_bitmask: 0,
                    });
                    break;
                }

                // Identify identifiers or keywords
                if chars[col].is_alphabetic() || chars[col] == '_' {
                    let start = col;
                    while col < chars.len() && (chars[col].is_alphanumeric() || chars[col] == '_') {
                        col += 1;
                    }
                    let word: String = chars[start..col].iter().collect();
                    let len = (col - start) as u32;

                    let (token_type_idx, modifier_mask) = match word.as_str() {
                        "fn" | "def" | "function" => (14, 1),      // KEYWORD + DECLARATION
                        "async" | "await" => (14, 64),              // KEYWORD + ASYNC
                        "class" | "struct" | "interface" => (14, 1),// KEYWORD + DECLARATION
                        "pub" | "export" | "let" | "const" => (15, 0), // MODIFIER
                        "import" | "from" | "use" => (14, 0),       // KEYWORD
                        "return" | "if" | "else" | "match" => (14, 0), // KEYWORD
                        _ => {
                            // Check if next non-space char is '(' => Function call
                            let mut lookahead = col;
                            while lookahead < chars.len() && chars[lookahead].is_whitespace() {
                                lookahead += 1;
                            }
                            if lookahead < chars.len() && chars[lookahead] == '(' {
                                (11, 0) // FUNCTION
                            } else if word.chars().next().is_some_and(|c| c.is_uppercase()) {
                                (1, 0)  // TYPE
                            } else {
                                (8, 0)  // VARIABLE
                            }
                        }
                    };

                    raw_tokens.push(RawToken {
                        line: line_no,
                        start_col: start as u32,
                        length: len,
                        token_type_index: token_type_idx,
                        token_modifiers_bitmask: modifier_mask,
                    });
                    continue;
                }

                // Check numbers
                if chars[col].is_ascii_digit() {
                    let start = col;
                    while col < chars.len() && (chars[col].is_ascii_alphanumeric() || chars[col] == '.') {
                        col += 1;
                    }
                    raw_tokens.push(RawToken {
                        line: line_no,
                        start_col: start as u32,
                        length: (col - start) as u32,
                        token_type_index: 18, // NUMBER
                        token_modifiers_bitmask: 0,
                    });
                    continue;
                }

                // Check string literals
                if chars[col] == '"' || chars[col] == '\'' {
                    let quote = chars[col];
                    let start = col;
                    col += 1;
                    while col < chars.len() && chars[col] != quote {
                        if chars[col] == '\\' && col + 1 < chars.len() {
                            col += 2;
                        } else {
                            col += 1;
                        }
                    }
                    if col < chars.len() {
                        col += 1; // Include closing quote
                    }
                    raw_tokens.push(RawToken {
                        line: line_no,
                        start_col: start as u32,
                        length: (col - start) as u32,
                        token_type_index: 17, // STRING
                        token_modifiers_bitmask: 0,
                    });
                    continue;
                }

                // Operator
                if !chars[col].is_whitespace() {
                    raw_tokens.push(RawToken {
                        line: line_no,
                        start_col: col as u32,
                        length: 1,
                        token_type_index: 19, // OPERATOR
                        token_modifiers_bitmask: 0,
                    });
                }
                col += 1;
            }
        }

        let encoded = Self::encode_tokens(raw_tokens);
        SemanticTokens {
            result_id: None,
            data: encoded,
        }
    }
}
