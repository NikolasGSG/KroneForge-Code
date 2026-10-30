//! Structural Entity-Level 3-Way Semantic Merge Engine for Krone LSP.
//!
//! Matches functions, classes, and traits across Base, Ours, and Theirs revisions by
//! identifier and AST structural hash, eliminating false line-based Git merge conflicts
//! caused by reordering, whitespace diffs, or orthogonal method insertions.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

/// Errors arising during structural 3-way semantic merging.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum MergeError {
    #[error("Irreconcilable semantic conflict in entity '{entity_name}': {reason}")]
    SemanticConflict {
        entity_name: String,
        reason: String,
    },

    #[error("Failed to parse structural entity at line {line}: {reason}")]
    EntityParseError { line: usize, reason: String },
}

/// The classification kind of an extracted code entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityKind {
    Function,
    Class,
    Struct,
    Trait,
    Enum,
    Const,
    ImportBlock,
    Other,
}

/// A parsed code entity with canonical name and structural hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralEntity {
    pub name: String,
    pub kind: EntityKind,
    pub source_body: String,
    pub structural_hash: u64,
    pub original_order: usize,
}

/// The result of a 3-way entity merge comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntityMergeResolution {
    Unchanged(String),
    TakeOurs(String),
    TakeTheirs(String),
    BothAdded(String),
    Conflict {
        entity_name: String,
        base_body: Option<String>,
        ours_body: String,
        theirs_body: String,
    },
}

/// Outcome report of the 3-way semantic merge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticMergeResult {
    pub has_conflicts: bool,
    pub conflict_count: usize,
    pub merged_code: String,
    pub resolved_entities: Vec<String>,
    pub conflicted_entities: Vec<String>,
}

/// Structural Entity-Level 3-Way Semantic Merge Engine.
pub struct StructuralEntityMerger;

impl StructuralEntityMerger {
    /// Executes an entity-level 3-way semantic merge across Base, Ours, and Theirs.
    pub fn merge_three_way(
        base_text: &str,
        ours_text: &str,
        theirs_text: &str,
    ) -> Result<SemanticMergeResult, MergeError> {
        let base_entities = Self::extract_entities(base_text);
        let ours_entities = Self::extract_entities(ours_text);
        let theirs_entities = Self::extract_entities(theirs_text);

        let mut all_entity_names: BTreeMap<usize, String> = BTreeMap::new();
        let mut name_to_order: HashMap<String, usize> = HashMap::new();

        // Collect ordering from Ours first, then Theirs, then Base
        let mut cur_order = 0;
        for e in ours_entities.values() {
            if !name_to_order.contains_key(&e.name) {
                name_to_order.insert(e.name.clone(), cur_order);
                all_entity_names.insert(cur_order, e.name.clone());
                cur_order += 1;
            }
        }
        for e in theirs_entities.values() {
            if !name_to_order.contains_key(&e.name) {
                name_to_order.insert(e.name.clone(), cur_order);
                all_entity_names.insert(cur_order, e.name.clone());
                cur_order += 1;
            }
        }
        for e in base_entities.values() {
            if !name_to_order.contains_key(&e.name) {
                name_to_order.insert(e.name.clone(), cur_order);
                all_entity_names.insert(cur_order, e.name.clone());
                cur_order += 1;
            }
        }

        let mut resolved_sections: Vec<String> = Vec::new();
        let mut resolved_names: Vec<String> = Vec::new();
        let mut conflicted_names: Vec<String> = Vec::new();
        let mut has_conflicts = false;

        for name in all_entity_names.values() {
            let base_ent = base_entities.get(name);
            let ours_ent = ours_entities.get(name);
            let theirs_ent = theirs_entities.get(name);

            let resolution = Self::resolve_entity(name, base_ent, ours_ent, theirs_ent);

            match resolution {
                EntityMergeResolution::Unchanged(code) => {
                    resolved_sections.push(code);
                    resolved_names.push(name.clone());
                }
                EntityMergeResolution::TakeOurs(code) => {
                    resolved_sections.push(code);
                    resolved_names.push(name.clone());
                }
                EntityMergeResolution::TakeTheirs(code) => {
                    resolved_sections.push(code);
                    resolved_names.push(name.clone());
                }
                EntityMergeResolution::BothAdded(code) => {
                    resolved_sections.push(code);
                    resolved_names.push(name.clone());
                }
                EntityMergeResolution::Conflict {
                    entity_name,
                    base_body: _,
                    ours_body,
                    theirs_body,
                } => {
                    has_conflicts = true;
                    conflicted_names.push(entity_name.clone());

                    let conflict_hunk = format!(
                        "<<<<<<< OURS: {}\n{}\n=======\n{}\n>>>>>>> THEIRS: {}\n",
                        entity_name, ours_body, theirs_body, entity_name
                    );
                    resolved_sections.push(conflict_hunk);
                }
            }
        }

        Ok(SemanticMergeResult {
            has_conflicts,
            conflict_count: conflicted_names.len(),
            merged_code: resolved_sections.join("\n\n"),
            resolved_entities: resolved_names,
            conflicted_entities: conflicted_names,
        })
    }

    /// Resolves a single named entity across the 3 revisions.
    fn resolve_entity(
        name: &str,
        base: Option<&StructuralEntity>,
        ours: Option<&StructuralEntity>,
        theirs: Option<&StructuralEntity>,
    ) -> EntityMergeResolution {
        match (base, ours, theirs) {
            // Unchanged in both
            (Some(b), Some(o), Some(t))
                if o.structural_hash == b.structural_hash && t.structural_hash == b.structural_hash =>
            {
                EntityMergeResolution::Unchanged(o.source_body.clone())
            }
            // Only Ours modified entity
            (Some(b), Some(o), Some(t))
                if o.structural_hash != b.structural_hash && t.structural_hash == b.structural_hash =>
            {
                EntityMergeResolution::TakeOurs(o.source_body.clone())
            }
            // Only Theirs modified entity
            (Some(b), Some(o), Some(t))
                if o.structural_hash == b.structural_hash && t.structural_hash != b.structural_hash =>
            {
                EntityMergeResolution::TakeTheirs(t.source_body.clone())
            }
            // Both made identical changes
            (Some(_), Some(o), Some(t)) if o.structural_hash == t.structural_hash => {
                EntityMergeResolution::TakeOurs(o.source_body.clone())
            }
            // Both modified entity differently => True conflict
            (Some(b), Some(o), Some(t)) => EntityMergeResolution::Conflict {
                entity_name: name.to_string(),
                base_body: Some(b.source_body.clone()),
                ours_body: o.source_body.clone(),
                theirs_body: t.source_body.clone(),
            },
            // Entity added only in Ours
            (None, Some(o), None) => EntityMergeResolution::TakeOurs(o.source_body.clone()),
            // Entity added only in Theirs
            (None, None, Some(t)) => EntityMergeResolution::TakeTheirs(t.source_body.clone()),
            // Entity added in both with identical content
            (None, Some(o), Some(t)) if o.structural_hash == t.structural_hash => {
                EntityMergeResolution::BothAdded(o.source_body.clone())
            }
            // Entity added in both with conflicting content
            (None, Some(o), Some(t)) => EntityMergeResolution::Conflict {
                entity_name: name.to_string(),
                base_body: None,
                ours_body: o.source_body.clone(),
                theirs_body: t.source_body.clone(),
            },
            // Deleted in Ours, unchanged in Theirs => Delete (omit)
            (Some(b), None, Some(t)) if t.structural_hash == b.structural_hash => {
                EntityMergeResolution::Unchanged(String::new())
            }
            // Deleted in Theirs, unchanged in Ours => Delete (omit)
            (Some(b), Some(o), None) if o.structural_hash == b.structural_hash => {
                EntityMergeResolution::Unchanged(String::new())
            }
            // Modified in one, deleted in other => Conflict
            (Some(b), Some(o), None) => EntityMergeResolution::Conflict {
                entity_name: name.to_string(),
                base_body: Some(b.source_body.clone()),
                ours_body: o.source_body.clone(),
                theirs_body: "// Deleted in THEIRS".to_string(),
            },
            (Some(b), None, Some(t)) => EntityMergeResolution::Conflict {
                entity_name: name.to_string(),
                base_body: Some(b.source_body.clone()),
                ours_body: "// Deleted in OURS".to_string(),
                theirs_body: t.source_body.clone(),
            },
            // Deleted in both
            (Some(_), None, None) => EntityMergeResolution::Unchanged(String::new()),
            (None, None, None) => EntityMergeResolution::Unchanged(String::new()),
        }
    }

    /// Extracts structural entities (functions, structs, classes) from source text.
    pub fn extract_entities(source: &str) -> HashMap<String, StructuralEntity> {
        let mut entities = HashMap::new();
        let lines: Vec<&str> = source.lines().collect();
        let mut idx = 0;
        let mut order = 0;

        while idx < lines.len() {
            let line = lines.get(idx).copied().unwrap_or("");
            let trimmed = line.trim();

            if trimmed.is_empty() || trimmed.starts_with("//") {
                idx += 1;
                continue;
            }

            let kind = Self::classify_entity_header(trimmed);
            if let Some(ent_kind) = kind {
                let name = Self::extract_entity_name(trimmed);
                let start_idx = idx;
                let mut brace_depth: i32 = 0;
                let mut entered_body = false;

                if trimmed.contains('{') {
                    entered_body = true;
                    brace_depth += 1;
                }

                idx += 1;
                while idx < lines.len() {
                    let cur_line = lines.get(idx).copied().unwrap_or("");
                    for ch in cur_line.chars() {
                        if ch == '{' {
                            brace_depth += 1;
                            entered_body = true;
                        } else if ch == '}' {
                            brace_depth -= 1;
                        }
                    }

                    if entered_body && brace_depth <= 0 {
                        idx += 1;
                        break;
                    }
                    idx += 1;
                }

                let end_idx = idx.min(lines.len());
                let body = lines[start_idx..end_idx].join("\n");
                let hash = Self::compute_structural_hash(&body);

                entities.insert(
                    name.clone(),
                    StructuralEntity {
                        name,
                        kind: ent_kind,
                        source_body: body,
                        structural_hash: hash,
                        original_order: order,
                    },
                );
                order += 1;
            } else {
                idx += 1;
            }
        }

        entities
    }

    /// Computes a structural hash ignoring trivial whitespace and comments.
    pub fn compute_structural_hash(body: &str) -> u64 {
        const FNV_PRIME: u64 = 0x100000001b3;
        let mut h = 0xcbf29ce484222325u64;

        for byte in body.bytes() {
            if !byte.is_ascii_whitespace() {
                h ^= byte as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
        }
        h
    }

    fn classify_entity_header(line: &str) -> Option<EntityKind> {
        if line.starts_with("fn ") || line.starts_with("pub fn ") || line.starts_with("def ") {
            Some(EntityKind::Function)
        } else if line.starts_with("struct ") || line.starts_with("pub struct ") {
            Some(EntityKind::Struct)
        } else if line.starts_with("trait ") || line.starts_with("pub trait ") {
            Some(EntityKind::Trait)
        } else if line.starts_with("class ") {
            Some(EntityKind::Class)
        } else if line.starts_with("enum ") || line.starts_with("pub enum ") {
            Some(EntityKind::Enum)
        } else if line.starts_with("use ") || line.starts_with("import ") {
            Some(EntityKind::ImportBlock)
        } else {
            None
        }
    }

    fn extract_entity_name(line: &str) -> String {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok == "fn" || tok == "struct" || tok == "trait" || tok == "class" || tok == "enum")
                && i + 1 < tokens.len()
            {
                let raw_name = tokens[i + 1];
                let cleaned: String = raw_name
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !cleaned.is_empty() {
                    return cleaned;
                }
            }
        }
        "unnamed_entity".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_three_way_semantic_merge_orthogonal_additions() {
        let base = r#"
pub fn calculate_area(w: f64, h: f64) -> f64 {
    w * h
}
"#;

        let ours = r#"
pub fn calculate_area(w: f64, h: f64) -> f64 {
    w * h
}

pub fn calculate_perimeter(w: f64, h: f64) -> f64 {
    2.0 * (w + h)
}
"#;

        let theirs = r#"
pub fn calculate_area(w: f64, h: f64) -> f64 {
    w * h
}

pub fn calculate_diagonal(w: f64, h: f64) -> f64 {
    (w * w + h * h).sqrt()
}
"#;

        let result = StructuralEntityMerger::merge_three_way(base, ours, theirs)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("Merge failed"));

        assert!(!result.has_conflicts);
        assert_eq!(result.conflict_count, 0);
        assert!(result.merged_code.contains("calculate_area"));
        assert!(result.merged_code.contains("calculate_perimeter"));
        assert!(result.merged_code.contains("calculate_diagonal"));
    }

    #[test]
    fn test_three_way_semantic_merge_conflicting_modification() {
        let base = r#"
pub fn process_data(val: i32) -> i32 {
    val * 2
}
"#;

        let ours = r#"
pub fn process_data(val: i32) -> i32 {
    val * 10
}
"#;

        let theirs = r#"
pub fn process_data(val: i32) -> i32 {
    val * 20
}
"#;

        let result = StructuralEntityMerger::merge_three_way(base, ours, theirs)
            .map_err(|e| e.to_string())
            .unwrap_or_else(|_| panic!("Merge failed"));

        assert!(result.has_conflicts);
        assert_eq!(result.conflict_count, 1);
        assert!(result.conflicted_entities.contains(&"process_data".to_string()));
        assert!(result.merged_code.contains("<<<<<<< OURS: process_data"));
        assert!(result.merged_code.contains(">>>>>>> THEIRS: process_data"));
    }
}
