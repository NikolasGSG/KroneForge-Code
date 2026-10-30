use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeculativeRole {
    UnchangedPrefix,
    MutatingFocus,
    UnchangedSuffix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativeBlock {
    pub index: usize,
    pub role: SpeculativeRole,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
    pub hash: String,
    pub is_accepted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeculativePlan {
    pub file_path: String,
    pub total_blocks: usize,
    pub prefix_tokens_speculated: usize,
    pub suffix_tokens_speculated: usize,
    pub blocks: Vec<SpeculativeBlock>,
}

pub struct SpeculativeChunkEngine;

impl SpeculativeChunkEngine {
    fn hash_block(content: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        hex::encode(hasher.finalize())
    }

    /// Decomposes file into speculative prefix, target edit region, and speculative suffix blocks.
    pub fn plan_speculation(
        file_path: &str,
        original_content: &str,
        target_start_line: usize,
        target_end_line: usize,
    ) -> SpeculativePlan {
        let lines: Vec<&str> = original_content.lines().collect();
        let total_lines = lines.len();

        let mut blocks = Vec::new();
        let mut prefix_tokens = 0;
        let mut suffix_tokens = 0;

        // Block 1: Prefix (before target start)
        if target_start_line > 1 && !lines.is_empty() {
            let prefix_end_idx = (target_start_line - 1).min(total_lines);
            let prefix_content = lines[0..prefix_end_idx].join("\n");
            let hash = Self::hash_block(&prefix_content);
            prefix_tokens = prefix_content.len() / 4;

            blocks.push(SpeculativeBlock {
                index: 0,
                role: SpeculativeRole::UnchangedPrefix,
                start_line: 1,
                end_line: prefix_end_idx,
                content: prefix_content,
                hash,
                is_accepted: true,
            });
        }

        // Block 2: Mutating Focus (the region being rewritten)
        let focus_start_idx = target_start_line.saturating_sub(1).min(total_lines);
        let focus_end_idx = target_end_line.min(total_lines);
        if focus_start_idx < focus_end_idx {
            let focus_content = lines[focus_start_idx..focus_end_idx].join("\n");
            let hash = Self::hash_block(&focus_content);

            blocks.push(SpeculativeBlock {
                index: blocks.len(),
                role: SpeculativeRole::MutatingFocus,
                start_line: focus_start_idx + 1,
                end_line: focus_end_idx,
                content: focus_content,
                hash,
                is_accepted: false,
            });
        }

        // Block 3: Suffix (after target end)
        if focus_end_idx < total_lines {
            let suffix_content = lines[focus_end_idx..total_lines].join("\n");
            let hash = Self::hash_block(&suffix_content);
            suffix_tokens = suffix_content.len() / 4;

            blocks.push(SpeculativeBlock {
                index: blocks.len(),
                role: SpeculativeRole::UnchangedSuffix,
                start_line: focus_end_idx + 1,
                end_line: total_lines,
                content: suffix_content,
                hash,
                is_accepted: false,
            });
        }

        SpeculativePlan {
            file_path: file_path.to_string(),
            total_blocks: blocks.len(),
            prefix_tokens_speculated: prefix_tokens,
            suffix_tokens_speculated: suffix_tokens,
            blocks,
        }
    }

    /// Evaluates incoming generated tokens against speculative suffix blocks.
    /// If the incoming generation converges onto the suffix text, accepts unchanged lines instantly.
    pub fn try_accept_speculative_suffix(
        plan: &mut SpeculativePlan,
        current_generated_output: &str,
    ) -> Option<usize> {
        let suffix_block = plan
            .blocks
            .iter_mut()
            .find(|b| b.role == SpeculativeRole::UnchangedSuffix)?;

        if suffix_block.is_accepted {
            return None;
        }

        let suffix_preview = if suffix_block.content.len() > 64 {
            &suffix_block.content[..64]
        } else {
            &suffix_block.content
        };

        if current_generated_output.ends_with(suffix_preview) {
            suffix_block.is_accepted = true;
            Some(suffix_block.end_line - suffix_block.start_line + 1)
        } else {
            None
        }
    }
}
