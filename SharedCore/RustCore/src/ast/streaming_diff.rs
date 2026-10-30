use crate::git::hunk_parser::{DiffLineKind, HunkParser, ParsedHunk};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecorationType {
    LineAdded,
    LineRemoved,
    LineModified,
    VirtualGhost,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineDecoration {
    pub line_number: usize,
    pub decoration_type: DecorationType,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GhostTextCursor {
    pub line: usize,
    pub column: usize,
    pub preview_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffFrameStats {
    pub total_lines_original: usize,
    pub total_lines_virtual: usize,
    pub insertions: usize,
    pub deletions: usize,
    pub generation_chars_total: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamingDiffFrame {
    pub file_path: String,
    pub frame_seq: u64,
    pub is_final: bool,
    pub hunks: Vec<ParsedHunk>,
    pub line_decorations: Vec<LineDecoration>,
    pub ghost_text_cursor: Option<GhostTextCursor>,
    pub stats: DiffFrameStats,
    pub timestamp_ms: u64,
}

pub struct StreamingDiffSession {
    pub file_path: String,
    pub original_text: String,
    pub current_virtual_text: String,
    pub frame_counter: u64,
    pub last_frame_time_ms: u64,
    pub min_frame_interval_ms: u64, // ~16ms for 60 FPS
}

impl StreamingDiffSession {
    pub fn new(file_path: String, original_text: String, min_frame_interval_ms: Option<u64>) -> Self {
        Self {
            file_path,
            original_text,
            current_virtual_text: String::new(),
            frame_counter: 0,
            last_frame_time_ms: 0,
            min_frame_interval_ms: min_frame_interval_ms.unwrap_or(16),
        }
    }

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    pub fn push_tokens(&mut self, token_chunk: &str) -> Option<StreamingDiffFrame> {
        self.current_virtual_text.push_str(token_chunk);
        let now = Self::now_ms();

        if now.saturating_sub(self.last_frame_time_ms) >= self.min_frame_interval_ms {
            self.last_frame_time_ms = now;
            Some(self.generate_frame(false, now))
        } else {
            None
        }
    }

    pub fn finalize(&mut self) -> StreamingDiffFrame {
        let now = Self::now_ms();
        self.generate_frame(true, now)
    }

    pub fn generate_frame(&mut self, is_final: bool, timestamp_ms: u64) -> StreamingDiffFrame {
        self.frame_counter += 1;

        let hunks = HunkParser::compute_myers_diff(
            &self.file_path,
            &self.original_text,
            &self.current_virtual_text,
        );

        let mut line_decorations = Vec::new();
        let mut insertions = 0;
        let mut deletions = 0;

        for hunk in &hunks {
            for dl in &hunk.lines {
                match dl.kind {
                    DiffLineKind::Insertion => {
                        insertions += 1;
                        if let Some(nl) = dl.new_line_num {
                            line_decorations.push(LineDecoration {
                                line_number: nl,
                                decoration_type: DecorationType::LineAdded,
                                content: dl.content.clone(),
                            });
                        }
                    }
                    DiffLineKind::Deletion => {
                        deletions += 1;
                        if let Some(ol) = dl.old_line_num {
                            line_decorations.push(LineDecoration {
                                line_number: ol,
                                decoration_type: DecorationType::LineRemoved,
                                content: dl.content.clone(),
                            });
                        }
                    }
                    DiffLineKind::Context => {}
                }
            }
        }

        let orig_line_count = self.original_text.lines().count();
        let virt_line_count = self.current_virtual_text.lines().count();

        let ghost_text_cursor = if !is_final {
            let last_line = self.current_virtual_text.lines().last().unwrap_or("");
            Some(GhostTextCursor {
                line: virt_line_count.max(1),
                column: last_line.len(),
                preview_text: last_line.to_string(),
            })
        } else {
            None
        };

        let stats = DiffFrameStats {
            total_lines_original: orig_line_count,
            total_lines_virtual: virt_line_count,
            insertions,
            deletions,
            generation_chars_total: self.current_virtual_text.len(),
        };

        StreamingDiffFrame {
            file_path: self.file_path.clone(),
            frame_seq: self.frame_counter,
            is_final,
            hunks,
            line_decorations,
            ghost_text_cursor,
            stats,
            timestamp_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_streaming_diff_60fps_session() {
        let original = "fn main() {\n    println!(\"hello\");\n}\n";
        let mut session = StreamingDiffSession::new("main.rs".to_string(), original.to_string(), Some(0));

        let frame1 = session.push_tokens("fn main() {\n    let x = 42;\n");
        assert!(frame1.is_some());

        let frame_final = session.finalize();
        assert!(frame_final.is_final);
        assert!(!frame_final.hunks.is_empty());
    }
}
