use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffLineKind {
    Context,
    Insertion,
    Deletion,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub content: String,
    pub old_line_num: Option<usize>,
    pub new_line_num: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedHunk {
    pub id: String,
    pub old_start: usize,
    pub old_lines: usize,
    pub new_start: usize,
    pub new_lines: usize,
    pub header: String,
    pub lines: Vec<DiffLine>,
    pub is_staged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedFileDiff {
    pub old_path: String,
    pub new_path: String,
    pub hunks: Vec<ParsedHunk>,
}

pub struct HunkParser;

impl HunkParser {
    pub fn compute_hunk_id(file_path: &str, old_start: usize, new_start: usize, content_summary: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(file_path.as_bytes());
        hasher.update(b":");
        hasher.update(&old_start.to_le_bytes());
        hasher.update(b":");
        hasher.update(&new_start.to_le_bytes());
        hasher.update(b":");
        hasher.update(content_summary.as_bytes());
        hex::encode(hasher.finalize())[..16].to_string()
    }

    pub fn parse_unified_diff(diff_str: &str) -> Vec<ParsedFileDiff> {
        let mut files = Vec::new();
        let mut current_file: Option<ParsedFileDiff> = None;
        let mut current_hunk: Option<ParsedHunk> = None;

        let mut old_line_counter = 0;
        let mut new_line_counter = 0;

        for line in diff_str.lines() {
            if line.starts_with("diff --git ") {
                if let Some(hunk) = current_hunk.take() {
                    if let Some(ref mut file) = current_file {
                        file.hunks.push(hunk);
                    }
                }
                if let Some(file) = current_file.take() {
                    files.push(file);
                }

                let parts: Vec<&str> = line.split_whitespace().collect();
                let (old_p, new_p) = if parts.len() >= 4 {
                    (
                        parts[2].trim_start_matches("a/").to_string(),
                        parts[3].trim_start_matches("b/").to_string(),
                    )
                } else {
                    ("unknown".to_string(), "unknown".to_string())
                };

                current_file = Some(ParsedFileDiff {
                    old_path: old_p,
                    new_path: new_p,
                    hunks: Vec::new(),
                });
            } else if line.starts_with("--- ") {
                if let Some(ref mut file) = current_file {
                    let path = line.trim_start_matches("--- ").trim();
                    file.old_path = path.trim_start_matches("a/").to_string();
                }
            } else if line.starts_with("+++ ") {
                if let Some(ref mut file) = current_file {
                    let path = line.trim_start_matches("+++ ").trim();
                    file.new_path = path.trim_start_matches("b/").to_string();
                }
            } else if line.starts_with("@@ ") {
                if let Some(hunk) = current_hunk.take() {
                    if let Some(ref mut file) = current_file {
                        file.hunks.push(hunk);
                    }
                }

                if let Some((old_start, old_len, new_start, new_len)) = Self::parse_hunk_header(line) {
                    old_line_counter = old_start;
                    new_line_counter = new_start;

                    let file_ref = current_file.as_ref().map(|f| f.new_path.as_str()).unwrap_or("unknown");
                    let id = Self::compute_hunk_id(file_ref, old_start, new_start, line);

                    current_hunk = Some(ParsedHunk {
                        id,
                        old_start,
                        old_lines: old_len,
                        new_start,
                        new_lines: new_len,
                        header: line.to_string(),
                        lines: Vec::new(),
                        is_staged: true,
                    });
                }
            } else if let Some(ref mut hunk) = current_hunk {
                if let Some(first_char) = line.chars().next() {
                    let content = if line.len() > 1 { &line[1..] } else { "" };
                    match first_char {
                        ' ' => {
                            hunk.lines.push(DiffLine {
                                kind: DiffLineKind::Context,
                                content: content.to_string(),
                                old_line_num: Some(old_line_counter),
                                new_line_num: Some(new_line_counter),
                            });
                            old_line_counter += 1;
                            new_line_counter += 1;
                        }
                        '+' => {
                            hunk.lines.push(DiffLine {
                                kind: DiffLineKind::Insertion,
                                content: content.to_string(),
                                old_line_num: None,
                                new_line_num: Some(new_line_counter),
                            });
                            new_line_counter += 1;
                        }
                        '-' => {
                            hunk.lines.push(DiffLine {
                                kind: DiffLineKind::Deletion,
                                content: content.to_string(),
                                old_line_num: Some(old_line_counter),
                                new_line_num: None,
                            });
                            old_line_counter += 1;
                        }
                        '\\' => {
                            // "\ No newline at end of file"
                        }
                        _ => {}
                    }
                }
            }
        }

        if let Some(hunk) = current_hunk.take() {
            if let Some(ref mut file) = current_file {
                file.hunks.push(hunk);
            }
        }
        if let Some(file) = current_file.take() {
            files.push(file);
        }

        files
    }

    fn parse_hunk_header(header: &str) -> Option<(usize, usize, usize, usize)> {
        // Example: @@ -10,4 +10,6 @@
        let trimmed = header.trim();
        let parts: Vec<&str> = trimmed.split("@@").collect();
        if parts.len() < 2 {
            return None;
        }

        let coord_part = parts[1].trim();
        let coords: Vec<&str> = coord_part.split_whitespace().collect();
        if coords.len() < 2 {
            return None;
        }

        let old_str = coords[0].trim_start_matches('-');
        let new_str = coords[1].trim_start_matches('+');

        let (old_start, old_len) = Self::parse_coord_pair(old_str);
        let (new_start, new_len) = Self::parse_coord_pair(new_str);

        Some((old_start, old_len, new_start, new_len))
    }

    fn parse_coord_pair(pair: &str) -> (usize, usize) {
        let parts: Vec<&str> = pair.split(',').collect();
        let start = parts[0].parse::<usize>().unwrap_or(1);
        let len = if parts.len() > 1 {
            parts[1].parse::<usize>().unwrap_or(1)
        } else {
            1
        };
        (start, len)
    }

    /// Computes line-by-line Myers diff between two strings.
    pub fn compute_myers_diff(file_path: &str, old_text: &str, new_text: &str) -> Vec<ParsedHunk> {
        let old_lines: Vec<&str> = old_text.lines().collect();
        let new_lines: Vec<&str> = new_text.lines().collect();

        let n = old_lines.len();
        let m = new_lines.len();

        if old_text == new_text {
            return Vec::new();
        }

        // Standard Dynamic Programming / LCS edit graph
        let mut dp = vec![vec![0usize; m + 1]; n + 1];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                if old_lines[i] == new_lines[j] {
                    dp[i][j] = 1 + dp[i + 1][j + 1];
                } else {
                    dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
                }
            }
        }

        let mut diff_lines = Vec::new();
        let mut i = 0;
        let mut j = 0;

        while i < n && j < m {
            if old_lines[i] == new_lines[j] {
                diff_lines.push(DiffLine {
                    kind: DiffLineKind::Context,
                    content: old_lines[i].to_string(),
                    old_line_num: Some(i + 1),
                    new_line_num: Some(j + 1),
                });
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                diff_lines.push(DiffLine {
                    kind: DiffLineKind::Deletion,
                    content: old_lines[i].to_string(),
                    old_line_num: Some(i + 1),
                    new_line_num: None,
                });
                i += 1;
            } else {
                diff_lines.push(DiffLine {
                    kind: DiffLineKind::Insertion,
                    content: new_lines[j].to_string(),
                    old_line_num: None,
                    new_line_num: Some(j + 1),
                });
                j += 1;
            }
        }

        while i < n {
            diff_lines.push(DiffLine {
                kind: DiffLineKind::Deletion,
                content: old_lines[i].to_string(),
                old_line_num: Some(i + 1),
                new_line_num: None,
            });
            i += 1;
        }

        while j < m {
            diff_lines.push(DiffLine {
                kind: DiffLineKind::Insertion,
                content: new_lines[j].to_string(),
                old_line_num: None,
                new_line_num: Some(j + 1),
            });
            j += 1;
        }

        // Group into hunks with context window of 3 lines
        Self::group_diff_lines_into_hunks(file_path, diff_lines)
    }

    fn group_diff_lines_into_hunks(file_path: &str, lines: Vec<DiffLine>) -> Vec<ParsedHunk> {
        let mut hunks = Vec::new();
        let total = lines.len();
        let mut idx = 0;

        while idx < total {
            // Find next change
            while idx < total && lines[idx].kind == DiffLineKind::Context {
                idx += 1;
            }

            if idx >= total {
                break;
            }

            let hunk_start = idx.saturating_sub(3);
            let mut hunk_end = idx;

            let mut context_count = 0;
            while hunk_end < total {
                if lines[hunk_end].kind == DiffLineKind::Context {
                    context_count += 1;
                    if context_count > 6 {
                        hunk_end = hunk_end.saturating_sub(3);
                        break;
                    }
                } else {
                    context_count = 0;
                }
                hunk_end += 1;
            }

            let hunk_slice = lines[hunk_start..hunk_end].to_vec();

            let mut old_count = 0;
            let mut new_count = 0;
            let mut old_start = 1;
            let mut new_start = 1;

            let mut found_old_start = false;
            let mut found_new_start = false;

            for l in &hunk_slice {
                match l.kind {
                    DiffLineKind::Context => {
                        if !found_old_start && l.old_line_num.is_some() {
                            old_start = l.old_line_num.unwrap();
                            found_old_start = true;
                        }
                        if !found_new_start && l.new_line_num.is_some() {
                            new_start = l.new_line_num.unwrap();
                            found_new_start = true;
                        }
                        old_count += 1;
                        new_count += 1;
                    }
                    DiffLineKind::Deletion => {
                        if !found_old_start && l.old_line_num.is_some() {
                            old_start = l.old_line_num.unwrap();
                            found_old_start = true;
                        }
                        old_count += 1;
                    }
                    DiffLineKind::Insertion => {
                        if !found_new_start && l.new_line_num.is_some() {
                            new_start = l.new_line_num.unwrap();
                            found_new_start = true;
                        }
                        new_count += 1;
                    }
                }
            }

            let header = format!("@@ -{},{} +{},{} @@", old_start, old_count, new_start, new_count);
            let id = Self::compute_hunk_id(file_path, old_start, new_start, &header);

            hunks.push(ParsedHunk {
                id,
                old_start,
                old_lines: old_count,
                new_start,
                new_lines: new_count,
                header,
                lines: hunk_slice,
                is_staged: true,
            });

            idx = hunk_end;
        }

        hunks
    }

    /// Reconstructs file content by selectively applying accepted hunks.
    pub fn apply_selected_hunks(
        original_text: &str,
        all_hunks: &[ParsedHunk],
        accepted_ids: &HashSet<String>,
    ) -> Result<String, String> {
        if all_hunks.is_empty() {
            return Ok(original_text.to_string());
        }

        let orig_lines: Vec<&str> = original_text.lines().collect();
        let mut result_lines: Vec<String> = Vec::new();
        let mut orig_cursor = 1; // 1-indexed line position

        for hunk in all_hunks {
            // Append unchanged lines before this hunk
            while orig_cursor < hunk.old_start && orig_cursor <= orig_lines.len() {
                result_lines.push(orig_lines[orig_cursor - 1].to_string());
                orig_cursor += 1;
            }

            let is_accepted = accepted_ids.contains(&hunk.id);

            if is_accepted {
                // Apply hunk insertions and skip deletions
                for dl in &hunk.lines {
                    match dl.kind {
                        DiffLineKind::Context => {
                            result_lines.push(dl.content.clone());
                            orig_cursor += 1;
                        }
                        DiffLineKind::Insertion => {
                            result_lines.push(dl.content.clone());
                        }
                        DiffLineKind::Deletion => {
                            orig_cursor += 1;
                        }
                    }
                }
            } else {
                // Keep original context and deleted lines, ignore insertions
                for dl in &hunk.lines {
                    match dl.kind {
                        DiffLineKind::Context | DiffLineKind::Deletion => {
                            result_lines.push(dl.content.clone());
                            orig_cursor += 1;
                        }
                        DiffLineKind::Insertion => {}
                    }
                }
            }
        }

        // Append remaining unchanged lines after all hunks
        while orig_cursor <= orig_lines.len() {
            result_lines.push(orig_lines[orig_cursor - 1].to_string());
            orig_cursor += 1;
        }

        let newline_sep = if original_text.contains("\r\n") { "\r\n" } else { "\n" };
        let mut final_content = result_lines.join(newline_sep);
        if original_text.ends_with('\n') {
            final_content.push_str(newline_sep);
        }

        Ok(final_content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_myers_diff_and_selective_hunk_application() {
        let original = "line 1\nline 2\nline 3\nline 4\nline 5\n";
        let modified = "line 1\nline 2 MODIFIED\nline 3\nline 4\nline 5 NEW\n";

        let hunks = HunkParser::compute_myers_diff("test.rs", original, modified);
        assert!(!hunks.is_empty());

        // Accept all hunks
        let all_ids: HashSet<String> = hunks.iter().map(|h| h.id.clone()).collect();
        let applied_all = HunkParser::apply_selected_hunks(original, &hunks, &all_ids).unwrap();
        assert_eq!(applied_all, modified);

        // Reject all hunks
        let empty_ids = HashSet::new();
        let applied_none = HunkParser::apply_selected_hunks(original, &hunks, &empty_ids).unwrap();
        assert_eq!(applied_none, original);
    }
}
