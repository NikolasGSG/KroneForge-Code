use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TabToJumpTarget {
    pub current_file: String,
    pub current_line: usize,
    pub target_file: String,
    pub target_line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TabToJumpIndicatorResult {
    pub should_jump: bool,
    pub is_cross_file: bool,
    pub line_distance: usize,
    pub gutter_badge_text: String,
    pub display_label: String,
}

pub struct TabToJumpCalculator;

impl TabToJumpCalculator {
    pub fn calculate(target: &TabToJumpTarget) -> TabToJumpIndicatorResult {
        let is_cross_file = target.current_file != target.target_file;
        let line_distance = (target.current_line as isize - target.target_line as isize).unsigned_abs();

        let should_jump = is_cross_file || line_distance >= 5;

        let gutter_badge_text = if is_cross_file {
            "FILE ->".to_string()
        } else if target.target_line > target.current_line {
            format!("+{} v", line_distance)
        } else if target.target_line < target.current_line {
            format!("-{} ^", line_distance)
        } else {
            "".to_string()
        };

        let display_label = if is_cross_file {
            format!("Tab to Jump -> {}:{}", target.target_file, target.target_line)
        } else if should_jump {
            format!("Tab to Jump -> Line {} ({} lines)", target.target_line, line_distance)
        } else {
            "Inline Next-Edit".to_string()
        };

        TabToJumpIndicatorResult {
            should_jump,
            is_cross_file,
            line_distance,
            gutter_badge_text,
            display_label,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tab_to_jump_near_vs_distant() {
        let near = TabToJumpTarget {
            current_file: "main.rs".to_string(),
            current_line: 10,
            target_file: "main.rs".to_string(),
            target_line: 12,
        };
        let res_near = TabToJumpCalculator::calculate(&near);
        assert!(!res_near.should_jump);

        let distant = TabToJumpTarget {
            current_file: "main.rs".to_string(),
            current_line: 10,
            target_file: "main.rs".to_string(),
            target_line: 55,
        };
        let res_distant = TabToJumpCalculator::calculate(&distant);
        assert!(res_distant.should_jump);
        assert_eq!(res_distant.line_distance, 45);

        let cross_file = TabToJumpTarget {
            current_file: "main.rs".to_string(),
            current_line: 10,
            target_file: "lib.rs".to_string(),
            target_line: 10,
        };
        let res_cross = TabToJumpCalculator::calculate(&cross_file);
        assert!(res_cross.should_jump);
        assert!(res_cross.is_cross_file);
    }
}
