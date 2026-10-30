pub mod hunk_parser;
pub mod native_engine;
pub mod shadow_branch;
pub mod virtual_staging;

pub use hunk_parser::{DiffLine, DiffLineKind, HunkParser, ParsedFileDiff, ParsedHunk};
pub use native_engine::{GitBranchInfo, GitFileStatus, GitStatusSummary, NativeGitEngine};
pub use shadow_branch::{MergeReport, ShadowBranchInfo, ShadowBranchManager};
pub use virtual_staging::{
    ApplyResult, VirtualFileEntry, VirtualFileStatus, VirtualStagingArea, VirtualStagingSummary,
};
