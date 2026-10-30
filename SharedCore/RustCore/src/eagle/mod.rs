//! EAGLE-2 Dynamic Context-Dependent Speculation Engine.
//!
//! Confidence-guided dynamic draft tree generation, tree-attention mask synthesis,
//! and global top-k pruning.

pub mod eagle2_draft_tree;

pub use eagle2_draft_tree::{
    Eagle2DraftTreeEngine, Eagle2TreeConfig, DraftNode, DraftTree, Eagle2TreeError,
};
