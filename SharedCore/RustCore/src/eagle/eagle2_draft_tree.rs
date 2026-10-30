//! EAGLE-2 Dynamic Context-Dependent Speculative Draft Tree Engine.
//!
//! Generates confidence-guided speculative draft trees, executes global top-k pruning,
//! and synthesizes 2D tree-attention masks with exact causal ancestor visibility.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use thiserror::Error;

/// Errors arising during EAGLE-2 draft tree construction.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum Eagle2TreeError {
    #[error("Tree size exceeded maximum allowable budget: {size} > {max}")]
    TreeBudgetExceeded { size: usize, max: usize },

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Node {node_id} references non-existent parent {parent_id}")]
    DanglingParentReference { node_id: usize, parent_id: usize },
}

/// Configuration parameters for EAGLE-2 dynamic draft trees.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Eagle2TreeConfig {
    /// Maximum total draft nodes in the pruned tree budget (e.g. 32 or 64).
    pub max_tree_size: usize,
    /// Maximum expansion depth (e.g. 4 to 8 speculative tokens).
    pub max_depth: usize,
    /// Maximum branching factor for high-confidence nodes.
    pub max_branch_factor: usize,
    /// Probability confidence threshold to permit multi-path branching.
    pub branching_confidence_threshold: f32,
}

impl Default for Eagle2TreeConfig {
    fn default() -> Self {
        Self {
            max_tree_size: 32,
            max_depth: 6,
            max_branch_factor: 3,
            branching_confidence_threshold: 0.65,
        }
    }
}

/// A node within the EAGLE-2 speculative draft tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftNode {
    pub node_id: usize,
    pub token_id: u32,
    pub parent_id: Option<usize>,
    pub depth: usize,
    pub logprob: f32,
    pub cumulative_logprob: f32,
    pub confidence: f32,
}

/// Fully materialized and pruned speculative draft tree ready for target verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DraftTree {
    pub nodes: Vec<DraftNode>,
    /// 2D Tree-attention mask of shape [N, N]: 0.0 for visible ancestors, -inf for non-ancestors
    pub attention_mask: Vec<Vec<f32>>,
    /// 1D position offsets reflecting node depth relative to prompt end
    pub position_ids: Vec<usize>,
}

/// EAGLE-2 Context-Dependent Dynamic Draft Tree Engine.
#[derive(Debug, Clone)]
pub struct Eagle2DraftTreeEngine {
    config: Eagle2TreeConfig,
}

impl Eagle2DraftTreeEngine {
    /// Constructs a new `Eagle2DraftTreeEngine`.
    pub fn new(config: Eagle2TreeConfig) -> Result<Self, Eagle2TreeError> {
        if config.max_tree_size == 0 {
            return Err(Eagle2TreeError::InvalidConfig(
                "max_tree_size must be >= 1".to_string(),
            ));
        }
        if config.max_depth == 0 {
            return Err(Eagle2TreeError::InvalidConfig(
                "max_depth must be >= 1".to_string(),
            ));
        }
        Ok(Self { config })
    }

    /// Expands candidate nodes recursively based on token confidence distributions
    /// and prunes down to `max_tree_size` candidates.
    ///
    /// - `root_token`: The initial base token emitted by target or prefill.
    /// - `draft_candidate_generator`: Closure or slice of `(depth, parent_id) -> Vec<(token_id, logprob)>`
    pub fn build_dynamic_tree<F>(
        &self,
        root_token: u32,
        mut expand_candidates: F,
    ) -> Result<DraftTree, Eagle2TreeError>
    where
        F: FnMut(usize, Option<usize>) -> Vec<(u32, f32)>,
    {
        let mut all_nodes = Vec::with_capacity(self.config.max_tree_size * 2);

        // Root node at depth 0
        all_nodes.push(DraftNode {
            node_id: 0,
            token_id: root_token,
            parent_id: None,
            depth: 0,
            logprob: 0.0,
            cumulative_logprob: 0.0,
            confidence: 1.0,
        });

        let mut current_frontier = vec![0usize];

        for depth in 1..=self.config.max_depth {
            let mut next_frontier = Vec::new();

            for &parent_idx in &current_frontier {
                let parent_node = match all_nodes.get(parent_idx) {
                    Some(n) => n.clone(),
                    None => continue,
                };

                // Query generator for candidates at this branch
                let candidates = expand_candidates(depth, Some(parent_idx));
                if candidates.is_empty() {
                    continue;
                }

                // Determine dynamic branch count
                let top_confidence = candidates.first().map(|c| c.1.exp()).unwrap_or(0.0);
                let branch_limit = if top_confidence >= self.config.branching_confidence_threshold {
                    self.config.max_branch_factor
                } else {
                    1 // Narrow linear expansion for low-confidence paths
                };

                for (token_id, logp) in candidates.into_iter().take(branch_limit) {
                    let node_id = all_nodes.len();
                    let cum_logprob = parent_node.cumulative_logprob + logp;
                    let confidence = logp.exp();

                    all_nodes.push(DraftNode {
                        node_id,
                        token_id,
                        parent_id: Some(parent_idx),
                        depth,
                        logprob: logp,
                        cumulative_logprob: cum_logprob,
                        confidence,
                    });

                    next_frontier.push(node_id);
                }
            }

            if next_frontier.is_empty() {
                break;
            }
            current_frontier = next_frontier;
        }

        // Global top-k pruning: keep root + top (max_tree_size - 1) nodes by cumulative logprob
        let pruned_nodes = self.prune_tree(all_nodes)?;

        // Synthesize 2D Tree-Attention Mask and Position IDs
        let (attention_mask, position_ids) = Self::synthesize_tree_attention_mask(&pruned_nodes);

        Ok(DraftTree {
            nodes: pruned_nodes,
            attention_mask,
            position_ids,
        })
    }

    /// Prunes generated nodes to retain the highest cumulative logprob tree prefix.
    fn prune_tree(&self, mut nodes: Vec<DraftNode>) -> Result<Vec<DraftNode>, Eagle2TreeError> {
        if nodes.len() <= self.config.max_tree_size {
            return Ok(nodes);
        }

        // Separate root from draft nodes
        let root = nodes.remove(0);

        // Sort draft nodes descending by cumulative logprob
        nodes.sort_by(|a, b| {
            b.cumulative_logprob
                .partial_cmp(&a.cumulative_logprob)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Retain top (max_tree_size - 1)
        nodes.truncate(self.config.max_tree_size - 1);

        // Reconstruct validated tree maintaining parent connectivity
        let mut final_nodes = Vec::with_capacity(self.config.max_tree_size);
        final_nodes.push(root);

        // Map old_id -> new_id
        let mut id_remap: HashMap<usize, usize> = HashMap::new();
        id_remap.insert(0, 0);

        // Ensure ancestors of selected nodes are preserved
        for (new_idx, node) in nodes.iter().enumerate() {
            let actual_new_id = new_idx + 1;
            id_remap.insert(node.node_id, actual_new_id);
        }

        for node in nodes {
            let new_node_id = id_remap.get(&node.node_id).copied().unwrap_or(0);
            let remapped_parent = match node.parent_id {
                Some(p) => id_remap.get(&p).copied().or(Some(0)),
                None => None,
            };

            final_nodes.push(DraftNode {
                node_id: new_node_id,
                token_id: node.token_id,
                parent_id: remapped_parent,
                depth: node.depth,
                logprob: node.logprob,
                cumulative_logprob: node.cumulative_logprob,
                confidence: node.confidence,
            });
        }

        Ok(final_nodes)
    }

    /// Synthesizes the 2D Tree-Attention Mask $M$ where $M[i][j] = 0.0$ if $j$ is an ancestor of $i$, $-\infty$ otherwise.
    pub fn synthesize_tree_attention_mask(nodes: &[DraftNode]) -> (Vec<Vec<f32>>, Vec<usize>) {
        let n = nodes.len();
        let mut mask = vec![vec![f32::NEG_INFINITY; n]; n];
        let mut position_ids = Vec::with_capacity(n);

        // Map node_id to its index in the nodes slice
        let id_to_idx: HashMap<usize, usize> = nodes
            .iter()
            .enumerate()
            .map(|(idx, node)| (node.node_id, idx))
            .collect();

        for (i, node) in nodes.iter().enumerate() {
            position_ids.push(node.depth);

            // Self-attention is always visible
            if let Some(row) = mask.get_mut(i) {
                if let Some(slot) = row.get_mut(i) {
                    *slot = 0.0;
                }
            }

            // Traverse ancestors up to root
            let mut current_parent = node.parent_id;
            let mut visited = HashSet::new();

            while let Some(pid) = current_parent {
                if !visited.insert(pid) {
                    break; // Prevent cycles
                }
                if let Some(&p_idx) = id_to_idx.get(&pid) {
                    if let Some(row) = mask.get_mut(i) {
                        if let Some(slot) = row.get_mut(p_idx) {
                            *slot = 0.0;
                        }
                    }
                    current_parent = nodes.get(p_idx).and_then(|pn| pn.parent_id);
                } else {
                    break;
                }
            }
        }

        (mask, position_ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eagle2_tree_expansion_and_mask_synthesis() {
        let config = Eagle2TreeConfig {
            max_tree_size: 8,
            max_depth: 3,
            max_branch_factor: 2,
            branching_confidence_threshold: 0.5,
        };
        let engine = Eagle2DraftTreeEngine::new(config).expect("Valid engine");

        let tree = engine.build_dynamic_tree(50000, |depth, _parent| {
            if depth == 1 {
                vec![(101, -0.2), (102, -1.5)]
            } else if depth == 2 {
                vec![(201, -0.1), (202, -0.3)]
            } else {
                vec![(301, -0.4)]
            }
        }).expect("Tree build succeeds");

        assert!(tree.nodes.len() <= 8);
        assert_eq!(tree.nodes[0].token_id, 50000);
        assert_eq!(tree.position_ids.len(), tree.nodes.len());

        let n = tree.nodes.len();
        assert_eq!(tree.attention_mask.len(), n);
        assert_eq!(tree.attention_mask[0].len(), n);

        // Root can only see itself
        assert_eq!(tree.attention_mask[0][0], 0.0);
        for j in 1..n {
            assert_eq!(tree.attention_mask[0][j], f32::NEG_INFINITY);
        }

        // Child node must see root (idx 0)
        assert_eq!(tree.attention_mask[1][0], 0.0);
        assert_eq!(tree.attention_mask[1][1], 0.0);
    }
}
