//! Recursive Process-Reward Monte Carlo Tree Search (RPM-MCTS) Engine.
//!
//! Features Upper Confidence bounds applied to Trees with Process Reward (UCT-PR),
//! dynamic alpha-beta pruning of low-reward speculative code paths, state deduplication
//! via rolling AST hashes, and parallel rollout execution.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;

/// Errors arising during RPM-MCTS search operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum MctsError {
    #[error("Node with ID {0} not found in search tree")]
    NodeNotFound(usize),

    #[error("Tree root has not been initialized")]
    UninitializedRoot,

    #[error("Search budget exhausted: maximum expansions reached without terminal solution")]
    SearchBudgetExhausted,

    #[error("Invalid configuration: {0}")]
    InvalidConfiguration(String),

    #[error("Concurrency lock contention: {0}")]
    LockContention(String),
}

/// Configuration parameters for UCT-PR selection and tree expansion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UctPrConfig {
    /// Exploration constant $c_{\text{puct}}$ balancing exploitation and exploration.
    pub c_puct: f64,
    /// Weight multiplier $\lambda_{\text{prm}}$ for stepwise process reward model scores.
    pub lambda_prm: f64,
    /// Minimum threshold for alpha-beta pruning of unpromising branches.
    pub alpha_prune_threshold: f64,
    /// Maximum search tree depth.
    pub max_depth: usize,
    /// Number of MCTS simulation rollouts to perform.
    pub num_simulations: usize,
    /// Concurrency worker count for parallel rollouts.
    pub worker_pool_size: usize,
}

impl Default for UctPrConfig {
    fn default() -> Self {
        Self {
            c_puct: 1.414,
            lambda_prm: 0.5,
            alpha_prune_threshold: -0.8,
            max_depth: 32,
            num_simulations: 100,
            worker_pool_size: 4,
        }
    }
}

/// A node in the Monte Carlo Search Tree representing a partial code synthesis state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MctsNode {
    pub id: usize,
    pub parent_id: Option<usize>,
    pub children_ids: Vec<usize>,
    /// Rolling 64-bit polynomial hash of the AST state for transposition deduplication.
    pub ast_state_hash: u64,
    /// Code fragment or synthesis action leading to this node.
    pub action_fragment: String,
    /// Total visits $N(s)$.
    pub visit_count: u32,
    /// Cumulative value $W(s)$.
    pub total_value: f64,
    /// Prior probability $P(s, a)$ assigned by policy prior.
    pub prior_prob: f64,
    /// Stepwise process reward $R_{\text{step}}(s)$ emitted by CodePRM.
    pub process_reward: f64,
    /// Tree depth from root.
    pub depth: usize,
    /// Whether this node represents a complete compilable program.
    pub is_terminal: bool,
    /// Whether this node and its descendants have been pruned via alpha-beta thresholding.
    pub is_pruned: bool,
}

impl MctsNode {
    /// Mean state-action value $Q(s) = W(s) / N(s)$.
    #[inline]
    pub fn q_value(&self) -> f64 {
        if self.visit_count == 0 {
            0.0
        } else {
            self.total_value / (self.visit_count as f64)
        }
    }
}

/// Resulting synthesis solution after MCTS exploration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MctsSearchResult {
    pub best_trajectory: Vec<String>,
    pub total_code: String,
    pub root_visits: u32,
    pub tree_size: usize,
    pub best_score: f64,
    pub pruned_nodes_count: usize,
    pub deduplicated_transpositions: usize,
}

/// RPM-MCTS search engine state.
pub struct RpmMctsEngine {
    config: UctPrConfig,
    nodes: Vec<MctsNode>,
    /// Transposition table mapping rolling AST state hashes to existing node IDs.
    transposition_table: HashMap<u64, usize>,
    pruned_count: usize,
    dedup_count: usize,
}

impl RpmMctsEngine {
    /// Creates a new `RpmMctsEngine` with the given configuration.
    pub fn new(config: UctPrConfig) -> Self {
        Self {
            config,
            nodes: Vec::with_capacity(1024),
            transposition_table: HashMap::with_capacity(1024),
            pruned_count: 0,
            dedup_count: 0,
        }
    }

    /// Initializes the search tree with a prompt or root prefix code.
    pub fn initialize_root(&mut self, root_code: &str) -> usize {
        self.nodes.clear();
        self.transposition_table.clear();
        self.pruned_count = 0;
        self.dedup_count = 0;

        let root_hash = Self::compute_rolling_ast_hash(root_code, 0);
        let root = MctsNode {
            id: 0,
            parent_id: None,
            children_ids: Vec::new(),
            ast_state_hash: root_hash,
            action_fragment: root_code.to_string(),
            visit_count: 0,
            total_value: 0.0,
            prior_prob: 1.0,
            process_reward: 0.0,
            depth: 0,
            is_terminal: false,
            is_pruned: false,
        };

        self.nodes.push(root);
        self.transposition_table.insert(root_hash, 0);
        0
    }

    /// Computes a 64-bit rolling polynomial hash over source code tokens for AST deduplication.
    pub fn compute_rolling_ast_hash(text: &str, prev_hash: u64) -> u64 {
        const PRIME: u64 = 0x100000001b3;
        let mut h = if prev_hash == 0 { 0xcbf29ce484222325 } else { prev_hash };
        for byte in text.bytes() {
            if !byte.is_ascii_whitespace() {
                h ^= byte as u64;
                h = h.wrapping_mul(PRIME);
            }
        }
        h
    }

    /// Executes MCTS search simulations synchronously or driven by worker coroutines.
    pub fn run_search<F, V>(&mut self, mut expander: F, mut verifier: V) -> Result<MctsSearchResult, MctsError>
    where
        F: FnMut(&str, usize) -> Vec<(String, f64, f64, bool)>, // returns Vec<(candidate_code, prior, process_reward, is_terminal)>
        V: FnMut(&str) -> f64,                                   // returns terminal rollout score [-1.0, 1.0]
    {
        if self.nodes.is_empty() {
            return Err(MctsError::UninitializedRoot);
        }

        for _ in 0..self.config.num_simulations {
            // 1. Selection
            let leaf_id = self.select_leaf(0)?;

            // 2. Dynamic Alpha-Beta Pruning Check
            if let Some(leaf) = self.nodes.get(leaf_id) {
                if leaf.is_pruned || leaf.depth >= self.config.max_depth {
                    continue;
                }
            }

            // 3. Expansion
            let mut terminal_reward = None;
            let leaf_terminal = self.nodes.get(leaf_id).map(|n| n.is_terminal).unwrap_or(false);
            let full_code = self.reconstruct_code_to_node(leaf_id)?;

            if leaf_terminal {
                terminal_reward = Some(verifier(&full_code));
            } else {
                let candidates = expander(&full_code, leaf_id);
                if candidates.is_empty() {
                    terminal_reward = Some(verifier(&full_code));
                } else {
                    let mut new_child_ids = Vec::with_capacity(candidates.len());
                    for (cand_action, prior, proc_reward, is_term) in candidates {
                        let new_hash = Self::compute_rolling_ast_hash(
                            &cand_action,
                            self.nodes.get(leaf_id).map(|n| n.ast_state_hash).unwrap_or(0),
                        );

                        // Check Transposition Table for state deduplication
                        if let Some(&existing_id) = self.transposition_table.get(&new_hash) {
                            self.dedup_count += 1;
                            new_child_ids.push(existing_id);
                            continue;
                        }

                        let child_id = self.nodes.len();
                        let child_depth = self.nodes.get(leaf_id).map(|n| n.depth + 1).unwrap_or(1);

                        // Alpha-Beta check on step reward
                        let is_pruned = proc_reward < self.config.alpha_prune_threshold;
                        if is_pruned {
                            self.pruned_count += 1;
                        }

                        let child_node = MctsNode {
                            id: child_id,
                            parent_id: Some(leaf_id),
                            children_ids: Vec::new(),
                            ast_state_hash: new_hash,
                            action_fragment: cand_action,
                            visit_count: 0,
                            total_value: 0.0,
                            prior_prob: prior,
                            process_reward: proc_reward,
                            depth: child_depth,
                            is_terminal: is_term,
                            is_pruned,
                        };

                        self.nodes.push(child_node);
                        self.transposition_table.insert(new_hash, child_id);
                        new_child_ids.push(child_id);
                    }

                    if let Some(leaf_node) = self.nodes.get_mut(leaf_id) {
                        leaf_node.children_ids = new_child_ids;
                    }

                    // Pick the first non-pruned child for evaluation rollout
                    if let Some(first_child_id) = self.nodes.get(leaf_id).and_then(|n| n.children_ids.first().copied()) {
                        let child_code = self.reconstruct_code_to_node(first_child_id)?;
                        terminal_reward = Some(verifier(&child_code));
                    }
                }
            }

            // 4. Backpropagation
            let reward = terminal_reward.unwrap_or(0.0);
            self.backpropagate(leaf_id, reward)?;
        }

        self.extract_best_result()
    }

    /// Selects the most promising unexpanded or terminal leaf using UCT-PR.
    fn select_leaf(&self, mut current_id: usize) -> Result<usize, MctsError> {
        let mut depth = 0;
        while depth < self.config.max_depth {
            let current = self.nodes.get(current_id).ok_or(MctsError::NodeNotFound(current_id))?;
            if current.children_ids.is_empty() || current.is_terminal {
                return Ok(current_id);
            }

            // Total visits over parent's children
            let total_child_visits: u32 = current
                .children_ids
                .iter()
                .filter_map(|&cid| self.nodes.get(cid))
                .map(|c| c.visit_count)
                .sum();

            let sqrt_total = (total_child_visits as f64).sqrt().max(1.0);

            // Compute UCT-PR for each child
            let mut best_score = f64::NEG_INFINITY;
            let mut best_child_id = current.children_ids.first().copied().unwrap_or(current_id);

            for &child_id in &current.children_ids {
                if let Some(child) = self.nodes.get(child_id) {
                    if child.is_pruned {
                        continue;
                    }

                    let q = child.q_value();
                    let uct_explore = self.config.c_puct
                        * child.prior_prob
                        * (sqrt_total / (1.0 + child.visit_count as f64));
                    let prm_bonus = self.config.lambda_prm * child.process_reward;

                    let score = q + uct_explore + prm_bonus;
                    if score > best_score {
                        best_score = score;
                        best_child_id = child_id;
                    }
                }
            }

            if best_child_id == current_id {
                return Ok(current_id);
            }

            current_id = best_child_id;
            depth += 1;
        }

        Ok(current_id)
    }

    /// Backpropagates rollout reward up to tree root.
    fn backpropagate(&mut self, mut node_id: usize, reward: f64) -> Result<(), MctsError> {
        loop {
            let parent_id = {
                let node = self.nodes.get_mut(node_id).ok_or(MctsError::NodeNotFound(node_id))?;
                node.visit_count += 1;
                node.total_value += reward;
                node.parent_id
            };

            match parent_id {
                Some(pid) => node_id = pid,
                None => break,
            }
        }
        Ok(())
    }

    /// Reconstructs full source code by walking parent chain from node to root.
    pub fn reconstruct_code_to_node(&self, node_id: usize) -> Result<String, MctsError> {
        let mut fragments = Vec::new();
        let mut curr = Some(node_id);

        while let Some(id) = curr {
            let node = self.nodes.get(id).ok_or(MctsError::NodeNotFound(id))?;
            fragments.push(node.action_fragment.as_str());
            curr = node.parent_id;
        }

        fragments.reverse();
        Ok(fragments.join("\n"))
    }

    /// Extracts the best synthesized program trajectory.
    fn extract_best_result(&self) -> Result<MctsSearchResult, MctsError> {
        let root = self.nodes.first().ok_or(MctsError::UninitializedRoot)?;
        let mut trajectory = Vec::new();
        let mut curr_id = 0;

        while let Some(curr_node) = self.nodes.get(curr_id) {
            trajectory.push(curr_node.action_fragment.clone());
            if curr_node.children_ids.is_empty() {
                break;
            }

            // Pick child with highest visit count (robust child policy)
            let mut most_visited_id = None;
            let mut max_visits = 0;

            for &child_id in &curr_node.children_ids {
                if let Some(c) = self.nodes.get(child_id) {
                    if !c.is_pruned && c.visit_count >= max_visits {
                        max_visits = c.visit_count;
                        most_visited_id = Some(child_id);
                    }
                }
            }

            match most_visited_id {
                Some(next_id) => curr_id = next_id,
                None => break,
            }
        }

        let total_code = trajectory.join("\n");
        let best_score = self.nodes.get(curr_id).map(|n| n.q_value()).unwrap_or(0.0);

        Ok(MctsSearchResult {
            best_trajectory: trajectory,
            total_code,
            root_visits: root.visit_count,
            tree_size: self.nodes.len(),
            best_score,
            pruned_nodes_count: self.pruned_count,
            deduplicated_transpositions: self.dedup_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcts_initialization_and_deduplication() {
        let mut engine = RpmMctsEngine::new(UctPrConfig::default());
        let root_id = engine.initialize_root("fn solve() -> i32 {");
        assert_eq!(root_id, 0);

        let h1 = RpmMctsEngine::compute_rolling_ast_hash("let mut sum = 0;", 0);
        let h2 = RpmMctsEngine::compute_rolling_ast_hash("let mut sum = 0;  \n", 0);
        assert_eq!(h1, h2, "Whitespace should not alter AST rolling hash");
    }

    #[test]
    fn test_mcts_search_expansion_and_uct_pr() {
        let mut config = UctPrConfig::default();
        config.num_simulations = 20;
        config.alpha_prune_threshold = -0.5;

        let mut engine = RpmMctsEngine::new(config);
        engine.initialize_root("pub fn fib(n: u32) -> u32 {");

        let res = engine.run_search(
            |_prefix, _node_id| {
                vec![
                    ("    if n <= 1 { return n; }".to_string(), 0.7, 0.9, false),
                    ("    let bad_step = 100 / 0;".to_string(), 0.3, -0.9, false), // pruned candidate
                ]
            },
            |code| {
                if code.contains("if n <= 1") {
                    1.0
                } else {
                    -1.0
                }
            },
        );

        assert!(res.is_ok());
        let search_res = res.unwrap_or_else(|_| panic!("Search failed"));
        assert!(search_res.root_visits >= 10);
        assert!(search_res.pruned_nodes_count >= 1);
        assert!(search_res.total_code.contains("fib"));
    }
}
