//! Fault-Tolerant Expert Parallelism (Mooncake EP) Router.
//!
//! Provides dynamic routing and dispatch/combine APIs with active rank health tracking,
//! preventing All-to-All collective stalls when MoE expert GPU ranks fail or straggle.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use thiserror::Error;

/// Errors arising during Mooncake Expert Parallelism routing.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum EpRouterError {
    #[error("All expert ranks unavailable for expert {expert_id}")]
    NoHealthyRanksAvailable { expert_id: usize },

    #[error("Dimension mismatch: expected {expected}, got {actual} in context '{context}'")]
    DimensionMismatch {
        context: String,
        expected: usize,
        actual: usize,
    },

    #[error("Invalid rank ID {rank_id}: world_size is {world_size}")]
    InvalidRankId {
        rank_id: usize,
        world_size: usize,
    },
}

/// Dispatched token activation targeted for a specific expert and rank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertDispatchPacket {
    pub token_id: u64,
    pub expert_id: usize,
    pub assigned_rank: usize,
    pub original_rank: usize,
    pub activation: Vec<f32>,
    pub gating_weight: f32,
    pub is_rerouted: bool,
}

/// Combined token representation after gathering expert outputs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertCombinePacket {
    pub token_id: u64,
    pub combined_hidden: Vec<f32>,
    pub successful_experts: usize,
}

/// Configuration for Mooncake EP router.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpRouterConfig {
    pub world_size: usize,
    pub num_experts_per_rank: usize,
    pub top_k: usize,
    pub timeout_ms: u64,
}

impl Default for EpRouterConfig {
    fn default() -> Self {
        Self {
            world_size: 8,
            num_experts_per_rank: 4, // 32 experts total
            top_k: 2,
            timeout_ms: 50,
        }
    }
}

/// Fault-tolerant Expert Parallelism router tracking live ranks.
#[derive(Debug)]
pub struct MooncakeEpRouter {
    config: EpRouterConfig,
    /// Bitset/Set of active, healthy GPU ranks
    active_ranks: Arc<parking_lot::RwLock<HashSet<usize>>>,
    /// Primary mapping: expert_id -> primary_rank
    expert_to_rank: Vec<usize>,
    /// Fallback backup mapping: expert_id -> backup_rank
    expert_to_backup: Vec<usize>,
}

impl MooncakeEpRouter {
    /// Constructs a new `MooncakeEpRouter` initializing all ranks as healthy.
    pub fn new(config: EpRouterConfig) -> Self {
        let total_experts = config.world_size.saturating_mul(config.num_experts_per_rank);
        let mut expert_to_rank = Vec::with_capacity(total_experts);
        let mut expert_to_backup = Vec::with_capacity(total_experts);
        let mut active = HashSet::with_capacity(config.world_size);

        for r in 0..config.world_size {
            active.insert(r);
        }

        for e in 0..total_experts {
            let primary = e / config.num_experts_per_rank;
            // Backup on next adjacent rank
            let backup = (primary + 1) % config.world_size.max(1);
            expert_to_rank.push(primary);
            expert_to_backup.push(backup);
        }

        Self {
            config,
            active_ranks: Arc::new(parking_lot::RwLock::new(active)),
            expert_to_rank,
            expert_to_backup,
        }
    }

    /// Marks a GPU rank as unhealthy/offline.
    pub fn mark_rank_unhealthy(&self, rank_id: usize) {
        self.active_ranks.write().remove(&rank_id);
    }

    /// Marks a GPU rank as healthy/online.
    pub fn mark_rank_healthy(&self, rank_id: usize) {
        if rank_id < self.config.world_size {
            self.active_ranks.write().insert(rank_id);
        }
    }

    /// Returns the currently active GPU ranks.
    pub fn active_ranks(&self) -> Vec<usize> {
        let mut ranks: Vec<usize> = self.active_ranks.read().iter().copied().collect();
        ranks.sort_unstable();
        ranks
    }

    /// Dispatches token activations to designated MoE ranks, dynamically rerouting around offline ranks.
    ///
    /// - `tokens`: Slice of `(token_id, activation_vector)`
    /// - `routing_decisions`: Flat slice of `(expert_id, gating_weight)` pairs per token (length = tokens.len() * top_k)
    pub fn dispatch(
        &self,
        tokens: &[(u64, Vec<f32>)],
        routing_decisions: &[(usize, f32)],
    ) -> Result<Vec<ExpertDispatchPacket>, EpRouterError> {
        let top_k = self.config.top_k;
        let expected_decisions = tokens.len() * top_k;
        if routing_decisions.len() != expected_decisions {
            return Err(EpRouterError::DimensionMismatch {
                context: "dispatch routing_decisions".to_string(),
                expected: expected_decisions,
                actual: routing_decisions.len(),
            });
        }

        let active = self.active_ranks.read();
        let mut packets = Vec::with_capacity(expected_decisions);

        for (t_idx, (token_id, activation)) in tokens.iter().enumerate() {
            let decisions_start = t_idx * top_k;
            let token_decisions = routing_decisions
                .get(decisions_start..(decisions_start + top_k))
                .unwrap_or(&[]);

            for &(expert_id, gating_weight) in token_decisions {
                let primary_rank = self
                    .expert_to_rank
                    .get(expert_id)
                    .copied()
                    .unwrap_or(0);
                let backup_rank = self
                    .expert_to_backup
                    .get(expert_id)
                    .copied()
                    .unwrap_or(0);

                let (assigned_rank, is_rerouted) = if active.contains(&primary_rank) {
                    (primary_rank, false)
                } else if active.contains(&backup_rank) {
                    (backup_rank, true)
                } else {
                    // Find any healthy rank if both primary and backup failed
                    match active.iter().next() {
                        Some(&any_rank) => (any_rank, true),
                        None => {
                            return Err(EpRouterError::NoHealthyRanksAvailable { expert_id });
                        }
                    }
                };

                packets.push(ExpertDispatchPacket {
                    token_id: *token_id,
                    expert_id,
                    assigned_rank,
                    original_rank: primary_rank,
                    activation: activation.clone(),
                    gating_weight,
                    is_rerouted,
                });
            }
        }

        Ok(packets)
    }

    /// Combines expert outputs with weight renormalization if routing substitutions occurred.
    pub fn combine(
        &self,
        packets: &[ExpertDispatchPacket],
        d_model: usize,
    ) -> Result<Vec<ExpertCombinePacket>, EpRouterError> {
        let mut token_accumulators: HashMap<u64, (Vec<f32>, f32, usize)> = HashMap::new();

        for p in packets {
            if p.activation.len() != d_model {
                return Err(EpRouterError::DimensionMismatch {
                    context: "combine activation".to_string(),
                    expected: d_model,
                    actual: p.activation.len(),
                });
            }

            let entry = token_accumulators
                .entry(p.token_id)
                .or_insert_with(|| (vec![0.0_f32; d_model], 0.0_f32, 0));

            for (acc, &val) in entry.0.iter_mut().zip(p.activation.iter()) {
                *acc += val * p.gating_weight;
            }
            entry.1 += p.gating_weight;
            entry.2 += 1;
        }

        let mut combine_packets = Vec::with_capacity(token_accumulators.len());
        for (token_id, (mut hidden, weight_sum, count)) in token_accumulators {
            // Renormalize gating weights if sum != 1.0 (e.g. from rerouting or straggler drops)
            if weight_sum > 0.0 && (weight_sum - 1.0).abs() > 1e-5 {
                let inv = 1.0 / weight_sum;
                for h in &mut hidden {
                    *h *= inv;
                }
            }

            combine_packets.push(ExpertCombinePacket {
                token_id,
                combined_hidden: hidden,
                successful_experts: count,
            });
        }

        // Sort by token_id for deterministic downstream consumption
        combine_packets.sort_by_key(|p| p.token_id);
        Ok(combine_packets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ep_router_dispatch_and_combine() {
        let config = EpRouterConfig {
            world_size: 4,
            num_experts_per_rank: 2, // 8 experts total
            top_k: 2,
            timeout_ms: 10,
        };
        let router = MooncakeEpRouter::new(config);

        let tokens = vec![
            (1001u64, vec![1.0, 2.0, 3.0, 4.0]),
            (1002u64, vec![5.0, 6.0, 7.0, 8.0]),
        ];
        let decisions = vec![
            (0, 0.6), (1, 0.4), // token 1001 -> experts 0, 1 (Rank 0)
            (2, 0.7), (3, 0.3), // token 1002 -> experts 2, 3 (Rank 1)
        ];

        let packets = router.dispatch(&tokens, &decisions).expect("Dispatch succeeds");
        assert_eq!(packets.len(), 4);
        assert!(!packets[0].is_rerouted);

        let combined = router.combine(&packets, 4).expect("Combine succeeds");
        assert_eq!(combined.len(), 2);
        assert_eq!(combined[0].token_id, 1001);
        assert_eq!(combined[0].successful_experts, 2);
    }

    #[test]
    fn test_ep_router_fault_rerouting() {
        let config = EpRouterConfig {
            world_size: 4,
            num_experts_per_rank: 2,
            top_k: 1,
            timeout_ms: 10,
        };
        let router = MooncakeEpRouter::new(config);

        // Mark Rank 0 as crashed / failed
        router.mark_rank_unhealthy(0);
        assert!(!router.active_ranks().contains(&0));

        let tokens = vec![(2001u64, vec![10.0, 20.0])];
        let decisions = vec![(0, 1.0)]; // Expert 0 belongs primarily to Rank 0

        let packets = router.dispatch(&tokens, &decisions).expect("Dispatch succeeds");
        assert_eq!(packets.len(), 1);
        // Verified: token was automatically rerouted to backup rank 1!
        assert!(packets[0].is_rerouted);
        assert_eq!(packets[0].assigned_rank, 1);
    }
}
