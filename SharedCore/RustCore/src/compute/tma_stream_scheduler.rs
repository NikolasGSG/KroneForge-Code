//! Tensor Memory Accelerator (TMA) Stream Scheduler for Hopper & Blackwell (KroneForge v3.0).
//!
//! Provides deterministic coordination of asynchronous multi-stage pipeline transfers
//! between producer warps (TMA bulk asynchronous copy from HBM/VRAM to Shared Memory)
//! and consumer warps (WGMMA Tensor Core instructions).
//! Implements hardware barrier semantics (`cuda::barrier::arrive_and_wait` and transaction counting).

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use thiserror::Error;

/// Errors arising during TMA pipeline scheduling and barrier coordination.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum TmaSchedulerError {
    #[error("Pipeline capacity exhausted: max active stages ({0}) exceeded")]
    CapacityExhausted(usize),

    #[error("Invalid stage index {stage}: pipeline only has {total_stages} stages")]
    InvalidStageIndex {
        stage: usize,
        total_stages: usize,
    },

    #[error("Stage {stage} is in invalid state {state:?}; expected {expected:?}")]
    IllegalStageTransition {
        stage: usize,
        state: TmaStageStatus,
        expected: TmaStageStatus,
    },

    #[error("Transaction count underflow or mismatch: expected {expected}, arrived {arrived}")]
    TransactionCountMismatch {
        expected: usize,
        arrived: usize,
    },

    #[error("Synchronization timeout waiting for barrier phase {0}")]
    BarrierTimeout(u64),
}

/// Lifecycle status of an individual TMA circular buffer tile stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TmaStageStatus {
    Empty,
    TmaLoading,
    ReadyForCompute,
    InCompute,
    Retired,
}

/// Simulated hardware asynchronous barrier for TMA transaction counting.
#[derive(Debug)]
pub struct TmaAsyncBarrier {
    phase: AtomicU64,
    expected_tx_bytes: AtomicUsize,
    arrived_tx_bytes: AtomicUsize,
}

impl TmaAsyncBarrier {
    pub fn new() -> Self {
        Self {
            phase: AtomicU64::new(0),
            expected_tx_bytes: AtomicUsize::new(0),
            arrived_tx_bytes: AtomicUsize::new(0),
        }
    }

    /// Sets expected transaction count in bytes for the upcoming TMA transfer.
    pub fn expect_tx(&self, tx_bytes: usize) {
        self.expected_tx_bytes.store(tx_bytes, Ordering::Release);
        self.arrived_tx_bytes.store(0, Ordering::Release);
    }

    /// Arrives with a chunk of completed transaction bytes (called by TMA hardware/producer).
    pub fn arrive_tx(&self, bytes: usize) -> bool {
        let prev = self.arrived_tx_bytes.fetch_add(bytes, Ordering::AcqRel);
        let current = prev + bytes;
        let expected = self.expected_tx_bytes.load(Ordering::Acquire);
        if expected > 0 && current >= expected {
            self.phase.fetch_add(1, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Checks if the current barrier phase has completed.
    pub fn is_ready(&self) -> bool {
        let expected = self.expected_tx_bytes.load(Ordering::Acquire);
        let arrived = self.arrived_tx_bytes.load(Ordering::Acquire);
        expected > 0 && arrived >= expected
    }

    /// Current phase counter.
    pub fn current_phase(&self) -> u64 {
        self.phase.load(Ordering::Acquire)
    }
}

impl Default for TmaAsyncBarrier {
    fn default() -> Self {
        Self::new()
    }
}

/// State tracking for a single circular buffer stage in shared memory.
#[derive(Debug)]
pub struct TmaStageSlot {
    pub index: usize,
    pub status: parking_lot::RwLock<TmaStageStatus>,
    pub barrier: TmaAsyncBarrier,
    pub byte_capacity: usize,
}

impl TmaStageSlot {
    pub fn new(index: usize, byte_capacity: usize) -> Self {
        Self {
            index,
            status: parking_lot::RwLock::new(TmaStageStatus::Empty),
            barrier: TmaAsyncBarrier::new(),
            byte_capacity,
        }
    }
}

/// Token representing an acquired stage for producer or consumer warps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TmaStageToken {
    pub stage_index: usize,
    pub phase: u64,
    pub byte_size: usize,
}

/// Coordinator for multi-stage TMA asynchronous streaming.
#[derive(Debug)]
pub struct TmaPipelineScheduler {
    stages: Vec<Arc<TmaStageSlot>>,
    producer_stage_cursor: AtomicUsize,
    consumer_stage_cursor: AtomicUsize,
    total_stages: usize,
}

impl TmaPipelineScheduler {
    pub fn new(total_stages: usize, stage_byte_capacity: usize) -> Result<Self, TmaSchedulerError> {
        if total_stages == 0 {
            return Err(TmaSchedulerError::CapacityExhausted(0));
        }

        let mut stages = Vec::with_capacity(total_stages);
        for i in 0..total_stages {
            stages.push(Arc::new(TmaStageSlot::new(i, stage_byte_capacity)));
        }

        Ok(Self {
            stages,
            producer_stage_cursor: AtomicUsize::new(0),
            consumer_stage_cursor: AtomicUsize::new(0),
            total_stages,
        })
    }

    /// Producer warp: acquires next empty stage slot and starts TMA copy.
    pub fn producer_acquire(&self, transfer_bytes: usize) -> Result<TmaStageToken, TmaSchedulerError> {
        let stage_idx = self.producer_stage_cursor.load(Ordering::Acquire) % self.total_stages;
        let slot = &self.stages[stage_idx];

        {
            let mut status = slot.status.write();
            if *status != TmaStageStatus::Empty && *status != TmaStageStatus::Retired {
                return Err(TmaSchedulerError::IllegalStageTransition {
                    stage: stage_idx,
                    state: *status,
                    expected: TmaStageStatus::Empty,
                });
            }
            *status = TmaStageStatus::TmaLoading;
        }

        // Initialize hardware barrier for this TMA transaction
        slot.barrier.expect_tx(transfer_bytes);
        self.producer_stage_cursor.fetch_add(1, Ordering::Release);

        Ok(TmaStageToken {
            stage_index: stage_idx,
            phase: slot.barrier.current_phase(),
            byte_size: transfer_bytes,
        })
    }

    /// Producer warp / TMA hardware: signals completion of asynchronous copy into stage.
    pub fn producer_commit(&self, token: &TmaStageToken) -> Result<(), TmaSchedulerError> {
        if token.stage_index >= self.total_stages {
            return Err(TmaSchedulerError::InvalidStageIndex {
                stage: token.stage_index,
                total_stages: self.total_stages,
            });
        }

        let slot = &self.stages[token.stage_index];
        slot.barrier.arrive_tx(token.byte_size);

        let mut status = slot.status.write();
        *status = TmaStageStatus::ReadyForCompute;
        Ok(())
    }

    /// Consumer warpgroup: waits for stage data to be ready in shared memory and acquires it for WGMMA.
    pub fn consumer_acquire(&self) -> Result<TmaStageToken, TmaSchedulerError> {
        let stage_idx = self.consumer_stage_cursor.load(Ordering::Acquire) % self.total_stages;
        let slot = &self.stages[stage_idx];

        if !slot.barrier.is_ready() {
            return Err(TmaSchedulerError::BarrierTimeout(slot.barrier.current_phase()));
        }

        {
            let mut status = slot.status.write();
            if *status != TmaStageStatus::ReadyForCompute {
                return Err(TmaSchedulerError::IllegalStageTransition {
                    stage: stage_idx,
                    state: *status,
                    expected: TmaStageStatus::ReadyForCompute,
                });
            }
            *status = TmaStageStatus::InCompute;
        }

        self.consumer_stage_cursor.fetch_add(1, Ordering::Release);

        Ok(TmaStageToken {
            stage_index: stage_idx,
            phase: slot.barrier.current_phase(),
            byte_size: slot.byte_capacity,
        })
    }

    /// Consumer warpgroup: releases completed stage back to empty for circular reuse.
    pub fn consumer_release(&self, token: &TmaStageToken) -> Result<(), TmaSchedulerError> {
        if token.stage_index >= self.total_stages {
            return Err(TmaSchedulerError::InvalidStageIndex {
                stage: token.stage_index,
                total_stages: self.total_stages,
            });
        }

        let slot = &self.stages[token.stage_index];
        let mut status = slot.status.write();
        *status = TmaStageStatus::Empty;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tma_async_barrier_arrive_and_wait() {
        let barrier = TmaAsyncBarrier::new();
        assert_eq!(barrier.current_phase(), 0);
        assert!(!barrier.is_ready());

        barrier.expect_tx(1024);
        assert!(!barrier.is_ready());

        let arrived_partial = barrier.arrive_tx(512);
        assert!(!arrived_partial);
        assert!(!barrier.is_ready());

        let arrived_full = barrier.arrive_tx(512);
        assert!(arrived_full);
        assert!(barrier.is_ready());
        assert_eq!(barrier.current_phase(), 1);
    }

    #[test]
    fn test_tma_pipeline_scheduler_three_stage_pipeline() -> Result<(), TmaSchedulerError> {
        let total_stages = 3;
        let stage_bytes = 4096;
        let scheduler = TmaPipelineScheduler::new(total_stages, stage_bytes)?;

        // Stage 0: Producer acquires and loads
        let prod_token_0 = scheduler.producer_acquire(stage_bytes)?;
        assert_eq!(prod_token_0.stage_index, 0);
        scheduler.producer_commit(&prod_token_0)?;

        // Stage 1: Producer acquires and loads
        let prod_token_1 = scheduler.producer_acquire(stage_bytes)?;
        assert_eq!(prod_token_1.stage_index, 1);
        scheduler.producer_commit(&prod_token_1)?;

        // Consumer acquires Stage 0
        let cons_token_0 = scheduler.consumer_acquire()?;
        assert_eq!(cons_token_0.stage_index, 0);

        // Consumer finishes compute on Stage 0
        scheduler.consumer_release(&cons_token_0)?;

        // Consumer acquires Stage 1
        let cons_token_1 = scheduler.consumer_acquire()?;
        assert_eq!(cons_token_1.stage_index, 1);
        scheduler.consumer_release(&cons_token_1)?;

        Ok(())
    }
}
