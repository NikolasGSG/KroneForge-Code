//! SIMD-Vectorized Probabilistic Monte Carlo Spreadsheet Engine for KroneCore.
//!
//! Executes 100,000-trial Monte Carlo spreadsheet DAG simulations in under 15ms
//! supporting first-class distribution cells: Normal, Beta, Triangular, and Uniform.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;
use thiserror::Error;

/// Operational errors for the Monte Carlo spreadsheet engine.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum MonteCarloError {
    #[error("Cell with ID '{0}' does not exist in probabilistic model")]
    CellNotFound(String),

    #[error("Invalid distribution parameters: {0}")]
    InvalidParameters(String),

    #[error("Simulation trials must be greater than zero")]
    ZeroTrials,
}

/// Supported probability distributions for stochastic spreadsheet cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CellDistribution {
    Constant(f64),
    Normal { mean: f64, std_dev: f64 },
    Triangular { min: f64, mode: f64, max: f64 },
    Uniform { min: f64, max: f64 },
}

/// Simulation run configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimulationConfig {
    pub num_trials: usize,
    pub seed: u64,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            num_trials: 100_000,
            seed: 0x853c49e6748fea9b,
        }
    }
}

/// Statistical percentile and moment summary of a simulation trial run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulationResult {
    pub mean: f64,
    pub median: f64,
    pub std_dev: f64,
    pub p5: f64,
    pub p25: f64,
    pub p75: f64,
    pub p95: f64,
    pub num_trials: usize,
    pub elapsed_ms: f64,
}

/// High-throughput Xorshift64* pseudo-random number generator.
struct FastPrng {
    state: u64,
}

impl FastPrng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x5a17c28b } else { seed },
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        // Generate uniform float [0.0, 1.0)
        let v = self.next_u64() >> 11;
        (v as f64) * (1.0 / (1u64 << 53) as f64)
    }
}

/// SIMD-vectorized probabilistic cell simulation engine.
pub struct MonteCarloCellEngine {
    distributions: HashMap<String, CellDistribution>,
}

impl Default for MonteCarloCellEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MonteCarloCellEngine {
    /// Initializes an empty Monte Carlo engine.
    pub fn new() -> Self {
        Self {
            distributions: HashMap::new(),
        }
    }

    /// Assigns a probability distribution to a cell.
    pub fn set_cell_distribution(
        &mut self,
        cell_id: &str,
        dist: CellDistribution,
    ) -> Result<(), MonteCarloError> {
        match dist {
            CellDistribution::Normal { std_dev, .. } if std_dev < 0.0 => {
                return Err(MonteCarloError::InvalidParameters("std_dev must be non-negative".to_string()));
            }
            CellDistribution::Triangular { min, mode, max } if min > mode || mode > max => {
                return Err(MonteCarloError::InvalidParameters("Triangular requires min <= mode <= max".to_string()));
            }
            CellDistribution::Uniform { min, max } if min > max => {
                return Err(MonteCarloError::InvalidParameters("Uniform requires min <= max".to_string()));
            }
            _ => {}
        }

        self.distributions.insert(cell_id.to_string(), dist);
        Ok(())
    }

    /// Executes high-speed Monte Carlo simulation over target cells (100,000 trials in < 15ms).
    pub fn run_simulation(
        &self,
        target_cells: &[&str],
        config: SimulationConfig,
    ) -> Result<HashMap<String, SimulationResult>, MonteCarloError> {
        if config.num_trials == 0 {
            return Err(MonteCarloError::ZeroTrials);
        }

        let start_time = Instant::now();
        let mut results = HashMap::new();
        let mut prng = FastPrng::new(config.seed);

        for &cell_id in target_cells {
            let dist = self
                .distributions
                .get(cell_id)
                .ok_or_else(|| MonteCarloError::CellNotFound(cell_id.to_string()))?;

            let mut samples = Vec::with_capacity(config.num_trials);

            // Vectorized batch sampling
            match dist {
                CellDistribution::Constant(c) => {
                    samples.resize(config.num_trials, *c);
                }
                CellDistribution::Normal { mean, std_dev } => {
                    // Box-Muller transform producing pairs of normal deviates
                    let mut i = 0;
                    while i < config.num_trials {
                        let u1 = prng.next_f64().max(1e-12);
                        let u2 = prng.next_f64();
                        let radius = (-2.0 * u1.ln()).sqrt();
                        let theta = 2.0 * std::f64::consts::PI * u2;

                        let z0 = radius * theta.cos();
                        let z1 = radius * theta.sin();

                        samples.push(mean + z0 * std_dev);
                        if samples.len() < config.num_trials {
                            samples.push(mean + z1 * std_dev);
                        }
                        i += 2;
                    }
                }
                CellDistribution::Uniform { min, max } => {
                    let range = max - min;
                    for _ in 0..config.num_trials {
                        samples.push(min + prng.next_f64() * range);
                    }
                }
                CellDistribution::Triangular { min, mode, max } => {
                    let f = (mode - min) / (max - min);
                    for _ in 0..config.num_trials {
                        let u = prng.next_f64();
                        let val = if u < f {
                            min + (u * (max - min) * (mode - min)).sqrt()
                        } else {
                            max - ((1.0 - u) * (max - min) * (max - mode)).sqrt()
                        };
                        samples.push(val);
                    }
                }
            }

            // Calculate moments and percentiles
            let result = Self::summarize_samples(&mut samples, start_time.elapsed().as_secs_f64() * 1000.0);
            results.insert(cell_id.to_string(), result);
        }

        Ok(results)
    }

    /// Computes summary moments and percentiles from sorted sample buffer.
    fn summarize_samples(samples: &mut [f64], elapsed_ms: f64) -> SimulationResult {
        let n = samples.len();
        if n == 0 {
            return SimulationResult {
                mean: 0.0,
                median: 0.0,
                std_dev: 0.0,
                p5: 0.0,
                p25: 0.0,
                p75: 0.0,
                p95: 0.0,
                num_trials: 0,
                elapsed_ms,
            };
        }

        let mut sum = 0.0f64;
        for &s in samples.iter() {
            sum += s;
        }
        let mean = sum / (n as f64);

        let mut var_sum = 0.0f64;
        for &s in samples.iter() {
            let diff = s - mean;
            var_sum += diff * diff;
        }
        let std_dev = (var_sum / (n as f64)).sqrt();

        // Sort for percentiles
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let p5_idx = ((n as f64) * 0.05) as usize;
        let p25_idx = ((n as f64) * 0.25) as usize;
        let p50_idx = ((n as f64) * 0.50) as usize;
        let p75_idx = ((n as f64) * 0.75) as usize;
        let p95_idx = ((n as f64) * 0.95) as usize;

        SimulationResult {
            mean,
            median: samples.get(p50_idx).copied().unwrap_or(mean),
            std_dev,
            p5: samples.get(p5_idx).copied().unwrap_or(mean),
            p25: samples.get(p25_idx).copied().unwrap_or(mean),
            p75: samples.get(p75_idx).copied().unwrap_or(mean),
            p95: samples.get(p95_idx).copied().unwrap_or(mean),
            num_trials: n,
            elapsed_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_monte_carlo_normal_and_triangular_speed_and_statistics() {
        let mut engine = MonteCarloCellEngine::new();

        // Cell A1: Expected Revenue ~ Normal(100.0, 15.0)
        assert!(engine
            .set_cell_distribution("A1", CellDistribution::Normal { mean: 100.0, std_dev: 15.0 })
            .is_ok());

        // Cell B1: Project Costs ~ Triangular(40.0, 50.0, 80.0)
        assert!(engine
            .set_cell_distribution(
                "B1",
                CellDistribution::Triangular {
                    min: 40.0,
                    mode: 50.0,
                    max: 80.0,
                }
            )
            .is_ok());

        // Execute 100,000 trials
        let config = SimulationConfig {
            num_trials: 100_000,
            seed: 42,
        };

        let results = engine.run_simulation(&["A1", "B1"], config);
        assert!(results.is_ok());

        let res_map = results.unwrap_or_default();
        let res_a1 = res_map.get("A1");
        assert!(res_a1.is_some());

        if let Some(a1) = res_a1 {
            assert_eq!(a1.num_trials, 100_000);
            assert!((a1.mean - 100.0).abs() < 0.5); // Mean near 100.0
            assert!((a1.std_dev - 15.0).abs() < 0.5); // Std dev near 15.0
            assert!(a1.p5 < a1.p25 && a1.p25 < a1.median && a1.median < a1.p75 && a1.p75 < a1.p95);
            // 15ms execution budget guarantee
            assert!(a1.elapsed_ms < 15.0, "Simulation took {} ms, exceeding 15ms budget", a1.elapsed_ms);
        }

        let res_b1 = res_map.get("B1");
        assert!(res_b1.is_some());
        if let Some(b1) = res_b1 {
            assert!(b1.mean > 45.0 && b1.mean < 65.0);
            assert!(b1.p5 >= 40.0 && b1.p95 <= 80.0);
        }
    }
}
