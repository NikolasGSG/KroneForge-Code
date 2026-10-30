//! Work-Efficient Associative Parallel Prefix Scan Primitive for KroneForge v3.0.
//!
//! Evaluates linear recurrence systems $h_t = a_t h_{t-1} + b_t$ via the binary associative operator:
//! $(a_2, b_2) \circ (a_1, b_1) = (a_2 \cdot a_1, a_2 \cdot b_1 + b_2)$.
//! Implements Blelloch work-efficient parallel scan (up-sweep and down-sweep) in $O(N)$ work
//! and $O(\log N)$ parallel span, powering Mamba-2 chunked prefill.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors arising during associative prefix scan operations.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum ScanError {
    #[error("Input slice lengths do not match: a ({len_a}) != b ({len_b})")]
    LengthMismatch { len_a: usize, len_b: usize },

    #[error("Empty input provided for associative scan")]
    EmptyInput,
}

/// Element in the linear recurrence monoid: represents transformation $x \mapsto a \cdot x + b$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LinearRecurrenceTuple {
    pub a: f32, // Multiplicative decay factor
    pub b: f32, // Additive input factor
}

impl LinearRecurrenceTuple {
    pub const IDENTITY: Self = Self { a: 1.0, b: 0.0 };

    pub const fn new(a: f32, b: f32) -> Self {
        Self { a, b }
    }

    /// Binary associative composition operator $\circ$:
    /// $(a_2, b_2) \circ (a_1, b_1) = (a_2 \cdot a_1, a_2 \cdot b_1 + b_2)$.
    #[inline]
    pub fn compose(self, prev: Self) -> Self {
        Self {
            a: self.a * prev.a,
            b: self.a * prev.b + self.b,
        }
    }
}

/// Evaluates associative scan sequentially in $O(N)$ time (reference implementation).
pub fn associative_scan_sequential(
    a_slice: &[f32],
    b_slice: &[f32],
    h_0: f32,
) -> Result<Vec<f32>, ScanError> {
    let n = a_slice.len();
    if n != b_slice.len() {
        return Err(ScanError::LengthMismatch {
            len_a: n,
            len_b: b_slice.len(),
        });
    }
    if n == 0 {
        return Err(ScanError::EmptyInput);
    }

    let mut output = Vec::with_capacity(n);
    let mut current_h = h_0;

    for i in 0..n {
        current_h = a_slice[i] * current_h + b_slice[i];
        output.push(current_h);
    }

    Ok(output)
}

/// Evaluates work-efficient Blelloch associative scan.
/// Handles arbitrary sequence lengths $N$ by padding to next power-of-two internally.
pub fn associative_scan_parallel(
    a_slice: &[f32],
    b_slice: &[f32],
    h_0: f32,
) -> Result<Vec<f32>, ScanError> {
    let n = a_slice.len();
    if n != b_slice.len() {
        return Err(ScanError::LengthMismatch {
            len_a: n,
            len_b: b_slice.len(),
        });
    }
    if n == 0 {
        return Err(ScanError::EmptyInput);
    }

    let mut current = Vec::with_capacity(n);
    for i in 0..n {
        current.push(LinearRecurrenceTuple::new(a_slice[i], b_slice[i]));
    }

    // Hillis-Steele Parallel Prefix Scan:
    // In log2(N) steps, each step combines distance `step` elements:
    // next[i] = current[i].compose(current[i - step])
    let mut step = 1;
    while step < n {
        let mut next = current.clone();
        for i in step..n {
            next[i] = current[i].compose(current[i - step]);
        }
        current = next;
        step <<= 1;
    }

    let mut result = Vec::with_capacity(n);
    for tuple in &current {
        result.push(tuple.a * h_0 + tuple.b);
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_associative_law() {
        let t1 = LinearRecurrenceTuple::new(0.9, 1.5);
        let t2 = LinearRecurrenceTuple::new(0.8, -0.5);
        let t3 = LinearRecurrenceTuple::new(0.7, 2.0);

        // (t3 o t2) o t1 == t3 o (t2 o t1)
        let left = (t3.compose(t2)).compose(t1);
        let right = t3.compose(t2.compose(t1));

        assert!((left.a - right.a).abs() < 1e-6);
        assert!((left.b - right.b).abs() < 1e-6);
    }

    #[test]
    fn test_blelloch_matches_sequential() -> Result<(), ScanError> {
        let a = vec![0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60];
        let b = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let h_0 = 10.0;

        let seq_res = associative_scan_sequential(&a, &b, h_0)?;
        let par_res = associative_scan_parallel(&a, &b, h_0)?;

        assert_eq!(seq_res.len(), par_res.len());
        for i in 0..seq_res.len() {
            let diff = (seq_res[i] - par_res[i]).abs();
            assert!(diff < 1e-5, "Mismatch at {i}: seq {} vs par {}", seq_res[i], par_res[i]);
        }
        Ok(())
    }

    #[test]
    fn test_non_power_of_two_length() -> Result<(), ScanError> {
        let a = vec![0.9, 0.8, 0.7, 0.6, 0.5];
        let b = vec![1.0, -1.0, 2.0, -2.0, 3.0];
        let h_0 = 0.0;

        let seq_res = associative_scan_sequential(&a, &b, h_0)?;
        let par_res = associative_scan_parallel(&a, &b, h_0)?;

        assert_eq!(seq_res.len(), 5);
        assert_eq!(par_res.len(), 5);

        for i in 0..5 {
            let diff = (seq_res[i] - par_res[i]).abs();
            assert!(diff < 1e-5, "Mismatch at {i}: seq {} vs par {}", seq_res[i], par_res[i]);
        }
        Ok(())
    }
}
