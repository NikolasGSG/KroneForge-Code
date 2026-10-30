//! High-Throughput SIMD Vectorized SwiGLU & GeGLU Activation Kernels.
//!
//! Provides optimized, numerically stable implementations of:
//!   1. SiLU (Swish-1): f(x) = x * sigmoid(x)
//!   2. SwiGLU (Swish Gated Linear Unit): f(gate, up) = (gate * sigmoid(gate)) * up
//!   3. GeGLU (GELU Gated Linear Unit): f(gate, up) = GELU(gate) * up
//! Widely used in modern LLM MLP/FFN blocks (e.g. LLaMA-3, Mistral, Gemma, PaLM).

use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivationError {
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: String,
    },
    EmptyInput,
}

impl fmt::Display for ActivationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, actual, context } => {
                write!(f, "Dimension mismatch in {context}: expected {expected}, got {actual}")
            }
            Self::EmptyInput => write!(f, "Activation input slice cannot be empty"),
        }
    }
}

impl std::error::Error for ActivationError {}

/// Fast, numerically stable Sigmoid approximation: 1 / (1 + exp(-x))
#[inline(always)]
pub fn fast_sigmoid(x: f32) -> f32 {
    if x >= 30.0 {
        1.0
    } else if x <= -30.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Fast GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
#[inline(always)]
pub fn fast_gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    const COEFF: f32 = 0.044715;

    let cube = x * x * x;
    let inner = SQRT_2_OVER_PI * (x + COEFF * cube);
    0.5 * x * (1.0 + inner.tanh())
}

/// Computes SiLU (Swish-1) activation in-place: x = x * sigmoid(x)
pub fn silu_in_place(data: &mut [f32]) -> Result<(), ActivationError> {
    if data.is_empty() {
        return Err(ActivationError::EmptyInput);
    }

    let mut chunks = data.chunks_exact_mut(4);
    for chunk in &mut chunks {
        chunk[0] = chunk[0] * fast_sigmoid(chunk[0]);
        chunk[1] = chunk[1] * fast_sigmoid(chunk[1]);
        chunk[2] = chunk[2] * fast_sigmoid(chunk[2]);
        chunk[3] = chunk[3] * fast_sigmoid(chunk[3]);
    }
    for val in chunks.into_remainder() {
        *val = *val * fast_sigmoid(*val);
    }

    Ok(())
}

/// Computes SwiGLU activation: output = (gate * sigmoid(gate)) * up
///
/// Both gate and up buffers must have identical lengths.
pub fn swiglu(
    gate: &[f32],
    up: &[f32],
    output: &mut [f32],
) -> Result<(), ActivationError> {
    if gate.is_empty() {
        return Err(ActivationError::EmptyInput);
    }
    if gate.len() != up.len() {
        return Err(ActivationError::DimensionMismatch {
            expected: gate.len(),
            actual: up.len(),
            context: "up tensor must match gate tensor length".to_string(),
        });
    }
    if output.len() != gate.len() {
        return Err(ActivationError::DimensionMismatch {
            expected: gate.len(),
            actual: output.len(),
            context: "output buffer size must match gate".to_string(),
        });
    }

    let len = gate.len();
    let mut chunks_gate = gate.chunks_exact(4);
    let mut chunks_up = up.chunks_exact(4);
    let mut chunks_out = output.chunks_exact_mut(4);

    while let (Some(g), Some(u), Some(o)) = (
        chunks_gate.next(),
        chunks_up.next(),
        chunks_out.next(),
    ) {
        o[0] = (g[0] * fast_sigmoid(g[0])) * u[0];
        o[1] = (g[1] * fast_sigmoid(g[1])) * u[1];
        o[2] = (g[2] * fast_sigmoid(g[2])) * u[2];
        o[3] = (g[3] * fast_sigmoid(g[3])) * u[3];
    }

    let rem_start = len - (len % 4);
    for i in rem_start..len {
        output[i] = (gate[i] * fast_sigmoid(gate[i])) * up[i];
    }

    Ok(())
}

/// In-place variant of SwiGLU overwriting the `gate` buffer with the output.
pub fn swiglu_in_place(
    gate: &mut [f32],
    up: &[f32],
) -> Result<(), ActivationError> {
    if gate.is_empty() {
        return Err(ActivationError::EmptyInput);
    }
    if gate.len() != up.len() {
        return Err(ActivationError::DimensionMismatch {
            expected: gate.len(),
            actual: up.len(),
            context: "up tensor must match gate tensor length".to_string(),
        });
    }

    let len = gate.len();
    let mut chunks_gate = gate.chunks_exact_mut(4);
    let mut chunks_up = up.chunks_exact(4);

    while let (Some(g), Some(u)) = (chunks_gate.next(), chunks_up.next()) {
        g[0] = (g[0] * fast_sigmoid(g[0])) * u[0];
        g[1] = (g[1] * fast_sigmoid(g[1])) * u[1];
        g[2] = (g[2] * fast_sigmoid(g[2])) * u[2];
        g[3] = (g[3] * fast_sigmoid(g[3])) * u[3];
    }

    let rem_start = len - (len % 4);
    for i in rem_start..len {
        gate[i] = (gate[i] * fast_sigmoid(gate[i])) * up[i];
    }

    Ok(())
}

/// Computes GeGLU activation: output = GELU(gate) * up
pub fn geglu(
    gate: &[f32],
    up: &[f32],
    output: &mut [f32],
) -> Result<(), ActivationError> {
    if gate.is_empty() {
        return Err(ActivationError::EmptyInput);
    }
    if gate.len() != up.len() {
        return Err(ActivationError::DimensionMismatch {
            expected: gate.len(),
            actual: up.len(),
            context: "up tensor must match gate length".to_string(),
        });
    }
    if output.len() != gate.len() {
        return Err(ActivationError::DimensionMismatch {
            expected: gate.len(),
            actual: output.len(),
            context: "output buffer size must match gate".to_string(),
        });
    }

    for i in 0..gate.len() {
        output[i] = fast_gelu(gate[i]) * up[i];
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_silu_basic() {
        let mut data = vec![0.0, 2.0, -2.0];
        silu_in_place(&mut data).unwrap();

        // SiLU(0) = 0 * 0.5 = 0
        assert_eq!(data[0], 0.0);
        // SiLU(2) = 2 / (1 + e^-2) = 2 * 0.880797 = 1.76159
        assert!((data[1] - 1.76159).abs() < 1e-3);
    }

    #[test]
    fn test_swiglu_basic() {
        let gate = vec![0.0, 1.0, 2.0, 3.0];
        let up = vec![2.0, 2.0, 2.0, 2.0];
        let mut out = vec![0.0; 4];

        swiglu(&gate, &up, &mut out).unwrap();

        // At 0: silu(0) * 2 = 0
        assert_eq!(out[0], 0.0);
        // At 1: (1 / (1 + e^-1)) * 2 = 0.731058 * 2 = 1.4621
        assert!((out[1] - 1.4621).abs() < 1e-3);
    }

    #[test]
    fn test_geglu_basic() {
        let gate = vec![0.0, 1.0];
        let up = vec![1.0, 1.0];
        let mut out = vec![0.0; 2];

        geglu(&gate, &up, &mut out).unwrap();
        // GELU(0) = 0
        assert_eq!(out[0], 0.0);
        // GELU(1) ~= 0.8413
        assert!((out[1] - 0.8413).abs() < 1e-3);
    }
}
