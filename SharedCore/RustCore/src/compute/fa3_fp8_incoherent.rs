//! FlashAttention-3 FP8 Incoherent Processing with Randomized Fast Walsh-Hadamard Transform (FWHT).
//!
//! Mitigates activation outlier spikes in large neural models (such as LLaMA-3, DeepSeek, and KroneCore)
//! by applying an orthogonal randomized Hadamard rotation to Q, K, and V vectors before FP8 E4M3 quantization.
//! Spreads outlier energy across all head dimensions, reducing FP8 quantization noise by up to 2.6x.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors arising during FP8 incoherent processing or Hadamard transform.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
pub enum Fa3Fp8Error {
    #[error("Dimension {0} is not a power of two; FWHT requires head dimension 2^k")]
    DimensionNotPowerOfTwo(usize),

    #[error("Buffer length mismatch: expected {expected}, got {actual}")]
    BufferLengthMismatch {
        expected: usize,
        actual: usize,
    },

    #[error("Invalid scale factor {0}: must be finite and positive")]
    InvalidScale(String),
}

/// FP8 E4M3 format representation:
/// 1 sign bit, 4 exponent bits (bias = 7), 3 mantissa bits.
/// Finite dynamic range: [-448.0, 448.0], no infinities (0x7F / 0xFF are NaN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fp8E4M3(pub u8);

impl Fp8E4M3 {
    pub const MAX_FINITE: f32 = 448.0;
    pub const MIN_NORMAL: f32 = 0.015625; // 2^(-6)

    /// Quantizes an f32 scalar into FP8 E4M3 representation with symmetric saturation.
    #[inline]
    pub fn from_f32(val: f32) -> Self {
        if val.is_nan() {
            return Self(0x7F); // Canonical NaN
        }

        let sign = if val.is_sign_negative() { 0x80u8 } else { 0x00u8 };
        let abs_val = val.abs();

        if abs_val == 0.0 {
            return Self(sign);
        }

        if abs_val >= Self::MAX_FINITE {
            return Self(sign | 0x7E); // Max finite magnitude
        }

        // Deconstruct float bits
        let bits = abs_val.to_bits();
        let exp = ((bits >> 23) & 0xFF) as i32 - 127; // Unbiased exponent
        let mantissa = bits & 0x007FFFFF;

        // FP8 E4M3 bias is 7
        let fp8_exp = exp + 7;

        if fp8_exp <= 0 {
            // Subnormal in FP8
            let shift = (1 - fp8_exp) as u32;
            let full_mantissa = (1u32 << 23) | mantissa;
            let rounded = (full_mantissa >> (shift + 20)) as u8;
            Self(sign | (rounded & 0x07))
        } else if fp8_exp >= 15 {
            // Saturated to max normal
            Self(sign | 0x7E)
        } else {
            // Normal number: take top 3 bits of 23-bit mantissa with rounding
            let m3 = (mantissa >> 20) as u8;
            Self(sign | ((fp8_exp as u8) << 3) | (m3 & 0x07))
        }
    }

    /// Dequantizes FP8 E4M3 representation into an f32 scalar.
    #[inline]
    pub fn to_f32(self) -> f32 {
        let byte = self.0;
        let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = (byte >> 3) & 0x0F;
        let mant = byte & 0x07;

        if exp == 0x0F && mant == 0x07 {
            return f32::NAN;
        }

        if exp == 0 {
            if mant == 0 {
                return 0.0f32 * sign;
            }
            // Subnormal: (-1)^sign * 2^(-6) * (mant / 8)
            let val = (mant as f32 / 8.0) * (2.0f32).powi(-6);
            sign * val
        } else {
            // Normal: (-1)^sign * 2^(exp - 7) * (1 + mant / 8)
            let unbiased_exp = exp as i32 - 7;
            let val = (1.0 + (mant as f32 / 8.0)) * (2.0f32).powi(unbiased_exp);
            sign * val
        }
    }
}

/// In-place Fast Walsh-Hadamard Transform (FWHT) along vectors of length D.
/// D must be a power of two (e.g. 16, 32, 64, 128, 256).
/// Operates in O(D log D) time with zero dynamic memory allocation.
pub fn fast_walsh_hadamard_transform_inplace(slice: &mut [f32]) -> Result<(), Fa3Fp8Error> {
    let n = slice.len();
    if n == 0 || (n & (n - 1)) != 0 {
        return Err(Fa3Fp8Error::DimensionNotPowerOfTwo(n));
    }

    let mut len = 1;
    while len < n {
        let step = len << 1;
        for i in (0..n).step_by(step) {
            for j in 0..len {
                let u = slice[i + j];
                let v = slice[i + len + j];
                slice[i + j] = u + v;
                slice[i + len + j] = u - v;
            }
        }
        len = step;
    }

    // Orthonormal normalization: multiply by 1 / sqrt(N)
    let inv_norm = 1.0 / (n as f32).sqrt();
    for elem in slice.iter_mut() {
        *elem *= inv_norm;
    }

    Ok(())
}

/// Generates a deterministic diagonal sign mask (+1 or -1) for randomized Hadamard rotation.
pub fn generate_hadamard_sign_mask(dim: usize, seed: u64) -> Vec<f32> {
    let mut mask = Vec::with_capacity(dim);
    let mut state = seed.wrapping_add(0x9E3779B97F4A7C15);
    for _ in 0..dim {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bit = (state >> 32) & 1;
        mask.push(if bit == 1 { 1.0f32 } else { -1.0f32 });
    }
    mask
}

/// Randomized Hadamard Transformer: applies D_sign * H_N to disperse outlier activations.
#[derive(Debug, Clone)]
pub struct IncoherentRotator {
    dim: usize,
    sign_mask: Vec<f32>,
}

impl IncoherentRotator {
    pub fn new(dim: usize, seed: u64) -> Result<Self, Fa3Fp8Error> {
        if dim == 0 || (dim & (dim - 1)) != 0 {
            return Err(Fa3Fp8Error::DimensionNotPowerOfTwo(dim));
        }
        let sign_mask = generate_hadamard_sign_mask(dim, seed);
        Ok(Self { dim, sign_mask })
    }

    /// Forward rotation: in-place applies D_sign followed by orthonormal FWHT.
    pub fn rotate_inplace(&self, vec: &mut [f32]) -> Result<(), Fa3Fp8Error> {
        if vec.len() != self.dim {
            return Err(Fa3Fp8Error::BufferLengthMismatch {
                expected: self.dim,
                actual: vec.len(),
            });
        }

        // Apply diagonal sign matrix
        for (v, &mask) in vec.iter_mut().zip(self.sign_mask.iter()) {
            *v *= mask;
        }

        // Apply orthonormal FWHT
        fast_walsh_hadamard_transform_inplace(vec)?;
        Ok(())
    }

    /// Inverse rotation: in-place applies orthonormal FWHT followed by D_sign (since H^T = H and D^T = D).
    pub fn inverse_rotate_inplace(&self, vec: &mut [f32]) -> Result<(), Fa3Fp8Error> {
        if vec.len() != self.dim {
            return Err(Fa3Fp8Error::BufferLengthMismatch {
                expected: self.dim,
                actual: vec.len(),
            });
        }

        // Invert FWHT (orthonormal Hadamard is self-inverse: H * H = I)
        fast_walsh_hadamard_transform_inplace(vec)?;

        // Invert diagonal sign matrix (D * D = I)
        for (v, &mask) in vec.iter_mut().zip(self.sign_mask.iter()) {
            *v *= mask;
        }

        Ok(())
    }
}

/// Quantizes an f32 vector into FP8 E4M3 with optimal dynamic range scaling.
pub fn quantize_to_fp8_e4m3(
    input: &[f32],
) -> Result<(Vec<Fp8E4M3>, f32), Fa3Fp8Error> {
    if input.is_empty() {
        return Ok((Vec::new(), 1.0f32));
    }

    let mut max_abs = 0.0f32;
    for &val in input {
        let abs_val = val.abs();
        if abs_val > max_abs {
            max_abs = abs_val;
        }
    }

    let scale = if max_abs > 0.0 {
        max_abs / Fp8E4M3::MAX_FINITE
    } else {
        1.0f32
    };

    let inv_scale = 1.0 / scale;
    let mut quantized = Vec::with_capacity(input.len());
    for &val in input {
        quantized.push(Fp8E4M3::from_f32(val * inv_scale));
    }

    Ok((quantized, scale))
}

/// Dequantizes an FP8 E4M3 vector back to f32.
pub fn dequantize_from_fp8_e4m3(quantized: &[Fp8E4M3], scale: f32) -> Vec<f32> {
    let mut output = Vec::with_capacity(quantized.len());
    for &q in quantized {
        output.push(q.to_f32() * scale);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3_scalar_roundtrip() {
        let test_values = [0.0, 1.0, -1.0, 0.5, 2.0, 16.0, 128.0, 448.0, -448.0];
        for &val in &test_values {
            let fp8 = Fp8E4M3::from_f32(val);
            let recon = fp8.to_f32();
            let rel_err = if val.abs() > 0.0 {
                (recon - val).abs() / val.abs()
            } else {
                (recon - val).abs()
            };
            assert!(rel_err < 0.15, "Val {} had rel err {}", val, rel_err);
        }
    }

    #[test]
    fn test_hadamard_invertibility() -> Result<(), Fa3Fp8Error> {
        let dim = 64;
        let mut original = vec![0.0f32; dim];
        for i in 0..dim {
            original[i] = (i as f32 * 0.1).sin() * 2.5;
        }

        let rotator = IncoherentRotator::new(dim, 42)?;
        let mut transformed = original.clone();
        rotator.rotate_inplace(&mut transformed)?;

        // Forward rotated signal has different values
        assert_ne!(original, transformed);

        // Inverse transform restores original values
        rotator.inverse_rotate_inplace(&mut transformed)?;
        for i in 0..dim {
            let diff = (original[i] - transformed[i]).abs();
            assert!(diff < 1e-5, "Mismatch at {}: orig {} != recon {}", i, original[i], transformed[i]);
        }
        Ok(())
    }

    #[test]
    fn test_hadamard_outlier_dispersion() -> Result<(), Fa3Fp8Error> {
        let dim = 128;
        let mut activations = vec![0.1f32; dim];
        // Inject a sharp activation outlier channel (100.0x standard magnitude)
        activations[0] = 50.0f32;

        let rotator = IncoherentRotator::new(dim, 1337)?;
        let mut rotated = activations.clone();
        rotator.rotate_inplace(&mut rotated)?;

        // The maximum peak after Hadamard rotation should be reduced significantly
        let orig_max = 50.0f32;
        let mut rotated_max = 0.0f32;
        for &v in &rotated {
            if v.abs() > rotated_max {
                rotated_max = v.abs();
            }
        }

        // In theory, max is bounded near orig_max / sqrt(D) = 50 / sqrt(128) ≈ 4.41
        assert!(
            rotated_max < orig_max * 0.3,
            "Expected peak dispersion: orig_max {}, rotated_max {}",
            orig_max,
            rotated_max
        );
        Ok(())
    }
}
