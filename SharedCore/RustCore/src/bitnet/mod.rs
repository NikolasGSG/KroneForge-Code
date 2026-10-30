//! BitNet b1.58 Edge-Native Ternary Computation & Fault-Tolerance Engine.
//!
//! Provides ultra-low-power ternary arithmetic ($\{-1, 0, +1\}$), 2-bit I2_S SIMD unpacking,
//! table-lookup (TL1/TL2) GEMM acceleration, GPU PTX ternary dispatch, and ReTern TCiM fault-tolerance.

pub mod bitnet_i2s_simd_kernel;
pub mod bitnet_tl_lut_kernel;
pub mod bitnet_gpu_ternary_kernel;
pub mod retern_fault_tolerance;

pub use bitnet_i2s_simd_kernel::{BitNetI2sSimdKernel, TernaryWeightMatrixI2S, BitNetError};
pub use bitnet_tl_lut_kernel::{BitNetTlLutKernel, PackedTlMatrix, TlGroupSize};
pub use bitnet_gpu_ternary_kernel::{BitNetGpuTernaryKernel, GpuTernaryConfig, GpuTernaryDeviceCapabilities};
pub use retern_fault_tolerance::{ReTernEngine, FaultMap, StuckAtFault, ReTernTransformationResult};
