//! CPU compute kernels, quantization dequant/vec_dot, and zero-allocation scratch buffers.

pub mod error;
pub mod f16;
pub mod ops;
pub mod pool;
pub mod quant;
pub mod scratch;
pub mod simd_x86;

pub use error::KernelError;
pub use ops::{
    attention_gqa, rmsnorm, rope_inplace, rope_inplace_ext, softmax_inplace, swiglu_inplace,
    top_k_softmax_routing,
};
pub use quant::{dequantize_row, mat_mat_mul, mat_vec_mul, vec_dot};
pub use scratch::ScratchBuffer;
