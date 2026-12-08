//! CPU compute kernels, quantization dequant/vec_dot, and zero-allocation scratch buffers.

pub mod error;
pub mod f16;
pub mod ops;
pub mod pool;
pub mod quant;
pub mod scratch;
pub mod sealkv;
pub mod simd_x86;

pub use error::KernelError;
pub use ops::{
    add_inplace, attention_gqa, attention_gqa_batch, attention_gqa_batch_masked, rmsnorm,
    rmsnorm_batch, rope_inplace, rope_inplace_ext, softmax_inplace, swiglu_batch_fused,
    swiglu_inplace, top_k_softmax_routing,
};
pub use quant::{dequantize_row, is_supported_quant_type, mat_mat_mul, mat_vec_mul, vec_dot};
pub use scratch::ScratchBuffer;
pub use sealkv::{
    LayerSealKvCache, SEAL_BLOCK_TOKENS, SealBits, SealedKvBlock, attention_gqa_sealkv,
    attention_gqa_sealkv_batch, seal_kv_block,
};
