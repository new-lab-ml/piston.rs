use piston_gguf::GgmlType;
use thiserror::Error;

/// Errors returned by CPU kernel and dequantization routines.
#[derive(Debug, Error)]
pub enum KernelError {
    #[error("unsupported GGML quantization type: {0}")]
    UnsupportedQuantType(GgmlType),

    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error(
        "corrupted or truncated quantized buffer for {ty}: expected {expected} bytes, got {actual}"
    )]
    TruncatedBuffer {
        ty: GgmlType,
        expected: usize,
        actual: usize,
    },
}
