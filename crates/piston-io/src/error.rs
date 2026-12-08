use thiserror::Error;

/// Errors returned by weight I/O and prefetch operations.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("GGUF error: {0}")]
    Gguf(#[from] piston_gguf::GgufError),

    #[error("tensor '{name}' has unknown byte size")]
    UnknownTensorSize { name: String },

    #[error("invalid slice range [{offset}..{end}) for tensor '{name}' of size {total}")]
    SliceOutOfBounds {
        name: String,
        offset: u64,
        end: u64,
        total: u64,
    },

    #[error("destination buffer length {actual} does not match expected {expected}")]
    BufferSizeMismatch { expected: usize, actual: usize },

    #[error("prefetch worker channel disconnected")]
    PrefetchDisconnected,

    #[error("failed to allocate {bytes} bytes aligned to {align} bytes")]
    AllocationFailed { bytes: usize, align: usize },
}
