use piston_gguf::GgmlType;
use thiserror::Error;

/// Errors returned by the inference engine, tokenizer, and model loader.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] piston_gguf::GgufError),

    #[error("I/O error: {0}")]
    Io(#[from] piston_io::IoError),

    #[error("cache error: {0}")]
    Cache(#[from] piston_cache::CacheError),

    #[error("kernel error: {0}")]
    Kernel(#[from] piston_kernels::KernelError),

    #[error("missing required GGUF metadata key: {0}")]
    MissingMetadata(String),

    #[error("missing required tensor: {0}")]
    MissingTensor(String),

    #[error("unsupported model architecture '{arch}': {reason}")]
    UnsupportedArchitecture { arch: String, reason: String },

    #[error("unsupported quantization type {ty} for tensor '{tensor}'")]
    UnsupportedQuantType { tensor: String, ty: GgmlType },

    #[error("invalid shape for tensor '{tensor}': expected {expected}, got {actual:?}")]
    InvalidTensorShape {
        tensor: String,
        expected: String,
        actual: Vec<u64>,
    },

    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),

    #[error("context length exceeded: {used} tokens used, limit is {limit}")]
    ContextExceeded { used: usize, limit: usize },

    #[error("prompt produced no tokens")]
    EmptyPrompt,

    #[error("token id {0} out of vocabulary range ({1})")]
    TokenOutOfRange(u32, usize),
}
