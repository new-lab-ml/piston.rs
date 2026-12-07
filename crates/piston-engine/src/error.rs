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

    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),

    #[error("token id {0} out of vocabulary range ({1})")]
    TokenOutOfRange(u32, usize),
}
