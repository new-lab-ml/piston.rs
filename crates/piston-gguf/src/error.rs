use thiserror::Error;

/// Errors returned while opening or parsing a GGUF file.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid GGUF magic bytes (expected 'GGUF')")]
    InvalidMagic,

    #[error("unsupported GGUF version: {0} (supported: 2, 3)")]
    UnsupportedVersion(u32),

    #[error("unexpected end of GGUF data at offset {offset}")]
    UnexpectedEof { offset: usize },

    #[error("invalid UTF-8 string in GGUF at offset {offset}")]
    InvalidUtf8 { offset: usize },

    #[error("unknown GGUF metadata value type: {0}")]
    UnknownValueType(u32),

    #[error("invalid alignment value: {0} (must be non-zero power of two)")]
    InvalidAlignment(u64),

    #[error("invalid tensor dimensions or element count overflow for '{name}'")]
    InvalidTensorShape { name: String },

    #[error("tensor '{name}' data range [{start}..{end}] exceeds file length {file_len}")]
    TensorOutOfBounds {
        name: String,
        start: u64,
        end: u64,
        file_len: usize,
    },

    #[error("tensor payload is not in memory (opened without mmap; use piston-io WeightSource)")]
    PayloadNotInMemory,
}
