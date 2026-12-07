use thiserror::Error;

/// Errors returned by the budgeted weight cache.
#[derive(Debug, Error)]
pub enum CacheError {
    #[error("I/O error while loading weight: {0}")]
    Io(#[from] piston_io::IoError),

    #[error("cannot pin {requested} bytes: exceeds total RAM budget {budget}")]
    BudgetExceeded { requested: u64, budget: u64 },
}
