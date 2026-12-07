use thiserror::Error;

/// Errors returned by `piston-db` storage operations.
#[derive(Debug, Error)]
pub enum DbError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid model alias: '{0}'")]
    InvalidAlias(String),

    #[error("model alias already exists: '{0}'")]
    DuplicateAlias(String),

    #[error("model not found: '{0}'")]
    ModelNotFound(String),

    #[error("username already exists: '{0}'")]
    DuplicateUser(String),

    #[error("user not found: '{0}'")]
    UserNotFound(String),

    #[error("could not determine local data directory for piston.db")]
    NoDataDir,
}

pub type DbResult<T> = Result<T, DbError>;
