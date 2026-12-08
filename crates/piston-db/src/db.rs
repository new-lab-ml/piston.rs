use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, ErrorCode, OptionalExtension, Row, params};

use crate::error::{DbError, DbResult};
use crate::models::{ModelParams, ModelPatch, ModelRecord, NewModel, UserRecord};

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS models (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    alias         TEXT NOT NULL UNIQUE,
    gguf_path     TEXT NOT NULL,
    system_prompt TEXT,
    params_json   TEXT NOT NULL DEFAULT '{}',
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'user',
    created_at    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS draft_prefs (
    model_path      TEXT PRIMARY KEY,
    suppress_prompt INTEGER NOT NULL DEFAULT 0,
    draft_path      TEXT,
    updated_at      INTEGER NOT NULL
);
"#;

/// SQLite-backed local registry for models and users.
pub struct Database {
    conn: Connection,
}

impl Database {
    /// Returns the default database path (`~/.local/share/piston/piston.db`,
    /// or `$PISTON_DB_PATH` / `$XDG_DATA_HOME/piston/piston.db` when set).
    pub fn default_db_path() -> DbResult<PathBuf> {
        if let Ok(explicit) = std::env::var("PISTON_DB_PATH") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed));
            }
        }
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join("piston").join("piston.db"));
            }
        }
        let home = std::env::var("HOME").map_err(|_| DbError::NoDataDir)?;
        let trimmed = home.trim();
        if trimmed.is_empty() {
            return Err(DbError::NoDataDir);
        }
        Ok(PathBuf::from(trimmed)
            .join(".local")
            .join("share")
            .join("piston")
            .join("piston.db"))
    }

    /// Opens (and initializes if needed) the database at [`Self::default_db_path`].
    pub fn open_default() -> DbResult<Self> {
        let path = Self::default_db_path()?;
        Self::open(&path)
    }

    /// Opens (and initializes if needed) a SQLite database at `path`.
    pub fn open(path: &Path) -> DbResult<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        Self::from_connection(conn)
    }

    /// Creates an isolated in-memory SQLite database (useful for tests).
    pub fn open_in_memory() -> DbResult<Self> {
        let conn = Connection::open_in_memory()?;
        Self::from_connection(conn)
    }

    fn from_connection(conn: Connection) -> DbResult<Self> {
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.execute_batch(SCHEMA_SQL)?;
        Ok(Self { conn })
    }

    /// Inserts a new model entry and returns the stored record.
    pub fn add_model(&self, input: NewModel) -> DbResult<ModelRecord> {
        let alias = validate_alias(&input.alias)?;
        let path_str = input.gguf_path.to_string_lossy().into_owned();
        let params_json = serde_json::to_string(&input.params)?;
        let system_prompt = normalize_system_prompt(input.system_prompt);
        let now = unix_timestamp_secs();

        let res = self.conn.execute(
            "INSERT INTO models (alias, gguf_path, system_prompt, params_json, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![alias, path_str, system_prompt, params_json, now, now],
        );

        match res {
            Ok(_) => self
                .get_model(&alias)?
                .ok_or_else(|| DbError::ModelNotFound(alias)),
            Err(err) if is_unique_violation(&err) => Err(DbError::DuplicateAlias(alias)),
            Err(err) => Err(DbError::Sqlite(err)),
        }
    }

    /// Looks up a registered model by exact `alias`.
    pub fn get_model(&self, alias: &str) -> DbResult<Option<ModelRecord>> {
        let trimmed = alias.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let mut stmt = self.conn.prepare(
            "SELECT id, alias, gguf_path, system_prompt, params_json, created_at, updated_at
             FROM models
             WHERE alias = ?1",
        )?;
        stmt.query_row(params![trimmed], row_to_model)
            .optional()
            .map_err(DbError::Sqlite)
    }

    /// Lists all registered models ordered by alias.
    pub fn list_models(&self) -> DbResult<Vec<ModelRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, alias, gguf_path, system_prompt, params_json, created_at, updated_at
             FROM models
             ORDER BY alias COLLATE NOCASE ASC",
        )?;
        let rows = stmt.query_map([], row_to_model)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Updates an existing model identified by `alias` and returns the updated record.
    pub fn update_model(&self, alias: &str, patch: ModelPatch) -> DbResult<ModelRecord> {
        let existing = self
            .get_model(alias)?
            .ok_or_else(|| DbError::ModelNotFound(alias.trim().to_string()))?;

        let target_alias = match patch.new_alias {
            Some(ref new_a) => validate_alias(new_a)?,
            None => existing.alias.clone(),
        };
        let gguf_path = patch
            .gguf_path
            .unwrap_or(existing.gguf_path)
            .to_string_lossy()
            .into_owned();
        let system_prompt = match patch.system_prompt {
            Some(sp) => normalize_system_prompt(sp),
            None => existing.system_prompt,
        };
        let params = patch.params.unwrap_or(existing.params);
        let params_json = serde_json::to_string(&params)?;
        let now = unix_timestamp_secs();

        let res = self.conn.execute(
            "UPDATE models
             SET alias = ?1, gguf_path = ?2, system_prompt = ?3, params_json = ?4, updated_at = ?5
             WHERE id = ?6",
            params![
                target_alias,
                gguf_path,
                system_prompt,
                params_json,
                now,
                existing.id
            ],
        );

        match res {
            Ok(_) => self
                .get_model(&target_alias)?
                .ok_or_else(|| DbError::ModelNotFound(target_alias)),
            Err(err) if is_unique_violation(&err) => Err(DbError::DuplicateAlias(target_alias)),
            Err(err) => Err(DbError::Sqlite(err)),
        }
    }

    /// Removes a model entry by `alias` (does not delete the `.gguf` file on disk).
    pub fn remove_model(&self, alias: &str) -> DbResult<ModelRecord> {
        let existing = self
            .get_model(alias)?
            .ok_or_else(|| DbError::ModelNotFound(alias.trim().to_string()))?;
        self.conn
            .execute("DELETE FROM models WHERE id = ?1", params![existing.id])?;
        Ok(existing)
    }

    /// Returns `true` if the user chose "skip and don't show again" for draft model prompts on `model_path`.
    pub fn is_draft_prompt_suppressed(&self, model_path: &Path) -> DbResult<bool> {
        let key = model_path.to_string_lossy();
        let val: Option<i64> = self
            .conn
            .query_row(
                "SELECT suppress_prompt FROM draft_prefs WHERE model_path = ?1",
                params![key.as_ref()],
                |row| row.get(0),
            )
            .optional()?;
        Ok(val.unwrap_or(0) != 0)
    }

    /// Persists whether draft download prompts should be suppressed for `model_path`.
    pub fn set_draft_prompt_suppressed(&self, model_path: &Path, suppressed: bool) -> DbResult<()> {
        let key = model_path.to_string_lossy();
        let now = unix_timestamp_secs();
        self.conn.execute(
            "INSERT INTO draft_prefs (model_path, suppress_prompt, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(model_path) DO UPDATE SET
               suppress_prompt = excluded.suppress_prompt,
               updated_at = excluded.updated_at",
            params![key.as_ref(), i64::from(suppressed), now],
        )?;
        Ok(())
    }

    /// Returns a previously saved draft model path for `model_path`, if any.
    pub fn get_saved_draft_path(&self, model_path: &Path) -> DbResult<Option<PathBuf>> {
        let key = model_path.to_string_lossy();
        let val: Option<Option<String>> = self
            .conn
            .query_row(
                "SELECT draft_path FROM draft_prefs WHERE model_path = ?1",
                params![key.as_ref()],
                |row| row.get(0),
            )
            .optional()?;
        Ok(val.flatten().map(PathBuf::from))
    }

    /// Saves a default draft model path for `model_path`.
    pub fn set_saved_draft_path(&self, model_path: &Path, draft_path: &Path) -> DbResult<()> {
        let key = model_path.to_string_lossy();
        let dkey = draft_path.to_string_lossy();
        let now = unix_timestamp_secs();
        self.conn.execute(
            "INSERT INTO draft_prefs (model_path, suppress_prompt, draft_path, updated_at)
             VALUES (?1, 0, ?2, ?3)
             ON CONFLICT(model_path) DO UPDATE SET
               draft_path = excluded.draft_path,
               updated_at = excluded.updated_at",
            params![key.as_ref(), dkey.as_ref(), now],
        )?;
        Ok(())
    }

    /// Inserts a new user (for `--auth` in Stage 6/7).
    pub fn create_user(
        &self,
        username: &str,
        password_hash: &str,
        role: &str,
    ) -> DbResult<UserRecord> {
        let clean_name = validate_alias(username)?;
        let now = unix_timestamp_secs();
        let res = self.conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![clean_name, password_hash, role, now],
        );
        match res {
            Ok(_) => self
                .get_user(&clean_name)?
                .ok_or_else(|| DbError::UserNotFound(clean_name)),
            Err(err) if is_unique_violation(&err) => Err(DbError::DuplicateUser(clean_name)),
            Err(err) => Err(DbError::Sqlite(err)),
        }
    }

    /// Looks up a user by `username`.
    pub fn get_user(&self, username: &str) -> DbResult<Option<UserRecord>> {
        let trimmed = username.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let mut stmt = self.conn.prepare(
            "SELECT id, username, password_hash, role, created_at
             FROM users
             WHERE username = ?1",
        )?;
        stmt.query_row(params![trimmed], |row| {
            Ok(UserRecord {
                id: row.get(0)?,
                username: row.get(1)?,
                password_hash: row.get(2)?,
                role: row.get(3)?,
                created_at: row.get(4)?,
            })
        })
        .optional()
        .map_err(DbError::Sqlite)
    }
}

fn validate_alias(raw: &str) -> DbResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DbError::InvalidAlias(raw.to_string()));
    }
    Ok(trimmed.to_string())
}

fn normalize_system_prompt(raw: Option<String>) -> Option<String> {
    raw.and_then(|s| {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

fn row_to_model(row: &Row<'_>) -> rusqlite::Result<ModelRecord> {
    let path_str: String = row.get(2)?;
    let params_json: String = row.get(4)?;
    let params: ModelParams = serde_json::from_str(&params_json).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(err))
    })?;
    Ok(ModelRecord {
        id: row.get(0)?,
        alias: row.get(1)?,
        gguf_path: PathBuf::from(path_str),
        system_prompt: row.get(3)?,
        params,
        created_at: row.get(5)?,
        updated_at: row.get(6)?,
    })
}

fn is_unique_violation(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error {
                code: ErrorCode::ConstraintViolation,
                ..
            },
            _
        )
    )
}

fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
