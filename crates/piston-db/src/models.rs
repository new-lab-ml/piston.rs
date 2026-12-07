use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Per-model inference and runtime configuration stored in `params_json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelParams {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub max_tokens: Option<usize>,
    pub context_len: Option<usize>,
    pub threads: Option<usize>,
    pub ram_budget_bytes: Option<u64>,
}

impl ModelParams {
    /// Returns `true` if no parameter overrides are set.
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.min_p.is_none()
            && self.repeat_penalty.is_none()
            && self.max_tokens.is_none()
            && self.context_len.is_none()
            && self.threads.is_none()
            && self.ram_budget_bytes.is_none()
    }

    /// Formats a compact human-readable summary of non-default parameters.
    pub fn format_summary(&self) -> String {
        let mut parts = Vec::new();
        if let Some(t) = self.temperature {
            parts.push(format!("temp={t:.2}"));
        }
        if let Some(k) = self.top_k {
            parts.push(format!("top_k={k}"));
        }
        if let Some(p) = self.top_p {
            parts.push(format!("top_p={p:.2}"));
        }
        if let Some(m) = self.min_p {
            parts.push(format!("min_p={m:.2}"));
        }
        if let Some(rp) = self.repeat_penalty {
            parts.push(format!("rep={rp:.2}"));
        }
        if let Some(n) = self.max_tokens {
            parts.push(format!("max_tok={n}"));
        }
        if let Some(ctx) = self.context_len {
            parts.push(format!("ctx={ctx}"));
        }
        if let Some(th) = self.threads {
            parts.push(format!("threads={th}"));
        }
        if let Some(ram) = self.ram_budget_bytes {
            let gib = ram as f64 / (1024.0 * 1024.0 * 1024.0);
            parts.push(format!("ram={gib:.1}GiB"));
        }
        if parts.is_empty() {
            "default".to_string()
        } else {
            parts.join(", ")
        }
    }
}

/// Registered model entry stored in the `models` table.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRecord {
    pub id: i64,
    pub alias: String,
    pub gguf_path: PathBuf,
    pub system_prompt: Option<String>,
    pub params: ModelParams,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Input payload for registering a new model.
#[derive(Debug, Clone)]
pub struct NewModel {
    pub alias: String,
    pub gguf_path: PathBuf,
    pub system_prompt: Option<String>,
    pub params: ModelParams,
}

/// Partial update payload for editing an existing model.
///
/// Outer `Option` controls whether the field is updated (`Some`) or kept (`None`).
#[derive(Debug, Clone, Default)]
pub struct ModelPatch {
    pub new_alias: Option<String>,
    pub gguf_path: Option<PathBuf>,
    pub system_prompt: Option<Option<String>>,
    pub params: Option<ModelParams>,
}

/// Registered user entry stored in the `users` table (for `--auth` in server/web).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserRecord {
    pub id: i64,
    pub username: String,
    pub password_hash: String,
    pub role: String,
    pub created_at: i64,
}
