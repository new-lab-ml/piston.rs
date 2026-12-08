use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use piston_db::{Database, ModelParams};
use piston_gguf::GgufFile;
use piston_hw::format_bytes;
use piston_i18n::Lang;
use piston_server::{ModelEntry, ServerConfig};

use crate::commands::db::{default_alias_from_path, resolve_target};

pub fn run(models: Vec<String>, port: u16, threads: Option<usize>, lang: Lang) -> Result<()> {
    let entries = if models.is_empty() {
        load_all_from_db(lang)?
    } else {
        resolve_explicit_models(&models, lang)?
    };

    println!(
        "{} http://127.0.0.1:{port}",
        lang.tr(
            "Запуск OpenAI-совместимого API сервера на",
            "Starting OpenAI-compatible API server on",
        )
    );
    println!(
        "{}: {}",
        lang.tr("Модели", "Models"),
        entries
            .iter()
            .map(|e| e.id.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "{}: GET /v1/models, POST /v1/chat/completions, POST /v1/responses, GET /health",
        lang.tr("Эндпоинты", "Endpoints")
    );
    println!(
        "{}",
        lang.tr("Нажмите Ctrl+C для остановки.", "Press Ctrl+C to stop.")
    );

    let rt = tokio::runtime::Runtime::new().context("Failed to initialize Tokio runtime")?;
    rt.block_on(piston_server::serve(ServerConfig {
        port,
        threads,
        models: entries,
    }))
    .map_err(anyhow::Error::from)
}

fn load_all_from_db(lang: Lang) -> Result<Vec<ModelEntry>> {
    let db = Database::open_default()?;
    let records = db.list_models()?;
    if records.is_empty() {
        bail!(
            "{}",
            lang.tr(
                "Реестр моделей пуст. Импортируйте модель (`piston import <путь.gguf>`) или передайте `-m <модель>`.",
                "No models registered in database. Import one (`piston import <path.gguf>`) or pass `-m <model>`."
            )
        );
    }

    let mut entries = Vec::with_capacity(records.len());
    for rec in records {
        let gguf = GgufFile::open(&rec.gguf_path).with_context(|| {
            format!(
                "{}: '{}' ({})",
                lang.tr(
                    "Не удалось открыть GGUF-файл модели",
                    "Failed to open GGUF file for model"
                ),
                rec.alias,
                rec.gguf_path.display()
            )
        })?;
        let summary = gguf.summary();
        println!(
            "  • {} ({}, {})",
            rec.alias,
            summary.architecture,
            format_bytes(summary.file_size_bytes)
        );
        entries.push(ModelEntry {
            id: rec.alias,
            gguf_path: rec.gguf_path,
            system_prompt: rec.system_prompt,
            params: rec.params,
            created_at: rec.created_at,
        });
    }
    Ok(entries)
}

fn resolve_explicit_models(targets: &[String], lang: Lang) -> Result<Vec<ModelEntry>> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    let mut seen_ids = HashSet::new();
    let mut entries = Vec::with_capacity(targets.len());

    for raw in targets {
        let target = raw.trim();
        if target.is_empty() {
            continue;
        }
        let resolved = resolve_target(target)?;
        let gguf = GgufFile::open(&resolved.gguf_path).with_context(|| {
            format!(
                "{}: '{}' ({})",
                lang.tr(
                    "Не удалось открыть GGUF-файл модели",
                    "Failed to open GGUF file for model"
                ),
                target,
                resolved.gguf_path.display()
            )
        })?;
        let summary = gguf.summary();

        let (id, system_prompt, params, created_at) = match resolved.model {
            Some(rec) => (rec.alias, rec.system_prompt, rec.params, rec.created_at),
            None => (
                default_alias_from_path(&resolved.gguf_path),
                None,
                ModelParams::default(),
                now,
            ),
        };

        if !seen_ids.insert(id.clone()) {
            continue;
        }

        println!(
            "  • {} ({}, {})",
            id,
            summary.architecture,
            format_bytes(summary.file_size_bytes)
        );

        entries.push(ModelEntry {
            id,
            gguf_path: resolved.gguf_path,
            system_prompt,
            params,
            created_at,
        });
    }

    if entries.is_empty() {
        bail!(
            "{}",
            lang.tr(
                "Не указано ни одной валидной модели для запуска сервера.",
                "No valid models specified for server."
            )
        );
    }

    Ok(entries)
}
