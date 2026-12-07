use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use piston_db::{Database, ModelParams, ModelPatch, ModelRecord, NewModel};
use piston_gguf::GgufFile;
use piston_hw::format_bytes;
use piston_i18n::Lang;

pub struct ImportOptions {
    pub path: PathBuf,
    pub name: Option<String>,
    pub system: Option<String>,
    pub params: ModelParams,
    pub yes: bool,
}

pub struct EditOptions {
    pub alias: String,
    pub new_name: Option<String>,
    pub new_path: Option<PathBuf>,
    pub system: Option<String>,
    pub clear_system: bool,
    pub params: ModelParams,
}

pub struct ResolvedTarget {
    pub gguf_path: PathBuf,
    pub model: Option<ModelRecord>,
}

/// Resolves a CLI target: checks `piston-db` by alias first, then falls back to file path.
pub fn resolve_target(target: &str) -> Result<ResolvedTarget> {
    if let Ok(db) = Database::open_default()
        && let Some(record) = db.get_model(target)?
    {
        return Ok(ResolvedTarget {
            gguf_path: record.gguf_path.clone(),
            model: Some(record),
        });
    }
    Ok(ResolvedTarget {
        gguf_path: PathBuf::from(target),
        model: None,
    })
}

pub fn default_alias_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("model")
        .to_string()
}

pub fn run_import(opts: ImportOptions, lang: Lang) -> Result<()> {
    let canonical = std::fs::canonicalize(&opts.path).with_context(|| {
        format!(
            "{}: {}",
            lang.tr("Файл не найден", "File not found"),
            opts.path.display()
        )
    })?;

    let gguf = GgufFile::open(&canonical).with_context(|| {
        format!(
            "{}: {}",
            lang.tr("Некорректный GGUF-файл", "Invalid GGUF file"),
            canonical.display()
        )
    })?;
    let summary = gguf.summary();
    println!(
        "{}: {} | {}: {} | {}: {} | {}: {}",
        lang.tr("Файл", "File"),
        canonical.display(),
        lang.tr("Архитектура", "Arch"),
        summary.architecture,
        lang.tr("Тензоры", "Tensors"),
        summary.tensor_count,
        lang.tr("Размер", "Size"),
        format_bytes(summary.file_size_bytes),
    );

    let default_alias = default_alias_from_path(&canonical);
    let interactive = !opts.yes && io::stdin().is_terminal();

    let alias = match opts.name {
        Some(n) => n,
        None if interactive => {
            let prompt = format!(
                "{} [{}]: ",
                lang.tr("Название модели", "Model name"),
                default_alias
            );
            let input = prompt_line(&prompt)?;
            if input.is_empty() {
                default_alias
            } else {
                input
            }
        }
        None => default_alias,
    };

    let system_prompt = match opts.system {
        Some(s) => Some(s),
        None if interactive => {
            let prompt = format!(
                "{}: ",
                lang.tr(
                    "Системный промпт (Enter — пропустить)",
                    "System prompt (Enter to skip)"
                )
            );
            let input = prompt_line(&prompt)?;
            if input.is_empty() { None } else { Some(input) }
        }
        None => None,
    };

    let mut params = opts.params;
    if params.temperature.is_none() && interactive {
        let prompt = format!(
            "{}: ",
            lang.tr(
                "Temperature (Enter — по умолчанию 0.6)",
                "Temperature (Enter for default 0.6)"
            )
        );
        let input = prompt_line(&prompt)?;
        if !input.is_empty() {
            let parsed: f32 = input.parse().with_context(|| {
                format!(
                    "{}: '{input}'",
                    lang.tr("Некорректное значение temperature", "Invalid temperature")
                )
            })?;
            params.temperature = Some(parsed);
        }
    }

    let db = Database::open_default()?;
    let record = db.add_model(NewModel {
        alias,
        gguf_path: canonical,
        system_prompt,
        params,
    })?;

    println!(
        "{}: '{}' -> {}",
        lang.tr("Модель импортирована", "Imported model"),
        record.alias,
        record.gguf_path.display()
    );
    Ok(())
}

pub fn run_list(lang: Lang) -> Result<()> {
    let db = Database::open_default()?;
    let models = db.list_models()?;
    if models.is_empty() {
        println!(
            "{}",
            lang.tr(
                "Реестр моделей пуст. Импортируйте модель: piston import <путь.gguf>",
                "No models registered yet. Import one with: piston import <path.gguf>"
            )
        );
        return Ok(());
    }

    struct RowView {
        name: String,
        size: String,
        path: String,
        settings: String,
    }

    let rows: Vec<RowView> = models
        .into_iter()
        .map(|m| {
            let size = match std::fs::metadata(&m.gguf_path) {
                Ok(meta) => format_bytes(meta.len()),
                Err(_) => lang.tr("[нет файла]", "[missing]").to_string(),
            };
            let mut settings = m.params.format_summary();
            if let Some(ref sys) = m.system_prompt {
                let preview = truncate_preview(sys, 28);
                if settings == "default" {
                    settings = format!("system=\"{preview}\"");
                } else {
                    settings.push_str(&format!(", system=\"{preview}\""));
                }
            }
            RowView {
                name: m.alias,
                size,
                path: m.gguf_path.display().to_string(),
                settings,
            }
        })
        .collect();

    let h_name = lang.tr("НАЗВАНИЕ", "NAME");
    let h_size = lang.tr("РАЗМЕР", "SIZE");
    let h_path = lang.tr("ПУТЬ", "PATH");
    let h_settings = lang.tr("НАСТРОЙКИ", "SETTINGS");

    let w_name = rows
        .iter()
        .map(|r| r.name.chars().count())
        .max()
        .unwrap_or(0)
        .max(h_name.chars().count());
    let w_size = rows
        .iter()
        .map(|r| r.size.chars().count())
        .max()
        .unwrap_or(0)
        .max(h_size.chars().count());
    let w_path = rows
        .iter()
        .map(|r| r.path.chars().count())
        .max()
        .unwrap_or(0)
        .max(h_path.chars().count());

    println!(
        "{:<w_name$}  {:<w_size$}  {:<w_path$}  {}",
        h_name, h_size, h_path, h_settings
    );
    for r in rows {
        println!(
            "{:<w_name$}  {:<w_size$}  {:<w_path$}  {}",
            r.name, r.size, r.path, r.settings
        );
    }
    Ok(())
}

pub fn run_edit(opts: EditOptions, lang: Lang) -> Result<()> {
    let db = Database::open_default()?;
    let existing = db.get_model(&opts.alias)?.with_context(|| {
        format!(
            "{}: '{}'",
            lang.tr("Модель не найдена", "Model not found"),
            opts.alias
        )
    })?;

    let has_flags = opts.new_name.is_some()
        || opts.new_path.is_some()
        || opts.system.is_some()
        || opts.clear_system
        || !opts.params.is_empty();

    let mut patch = ModelPatch::default();
    let mut merged_params = existing.params.clone();

    if has_flags {
        patch.new_alias = opts.new_name;
        if let Some(p) = opts.new_path {
            let canonical = std::fs::canonicalize(&p).with_context(|| {
                format!(
                    "{}: {}",
                    lang.tr("Файл не найден", "File not found"),
                    p.display()
                )
            })?;
            GgufFile::open(&canonical).with_context(|| {
                format!(
                    "{}: {}",
                    lang.tr("Некорректный GGUF-файл", "Invalid GGUF file"),
                    canonical.display()
                )
            })?;
            patch.gguf_path = Some(canonical);
        }
        if opts.clear_system {
            patch.system_prompt = Some(None);
        } else if let Some(s) = opts.system {
            patch.system_prompt = Some(Some(s));
        }
        merge_params(&mut merged_params, &opts.params);
        if !opts.params.is_empty() {
            patch.params = Some(merged_params);
        }
    } else if io::stdin().is_terminal() {
        let name_in = prompt_line(&format!(
            "{} [{}]: ",
            lang.tr("Название модели", "Model name"),
            existing.alias
        ))?;
        if !name_in.is_empty() && name_in != existing.alias {
            patch.new_alias = Some(name_in);
        }

        let cur_sys = existing.system_prompt.as_deref().unwrap_or("");
        let sys_in = prompt_line(&format!(
            "{} [{}]: ",
            lang.tr(
                "Системный промпт ('-' чтобы очистить)",
                "System prompt ('-' to clear)"
            ),
            if cur_sys.is_empty() { "none" } else { cur_sys }
        ))?;
        if sys_in == "-" {
            patch.system_prompt = Some(None);
        } else if !sys_in.is_empty() {
            patch.system_prompt = Some(Some(sys_in));
        }

        let cur_temp = merged_params
            .temperature
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "default".to_string());
        let temp_in = prompt_line(&format!("Temperature [{cur_temp}]: "))?;
        if !temp_in.is_empty() {
            let parsed: f32 = temp_in.parse().with_context(|| {
                format!(
                    "{}: '{temp_in}'",
                    lang.tr("Некорректное значение temperature", "Invalid temperature")
                )
            })?;
            merged_params.temperature = Some(parsed);
            patch.params = Some(merged_params);
        }
    } else {
        bail!(
            "{}",
            lang.tr(
                "Укажите параметры для изменения (например --temp, --system, --name)",
                "Specify fields to update (e.g. --temp, --system, --name)"
            )
        );
    }

    let updated = db.update_model(&opts.alias, patch)?;
    println!(
        "{}: '{}' ({})",
        lang.tr("Модель обновлена", "Updated model"),
        updated.alias,
        updated.params.format_summary()
    );
    Ok(())
}

pub fn run_rm(alias: &str, lang: Lang) -> Result<()> {
    let db = Database::open_default()?;
    let removed = db.remove_model(alias)?;
    println!(
        "{}: '{}' ({}: {})",
        lang.tr("Удалено из реестра", "Removed from registry"),
        removed.alias,
        lang.tr("файл на диске сохранён", "disk file kept"),
        removed.gguf_path.display()
    );
    Ok(())
}

fn merge_params(dst: &mut ModelParams, src: &ModelParams) {
    if src.temperature.is_some() {
        dst.temperature = src.temperature;
    }
    if src.top_k.is_some() {
        dst.top_k = src.top_k;
    }
    if src.top_p.is_some() {
        dst.top_p = src.top_p;
    }
    if src.min_p.is_some() {
        dst.min_p = src.min_p;
    }
    if src.repeat_penalty.is_some() {
        dst.repeat_penalty = src.repeat_penalty;
    }
    if src.max_tokens.is_some() {
        dst.max_tokens = src.max_tokens;
    }
    if src.context_len.is_some() {
        dst.context_len = src.context_len;
    }
    if src.threads.is_some() {
        dst.threads = src.threads;
    }
    if src.ram_budget_bytes.is_some() {
        dst.ram_budget_bytes = src.ram_budget_bytes;
    }
}

fn prompt_line(prompt: &str) -> Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let single_line = text.replace('\n', " ");
    let count = single_line.chars().count();
    if count <= max_chars {
        single_line
    } else {
        let head: String = single_line
            .chars()
            .take(max_chars.saturating_sub(1))
            .collect();
        format!("{head}…")
    }
}
