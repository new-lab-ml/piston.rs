mod args;
mod commands;

use anyhow::Result;
use clap::Parser;
use piston_db::ModelParams;
use piston_engine::EngineError;
use piston_i18n::Lang;

use args::{Cli, Commands};

fn main() {
    let cli = Cli::parse();
    let lang = cli.lang.resolve();
    if let Err(err) = dispatch(cli, lang) {
        eprintln!(
            "{}: {}",
            lang.tr("Ошибка", "Error"),
            format_error(&err, lang)
        );
        std::process::exit(1);
    }
}

pub(crate) fn format_error(err: &anyhow::Error, lang: Lang) -> String {
    if let Some(engine_err) = err.chain().find_map(|e| e.downcast_ref::<EngineError>()) {
        let detail = match engine_err {
            EngineError::UnsupportedArchitecture { arch, reason } => format!(
                "{} '{arch}': {reason}",
                lang.tr("архитектура не поддерживается", "unsupported architecture")
            ),
            EngineError::UnsupportedQuantType { tensor, ty } => format!(
                "{} {ty} {} '{tensor}'",
                lang.tr(
                    "неподдерживаемый тип квантизации",
                    "unsupported quantization type"
                ),
                lang.tr("для тензора", "for tensor")
            ),
            EngineError::MissingTensor(name) => format!(
                "{}: {name}",
                lang.tr("отсутствует обязательный тензор", "missing required tensor")
            ),
            EngineError::MissingMetadata(key) => format!(
                "{}: {key}",
                lang.tr(
                    "отсутствует ключ метаданных GGUF",
                    "missing GGUF metadata key"
                )
            ),
            EngineError::InvalidTensorShape {
                tensor,
                expected,
                actual,
            } => format!(
                "{} '{tensor}': {} {expected}, {} {actual:?}",
                lang.tr("некорректная форма тензора", "invalid tensor shape"),
                lang.tr("ожидалось", "expected"),
                lang.tr("получено", "got")
            ),
            EngineError::ContextExceeded { used, limit } => format!(
                "{} ({used}/{limit}). {}",
                lang.tr("контекстное окно заполнено", "context window full"),
                lang.tr("Используйте /reset для очистки", "Use /reset to clear")
            ),
            EngineError::EmptyPrompt => lang
                .tr("промпт не содержит токенов", "prompt produced no tokens")
                .to_string(),
            _ => engine_err.to_string(),
        };
        let top = err.to_string();
        if top != engine_err.to_string() {
            return format!("{top} ({detail})");
        }
        return detail;
    }
    format!("{err:#}")
}

fn dispatch(cli: Cli, lang: Lang) -> Result<()> {
    match cli.command {
        Commands::Hw => {
            commands::hw::run(lang);
            Ok(())
        }
        Commands::Inspect { target, tensors } => {
            let resolved = commands::db::resolve_target(&target)?;
            commands::inspect::run(&resolved.gguf_path, tensors, lang)
        }
        Commands::Import {
            path,
            name,
            system,
            temp,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            max_tokens,
            ctx,
            threads,
            yes,
        } => commands::db::run_import(
            commands::db::ImportOptions {
                path,
                name,
                system,
                params: ModelParams {
                    temperature: temp,
                    top_k,
                    top_p,
                    min_p,
                    repeat_penalty,
                    max_tokens,
                    context_len: ctx,
                    threads,
                    ram_budget_bytes: None,
                },
                yes,
            },
            lang,
        ),
        Commands::List => commands::db::run_list(lang),
        Commands::Edit {
            alias,
            name,
            path,
            system,
            clear_system,
            temp,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            max_tokens,
            ctx,
            threads,
        } => commands::db::run_edit(
            commands::db::EditOptions {
                alias,
                new_name: name,
                new_path: path,
                system,
                clear_system,
                params: ModelParams {
                    temperature: temp,
                    top_k,
                    top_p,
                    min_p,
                    repeat_penalty,
                    max_tokens,
                    context_len: ctx,
                    threads,
                    ram_budget_bytes: None,
                },
            },
            lang,
        ),
        Commands::Rm { alias } => commands::db::run_rm(&alias, lang),
        Commands::Run {
            target,
            prompt,
            max_tokens,
            temp,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            seed,
            threads,
            draft,
            no_draft,
        } => {
            let resolved = commands::db::resolve_target(&target)?;
            let draft_resolved = draft
                .as_deref()
                .map(commands::db::resolve_target)
                .transpose()?;
            let saved = resolved.model.as_ref().map(|m| &m.params);
            let defaults = piston_engine::SamplerConfig::default();

            let sampler = piston_engine::SamplerConfig {
                temperature: temp
                    .or_else(|| saved.and_then(|p| p.temperature))
                    .unwrap_or(defaults.temperature),
                top_k: top_k
                    .or_else(|| saved.and_then(|p| p.top_k))
                    .unwrap_or(defaults.top_k),
                top_p: top_p
                    .or_else(|| saved.and_then(|p| p.top_p))
                    .unwrap_or(defaults.top_p),
                min_p: min_p
                    .or_else(|| saved.and_then(|p| p.min_p))
                    .unwrap_or(defaults.min_p),
                repeat_penalty: repeat_penalty
                    .or_else(|| saved.and_then(|p| p.repeat_penalty))
                    .unwrap_or(defaults.repeat_penalty),
                seed,
            };
            let effective_max_tokens = max_tokens.or_else(|| saved.and_then(|p| p.max_tokens));
            let effective_threads = threads.or_else(|| saved.and_then(|p| p.threads));
            let system_prompt = resolved
                .model
                .as_ref()
                .and_then(|m| m.system_prompt.as_deref());

            commands::run::run(commands::run::RunOptions {
                path: &resolved.gguf_path,
                draft_path: draft_resolved.as_ref().map(|d| d.gguf_path.as_path()),
                no_draft,
                prompt: prompt.as_deref(),
                system_prompt,
                max_tokens: effective_max_tokens,
                sampler,
                threads: effective_threads,
                lang,
            })
        }
        Commands::Server {
            models,
            port,
            threads,
        } => commands::server::run(models, port, threads, lang),
    }
}
