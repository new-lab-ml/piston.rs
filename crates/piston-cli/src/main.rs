mod args;
mod commands;

use anyhow::Result;
use clap::Parser;
use piston_db::ModelParams;

use args::{Cli, Commands};

fn main() -> Result<()> {
    let cli = Cli::parse();
    let lang = cli.lang.resolve();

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
            let effective_max_tokens = max_tokens
                .or_else(|| saved.and_then(|p| p.max_tokens))
                .unwrap_or(256);
            let effective_threads = threads.or_else(|| saved.and_then(|p| p.threads));
            let system_prompt = resolved
                .model
                .as_ref()
                .and_then(|m| m.system_prompt.as_deref());

            commands::run::run(commands::run::RunOptions {
                path: &resolved.gguf_path,
                draft_path: draft_resolved.as_ref().map(|d| d.gguf_path.as_path()),
                prompt: prompt.as_deref(),
                system_prompt,
                max_tokens: effective_max_tokens,
                sampler,
                threads: effective_threads,
                lang,
            })
        }
    }
}
