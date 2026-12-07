mod args;
mod commands;

use std::path::Path;

use anyhow::Result;
use clap::Parser;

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
            commands::inspect::run(Path::new(&target), tensors, lang)
        }
        Commands::Run {
            target,
            prompt,
            max_tokens,
            temp,
            threads,
            draft,
        } => commands::run::run(
            Path::new(&target),
            draft.as_deref().map(Path::new),
            prompt.as_deref(),
            max_tokens,
            temp,
            threads,
            lang,
        ),
    }
}
