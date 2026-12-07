mod args;
mod commands;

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
        Commands::Inspect { path, tensors } => commands::inspect::run(&path, tensors, lang),
    }
}
