use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use piston_i18n::Lang;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum LangArg {
    Auto,
    Ru,
    En,
}

impl LangArg {
    pub fn resolve(self) -> Lang {
        match self {
            Self::Auto => Lang::detect_from_env(),
            Self::Ru => Lang::Ru,
            Self::En => Lang::En,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "piston",
    version = env!("PISTON_VERSION"),
    about = "piston.rs — hybrid RAM/Disk LLM inference engine"
)]
pub struct Cli {
    /// Interface language (auto detects from terminal locale)
    #[arg(long, global = true, value_enum, default_value_t = LangArg::Auto)]
    pub lang: LangArg,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Show detected hardware, SIMD capabilities, and safe memory budget
    Hw,
    /// Inspect a GGUF file and compute a smart RAM/Disk placement plan
    Inspect {
        /// Path to the .gguf model file
        path: PathBuf,
        /// Print the first N tensor descriptors
        #[arg(long, default_value_t = 0)]
        tensors: usize,
    },
}
