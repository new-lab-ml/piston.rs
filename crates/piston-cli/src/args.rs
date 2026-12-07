use clap::{ArgAction, Parser, Subcommand, ValueEnum};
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
    disable_version_flag = true,
    about = "piston.rs — hybrid RAM/Disk LLM inference engine"
)]
pub struct Cli {
    /// Print version
    #[arg(short = 'v', long = "version", action = ArgAction::Version)]
    _version: Option<bool>,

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
    /// Inspect a GGUF model (file path or registered model name) and plan RAM/Disk usage
    Inspect {
        /// Path to a .gguf file (or registered model name)
        target: String,
        /// Print the first N tensor descriptors
        #[arg(short = 't', long, default_value_t = 0)]
        tensors: usize,
    },
    /// Run LLM inference on a GGUF model (interactive chat or single prompt)
    Run {
        /// Path to a .gguf file
        target: String,
        /// Single prompt (if omitted, starts interactive chat)
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        /// Maximum tokens to generate per turn
        #[arg(short = 'n', long, default_value_t = 256)]
        max_tokens: usize,
        /// Sampling temperature (0 = greedy)
        #[arg(long, default_value_t = 0.6)]
        temp: f32,
        /// Top-k sampling cutoff (0 = disabled)
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Top-p (nucleus) sampling cutoff (1.0 = disabled)
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// Min-p sampling cutoff relative to the max probability (0 = disabled)
        #[arg(long, default_value_t = 0.08)]
        min_p: f32,
        /// Repetition penalty (1.0 = disabled)
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        /// RNG seed for sampling
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Override worker thread count
        #[arg(short = 't', long)]
        threads: Option<usize>,
        /// Optional draft GGUF model for speculative decoding (e.g. DFlash2 / small draft)
        #[arg(long)]
        draft: Option<String>,
    },
}

#[cfg(test)]
mod tests {
    use clap::error::ErrorKind;

    use super::*;

    #[test]
    fn supports_lowercase_short_and_long_version_flags() {
        let short_err = Cli::try_parse_from(["piston", "-v"]).unwrap_err();
        assert_eq!(short_err.kind(), ErrorKind::DisplayVersion);

        let long_err = Cli::try_parse_from(["piston", "--version"]).unwrap_err();
        assert_eq!(long_err.kind(), ErrorKind::DisplayVersion);
    }

    #[test]
    fn parses_hw_and_inspect_commands() {
        let hw = Cli::try_parse_from(["piston", "hw"]).unwrap();
        assert!(matches!(hw.command, Commands::Hw));

        let inspect =
            Cli::try_parse_from(["piston", "inspect", "models/phi.gguf", "-t", "5"]).unwrap();
        match inspect.command {
            Commands::Inspect { target, tensors } => {
                assert_eq!(target, "models/phi.gguf");
                assert_eq!(tensors, 5);
            }
            _ => panic!("expected Inspect command"),
        }
    }
}
