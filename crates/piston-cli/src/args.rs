use std::path::PathBuf;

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
        /// Path to a .gguf file or registered model name
        target: String,
        /// Print the first N tensor descriptors
        #[arg(short = 't', long, default_value_t = 0)]
        tensors: usize,
    },
    /// Import a GGUF model into the local piston registry
    #[command(visible_alias = "add", alias = "install")]
    Import {
        /// Path to a .gguf file (relative or absolute)
        path: PathBuf,
        /// Model name / alias (defaults to the .gguf filename stem)
        #[arg(short = 'n', long)]
        name: Option<String>,
        /// Optional system prompt
        #[arg(short = 's', long)]
        system: Option<String>,
        /// Default sampling temperature
        #[arg(long)]
        temp: Option<f32>,
        /// Default top-k sampling cutoff
        #[arg(long)]
        top_k: Option<usize>,
        /// Default top-p sampling cutoff
        #[arg(long)]
        top_p: Option<f32>,
        /// Default min-p sampling cutoff
        #[arg(long)]
        min_p: Option<f32>,
        /// Default repetition penalty
        #[arg(long)]
        repeat_penalty: Option<f32>,
        /// Default max tokens per turn
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Default context length
        #[arg(long)]
        ctx: Option<usize>,
        /// Default worker thread count
        #[arg(short = 't', long)]
        threads: Option<usize>,
        /// Skip interactive prompts and use defaults / flags
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// List registered models in the local piston registry
    #[command(visible_alias = "ls")]
    List,
    /// Edit settings of a registered model
    Edit {
        /// Registered model name / alias
        alias: String,
        /// Rename model alias
        #[arg(long)]
        name: Option<String>,
        /// Update GGUF file path
        #[arg(long)]
        path: Option<PathBuf>,
        /// Set system prompt
        #[arg(short = 's', long)]
        system: Option<String>,
        /// Clear system prompt
        #[arg(long)]
        clear_system: bool,
        /// Set default sampling temperature
        #[arg(long)]
        temp: Option<f32>,
        /// Set default top-k sampling cutoff
        #[arg(long)]
        top_k: Option<usize>,
        /// Set default top-p sampling cutoff
        #[arg(long)]
        top_p: Option<f32>,
        /// Set default min-p sampling cutoff
        #[arg(long)]
        min_p: Option<f32>,
        /// Set default repetition penalty
        #[arg(long)]
        repeat_penalty: Option<f32>,
        /// Set default max tokens per turn
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Set default context length
        #[arg(long)]
        ctx: Option<usize>,
        /// Set default worker thread count
        #[arg(short = 't', long)]
        threads: Option<usize>,
    },
    /// Remove a model from the local registry (does not delete the .gguf file)
    #[command(visible_alias = "remove")]
    Rm {
        /// Registered model name / alias
        alias: String,
    },
    /// Run LLM inference on a GGUF model (file path or registered model name)
    Run {
        /// Path to a .gguf file or registered model name
        target: String,
        /// Single prompt (if omitted, starts interactive chat)
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        /// Maximum tokens to generate per turn (default: 256)
        #[arg(short = 'n', long)]
        max_tokens: Option<usize>,
        /// Sampling temperature, 0 = greedy (default: 0.6)
        #[arg(long)]
        temp: Option<f32>,
        /// Top-k sampling cutoff, 0 = disabled (default: 40)
        #[arg(long)]
        top_k: Option<usize>,
        /// Top-p (nucleus) sampling cutoff, 1.0 = disabled (default: 0.9)
        #[arg(long)]
        top_p: Option<f32>,
        /// Min-p sampling cutoff relative to max probability, 0 = disabled (default: 0.08)
        #[arg(long)]
        min_p: Option<f32>,
        /// Repetition penalty, 1.0 = disabled (default: 1.0)
        #[arg(long)]
        repeat_penalty: Option<f32>,
        /// RNG seed for sampling
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Override worker thread count
        #[arg(short = 't', long)]
        threads: Option<usize>,
        /// Optional draft GGUF model for speculative decoding (file path or registered name)
        #[arg(long)]
        draft: Option<String>,
        /// Disable automatic draft-model discovery and download prompts
        #[arg(long)]
        no_draft: bool,
    },
    /// Start an OpenAI-compatible HTTP API server on localhost (127.0.0.1)
    #[command(visible_alias = "serve")]
    Server {
        /// Model alias(es) from DB or path(s) to .gguf files (if omitted, serves all models from DB)
        #[arg(short = 'm', long = "model", value_delimiter = ',', action = ArgAction::Append)]
        models: Vec<String>,
        /// Port to listen on (localhost only)
        #[arg(short = 'p', long, default_value_t = 8080)]
        port: u16,
        /// Override worker thread count
        #[arg(short = 't', long)]
        threads: Option<usize>,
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

    #[test]
    fn parses_db_management_commands() {
        let import = Cli::try_parse_from([
            "piston",
            "import",
            "models/phi.gguf",
            "--name",
            "phi4",
            "--temp",
            "0.2",
            "-y",
        ])
        .unwrap();
        match import.command {
            Commands::Import {
                path,
                name,
                temp,
                yes,
                ..
            } => {
                assert_eq!(path, PathBuf::from("models/phi.gguf"));
                assert_eq!(name.as_deref(), Some("phi4"));
                assert_eq!(temp, Some(0.2));
                assert!(yes);
            }
            _ => panic!("expected Import command"),
        }

        let add_alias = Cli::try_parse_from(["piston", "add", "a.gguf"]).unwrap();
        assert!(matches!(add_alias.command, Commands::Import { .. }));

        let ls = Cli::try_parse_from(["piston", "ls"]).unwrap();
        assert!(matches!(ls.command, Commands::List));

        let edit = Cli::try_parse_from(["piston", "edit", "phi4", "--system", "be brief"]).unwrap();
        match edit.command {
            Commands::Edit { alias, system, .. } => {
                assert_eq!(alias, "phi4");
                assert_eq!(system.as_deref(), Some("be brief"));
            }
            _ => panic!("expected Edit command"),
        }

        let rm = Cli::try_parse_from(["piston", "rm", "phi4"]).unwrap();
        match rm.command {
            Commands::Rm { alias } => assert_eq!(alias, "phi4"),
            _ => panic!("expected Rm command"),
        }
    }

    #[test]
    fn parses_server_command() {
        let default_srv = Cli::try_parse_from(["piston", "server"]).unwrap();
        match default_srv.command {
            Commands::Server {
                models,
                port,
                threads,
            } => {
                assert!(models.is_empty());
                assert_eq!(port, 8080);
                assert_eq!(threads, None);
            }
            _ => panic!("expected Server command"),
        }

        let with_models = Cli::try_parse_from([
            "piston",
            "server",
            "-m",
            "phi4,qwen",
            "-m",
            "models/llama.gguf",
            "-p",
            "9000",
            "-t",
            "4",
        ])
        .unwrap();
        match with_models.command {
            Commands::Server {
                models,
                port,
                threads,
            } => {
                assert_eq!(models, vec!["phi4", "qwen", "models/llama.gguf"]);
                assert_eq!(port, 9000);
                assert_eq!(threads, Some(4));
            }
            _ => panic!("expected Server command"),
        }
    }
}
