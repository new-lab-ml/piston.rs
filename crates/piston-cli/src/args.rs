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
            Commands::Hw => panic!("expected Inspect command"),
        }
    }
}
