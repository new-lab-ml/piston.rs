use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use piston_gguf::GgufFile;
use piston_hw::{HardwareProfile, PlacementMode, format_bytes, plan_placement};
use piston_i18n::Lang;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum LangArg {
    Auto,
    Ru,
    En,
}

impl LangArg {
    fn resolve(self) -> Lang {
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
    version,
    about = "piston.rs — hybrid RAM/Disk LLM inference engine"
)]
struct Cli {
    /// Interface language (auto detects from terminal locale)
    #[arg(long, global = true, value_enum, default_value_t = LangArg::Auto)]
    lang: LangArg,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    let lang = cli.lang.resolve();

    match cli.command {
        Commands::Hw => {
            let hw = HardwareProfile::detect();
            print_hardware(&hw, lang);
        }
        Commands::Inspect { path, tensors } => {
            let gguf = GgufFile::open(&path).with_context(|| {
                format!(
                    "{}: {}",
                    lang.tr("Не удалось открыть GGUF-файл", "Failed to open GGUF file"),
                    path.display()
                )
            })?;
            let hw = HardwareProfile::detect();
            print_inspect(&gguf, &hw, lang, tensors);
        }
    }

    Ok(())
}

fn print_hardware(hw: &HardwareProfile, lang: Lang) {
    let simd_list = hw.simd.active_labels();
    let simd_str = if simd_list.is_empty() {
        lang.tr("нет (скалярный режим)", "none (scalar)")
            .to_string()
    } else {
        simd_list.join(", ")
    };

    println!("=== {} ===", lang.tr("Профиль железа", "Hardware Profile"));
    println!(
        "{:<24} {} ({})",
        lang.tr("Процессор:", "CPU:"),
        hw.cpu_brand,
        hw.arch
    );
    println!(
        "{:<24} {} {} / {} {}",
        lang.tr("Ядра / потоки:", "Cores / threads:"),
        hw.physical_cores,
        lang.tr("физ.", "phys"),
        hw.logical_threads,
        lang.tr("лог.", "log")
    );
    println!("{:<24} {}", lang.tr("SIMD-инструкции:", "SIMD:"), simd_str);
    println!(
        "{:<24} {} ({}: {})",
        lang.tr("Оперативная память:", "RAM:"),
        format_bytes(hw.total_ram_bytes),
        lang.tr("доступно", "available"),
        format_bytes(hw.available_ram_bytes)
    );
    println!(
        "{:<24} {}",
        lang.tr("Swap:", "Swap:"),
        format_bytes(hw.total_swap_bytes)
    );
    println!(
        "{:<24} {} ({} {})",
        lang.tr("Безопасный бюджет:", "Safe RAM budget:"),
        format_bytes(hw.safe_ram_budget_bytes()),
        hw.recommended_threads(),
        lang.tr("потоков", "threads")
    );
}

fn print_inspect(gguf: &GgufFile, hw: &HardwareProfile, lang: Lang, max_tensors: usize) {
    let summary = gguf.summary();
    let plan = plan_placement(hw, &summary);

    println!("=== {} ===", lang.tr("Метаданные GGUF", "GGUF Metadata"));
    if let Some(name) = &summary.name {
        println!("{:<24} {}", lang.tr("Модель:", "Model:"), name);
    }
    println!(
        "{:<24} {} (GGUF v{}, align={})",
        lang.tr("Архитектура:", "Architecture:"),
        summary.architecture,
        gguf.version,
        gguf.alignment
    );
    println!(
        "{:<24} {} ({}: {})",
        lang.tr("Размер файла:", "File size:"),
        format_bytes(summary.file_size_bytes),
        lang.tr("веса", "weights"),
        format_bytes(summary.total_tensor_bytes)
    );
    println!(
        "{:<24} {} ({}: {})",
        lang.tr("Тензоры:", "Tensors:"),
        summary.tensor_count,
        lang.tr("смещение данных", "data offset"),
        summary.tensor_data_offset
    );

    if let Some(layers) = summary.block_count {
        println!("{:<24} {}", lang.tr("Слои:", "Layers:"), layers);
    }
    if let Some(ctx) = summary.context_length {
        println!("{:<24} {}", lang.tr("Макс. контекст:", "Max context:"), ctx);
    }
    if let Some(embd) = summary.embedding_length {
        println!(
            "{:<24} {}",
            lang.tr("Размер эмбеддинга:", "Embedding dim:"),
            embd
        );
    }
    if let (Some(h), Some(kv)) = (summary.head_count, summary.head_count_kv) {
        println!(
            "{:<24} {} / {} KV",
            lang.tr("Головы внимания:", "Attention heads:"),
            h,
            kv
        );
    }
    if summary.is_moe() {
        println!(
            "{:<24} {} ({}: {})",
            lang.tr("MoE эксперты:", "MoE experts:"),
            summary.expert_count.unwrap_or(0),
            lang.tr("активных", "active"),
            summary.expert_used_count.unwrap_or(0)
        );
    }
    if let Some(vocab) = summary.vocab_size {
        println!("{:<24} {}", lang.tr("Словарь:", "Vocab size:"), vocab);
    }

    println!(
        "\n=== {} ===",
        lang.tr("Распределение весов", "Weight Breakdown")
    );
    println!(
        "{:<24} {}",
        lang.tr("Общие/критичные:", "Shared/critical:"),
        format_bytes(summary.shared_critical_bytes)
    );
    println!(
        "{:<24} {}",
        lang.tr("Внимание (Attn):", "Attention:"),
        format_bytes(summary.attention_bytes)
    );
    if summary.dense_ffn_bytes > 0 {
        println!(
            "{:<24} {}",
            lang.tr("Плотный FFN:", "Dense FFN:"),
            format_bytes(summary.dense_ffn_bytes)
        );
    }
    if summary.moe_experts_bytes > 0 {
        println!(
            "{:<24} {}",
            lang.tr("Эксперты MoE:", "MoE experts:"),
            format_bytes(summary.moe_experts_bytes)
        );
    }
    if !summary.quant_histogram.is_empty() {
        let parts: Vec<String> = summary
            .quant_histogram
            .iter()
            .map(|(ty, (cnt, bytes))| format!("{ty}: {cnt} ({})", format_bytes(*bytes)))
            .collect();
        println!(
            "{:<24} {}",
            lang.tr("Квантизация:", "Quantization:"),
            parts.join(", ")
        );
    }

    println!();
    print_hardware(hw, lang);

    println!(
        "\n=== {} ===",
        lang.tr(
            "План размещения (RAM ↔ Диск)",
            "Placement Plan (RAM ↔ Disk)"
        )
    );
    let mode_label = match plan.mode {
        PlacementMode::FullRam => lang.tr(
            "FullRam — модель полностью помещается в ОЗУ",
            "FullRam — model fits completely in RAM",
        ),
        PlacementMode::HybridMoeCache => lang.tr(
            "HybridMoeCache — ядро в ОЗУ, эксперты в кэше ОЗУ + стриминг с диска",
            "HybridMoeCache — core in RAM, MoE experts cached in RAM + streamed from disk",
        ),
        PlacementMode::HybridLayerStream => lang.tr(
            "HybridLayerStream — критичные веса и горячие слои в ОЗУ, остальные с диска",
            "HybridLayerStream — critical weights & hot layers in RAM, cold layers from disk",
        ),
        PlacementMode::DiskStreamMinimal => lang.tr(
            "DiskStreamMinimal — жёсткий дефицит ОЗУ, агрессивный стриминг с диска",
            "DiskStreamMinimal — very tight RAM, aggressive disk streaming",
        ),
    };
    println!("{:<24} {}", lang.tr("Стратегия:", "Strategy:"), mode_label);
    println!(
        "{:<24} {} ({} {})",
        lang.tr("KV-кэш (оценка):", "Est. KV cache:"),
        format_bytes(plan.estimated_kv_cache_bytes),
        plan.working_context_tokens,
        lang.tr("токенов", "tokens")
    );
    println!(
        "{:<24} {}",
        lang.tr("Закреплено в ОЗУ:", "Pinned in RAM:"),
        format_bytes(plan.pinned_ram_bytes)
    );
    println!(
        "{:<24} {}",
        lang.tr("Динамический кэш ОЗУ:", "Dynamic RAM cache:"),
        format_bytes(plan.dynamic_cache_ram_bytes)
    );
    println!(
        "{:<24} {}",
        lang.tr("Стриминг с диска:", "Streamed from disk:"),
        format_bytes(plan.disk_streamed_bytes)
    );

    if max_tensors > 0 {
        println!("\n=== {} ===", lang.tr("Тензоры", "Tensors"));
        for t in gguf.tensors.iter().take(max_tensors) {
            let size = t
                .byte_size
                .map(format_bytes)
                .unwrap_or_else(|| "?".to_string());
            println!("  {:<42} {:?}  {}  {}", t.name, t.dims, t.ggml_type, size);
        }
    }
}
