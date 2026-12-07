use std::path::Path;

use anyhow::{Context, Result};
use piston_gguf::GgufFile;
use piston_hw::{
    Bottleneck, HardwareProfile, MeasuredBandwidth, PlacementMode, estimate_throughput,
    format_bytes, measure_disk_bandwidth_bytes_per_sec, measure_ram_bandwidth_bytes_per_sec,
    plan_placement,
};
use piston_i18n::Lang;

use super::hw::print_hardware;

pub fn run(path: &Path, max_tensors: usize, lang: Lang) -> Result<()> {
    let gguf = GgufFile::open(path).with_context(|| {
        format!(
            "{}: {}",
            lang.tr("Не удалось открыть GGUF-файл", "Failed to open GGUF file"),
            path.display()
        )
    })?;
    let hw = HardwareProfile::detect();
    print_inspect(path, &gguf, &hw, lang, max_tensors);
    Ok(())
}

fn print_inspect(
    path: &Path,
    gguf: &GgufFile,
    hw: &HardwareProfile,
    lang: Lang,
    max_tensors: usize,
) {
    let summary = gguf.summary();
    let plan = plan_placement(hw, &summary);
    let ram_bw = measure_ram_bandwidth_bytes_per_sec(plan.recommended_threads);
    let disk_bw = if plan.disk_streamed_bytes > 0 {
        measure_disk_bandwidth_bytes_per_sec(path, summary.tensor_data_offset)
    } else {
        None
    };
    let throughput = estimate_throughput(
        hw,
        &summary,
        &plan,
        MeasuredBandwidth {
            ram_read_bytes_per_sec: ram_bw,
            disk_read_bytes_per_sec: disk_bw,
        },
    );

    println!(
        "=== {} ===",
        lang.tr("Оценка генерации", "Estimated Generation")
    );
    println!(
        "{:<24} ~{:.1} tok/s (~{:.0} {})",
        lang.tr("Скорость генерации:", "Generation speed:"),
        throughput.tokens_per_sec,
        throughput.ms_per_token(),
        lang.tr("мс/токен", "ms/token")
    );
    println!(
        "{:<24} {} ({}: {}, {}: {})",
        lang.tr("Активных весов/токен:", "Active weights/token:"),
        format_bytes(throughput.active_weight_bytes_per_token),
        lang.tr("RAM", "RAM"),
        format_bytes(throughput.ram_bytes_per_token),
        lang.tr("диск", "disk"),
        format_bytes(throughput.disk_bytes_per_token)
    );
    println!(
        "{:<24} {:.1} GB/s{}",
        lang.tr("Замер пропускной RAM:", "Measured RAM read:"),
        throughput.ram_bandwidth_bytes_per_sec / 1e9,
        throughput
            .disk_bandwidth_bytes_per_sec
            .map(|d| format!(" | {}: {:.2} GB/s", lang.tr("диск", "disk"), d / 1e9))
            .unwrap_or_default()
    );
    let bottleneck_label = match throughput.bottleneck {
        Bottleneck::RamBandwidth => lang.tr("Пропускная способность RAM", "RAM bandwidth"),
        Bottleneck::DiskIo => lang.tr("Чтение с диска (I/O)", "Disk I/O"),
        Bottleneck::CpuCompute => lang.tr(
            "Вычисления CPU (нет AVX2/NEON)",
            "CPU compute (no AVX2/NEON)",
        ),
    };
    println!(
        "{:<24} {}",
        lang.tr("Узкое место:", "Bottleneck:"),
        bottleneck_label
    );

    println!("\n=== {} ===", lang.tr("Метаданные GGUF", "GGUF Metadata"));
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
