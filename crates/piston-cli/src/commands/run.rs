use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use piston_db::Database;
use piston_engine::{
    DraftCatalogEntry, DraftDiscovery, DraftModel, Engine, SamplerConfig, discover_draft_model,
};
use piston_gguf::GgufFile;
use piston_hw::{KvQuantMode, PlacementMode, format_bytes};
use piston_i18n::Lang;
use piston_server::reasoning::{ParsedSegment, ReasoningStreamParser};

pub struct RunOptions<'a> {
    pub path: &'a Path,
    pub draft_path: Option<&'a Path>,
    pub no_draft: bool,
    pub prompt: Option<&'a str>,
    pub system_prompt: Option<&'a str>,
    pub max_tokens: Option<usize>,
    pub sampler: SamplerConfig,
    pub threads: Option<usize>,
    pub lang: Lang,
}

pub fn run(opts: RunOptions<'_>) -> Result<()> {
    let RunOptions {
        path,
        draft_path,
        no_draft,
        prompt,
        system_prompt,
        max_tokens,
        sampler,
        threads,
        lang,
    } = opts;
    let is_tty = io::stdout().is_terminal();
    println!(
        "{} {}...",
        lang.tr("Загрузка модели", "Loading model"),
        path.display()
    );

    let mut last_pct = usize::MAX;
    let mut engine = Engine::load_with_progress(path, threads, |p| {
        if is_tty && p.total_tensors_to_pin > 0 {
            let pct = (p.pinned_tensors * 100) / p.total_tensors_to_pin;
            if pct != last_pct
                && (pct.is_multiple_of(5) || p.pinned_tensors == p.total_tensors_to_pin)
            {
                last_pct = pct;
                print!(
                    "\r{}: {:>3}% ({}/{} | {})",
                    lang.tr("Закрепление весов", "Pinning weights"),
                    pct,
                    p.pinned_tensors,
                    p.total_tensors_to_pin,
                    format_bytes(p.pinned_bytes),
                );
                let _ = io::stdout().flush();
            }
        }
    })
    .with_context(|| {
        format!(
            "{}: {}",
            lang.tr("Не удалось загрузить модель", "Failed to load model"),
            path.display()
        )
    })?;

    if is_tty && last_pct != usize::MAX {
        println!();
    }

    let cache_stats = engine.cache_stats();
    let strategy = match engine.plan.mode {
        PlacementMode::FullRam => "FullRam (RAM)",
        PlacementMode::HybridMoeCache => "HybridMoeCache (RAM ↔ Disk)",
        PlacementMode::HybridLayerStream => "HybridLayerStream (RAM ↔ Disk)",
        PlacementMode::DiskStreamMinimal => "DiskStreamMinimal (RAM ↔ Disk)",
    };
    let moe_info = if engine.config.is_moe() {
        format!(
            " (MoE {}/{})",
            engine.config.expert_used_count, engine.config.expert_count
        )
    } else {
        String::new()
    };

    let kv_label = match engine.plan.kv_quant_mode {
        KvQuantMode::Seal4Bit => "SealKV-4bit",
        KvQuantMode::Seal2Bit => "SealKV-2bit",
        KvQuantMode::F16 => "F16",
        KvQuantMode::F32 => "F32",
    };

    println!(
        "{}: {}{} | {}: {} | KV: {} | {}: {} | {}: {} | {}: {} ({}/{})",
        lang.tr("Архитектура", "Arch"),
        engine.config.architecture,
        moe_info,
        lang.tr("Стратегия", "Strategy"),
        strategy,
        kv_label,
        lang.tr("Потоки", "Threads"),
        engine.plan.recommended_threads,
        lang.tr("Бюджет ОЗУ", "RAM budget"),
        format_bytes(engine.plan.safe_ram_budget_bytes),
        lang.tr("Закреплено", "Pinned"),
        format_bytes(cache_stats.pinned_bytes),
        engine.pinned_tensors,
        engine.total_tensors,
    );

    let mut draft_model = if let Some(dp) = draft_path {
        Some(load_draft_model(dp, threads, lang)?)
    } else if !no_draft && !engine.config.has_recurrent_layers() {
        resolve_or_prompt_draft(path, &engine, threads, is_tty, lang)?
    } else {
        None
    };

    if let Some(p) = prompt {
        run_turn(
            &mut engine,
            draft_model.as_mut(),
            system_prompt,
            p,
            max_tokens,
            sampler,
            lang,
        )?;
        return Ok(());
    }

    let stdin = io::stdin();
    loop {
        print!("\n> ");
        io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "exit" | "quit" | "/exit" | "/quit") {
            break;
        }
        if matches!(trimmed, "/reset" | "/clear") {
            engine.reset_context();
            if let Some(d) = draft_model.as_mut() {
                d.engine_mut().reset_context();
            }
            continue;
        }
        if let Err(err) = run_turn(
            &mut engine,
            draft_model.as_mut(),
            system_prompt,
            trimmed,
            max_tokens,
            sampler,
            lang,
        ) {
            eprintln!(
                "{}: {}",
                lang.tr("Ошибка генерации", "Generation error"),
                crate::format_error(&err, lang)
            );
        }
    }

    Ok(())
}

fn emit_segments(
    segments: Vec<ParsedSegment>,
    is_tty: bool,
    lang: Lang,
    in_reasoning: &mut bool,
    saw_reasoning: &mut bool,
) {
    for seg in segments {
        match seg {
            ParsedSegment::Reasoning(text) => {
                if !*saw_reasoning {
                    *saw_reasoning = true;
                    *in_reasoning = true;
                    if is_tty {
                        println!("\x1b[90m[{}]", lang.tr("Размышления", "Thinking"));
                    } else {
                        println!("[{}]", lang.tr("Размышления", "Thinking"));
                    }
                }
                print!("{text}");
                let _ = io::stdout().flush();
            }
            ParsedSegment::Content(text) => {
                if *in_reasoning {
                    *in_reasoning = false;
                    if is_tty {
                        print!("\x1b[0m\n[{}]\n", lang.tr("Ответ", "Answer"));
                    } else {
                        print!("\n[{}]\n", lang.tr("Ответ", "Answer"));
                    }
                }
                print!("{text}");
                let _ = io::stdout().flush();
            }
        }
    }
}

fn load_draft_model(dp: &Path, threads: Option<usize>, lang: Lang) -> Result<DraftModel> {
    println!(
        "{} {}...",
        lang.tr("Загрузка draft-модели", "Loading draft model"),
        dp.display()
    );
    let draft_eng = Engine::load(dp, threads).with_context(|| {
        format!(
            "{}: {}",
            lang.tr(
                "Не удалось загрузить draft-модель",
                "Failed to load draft model"
            ),
            dp.display()
        )
    })?;
    let gguf = GgufFile::open(dp).ok();
    let dm = DraftModel::from_engine(draft_eng, gguf.as_ref(), dp);
    if dm.is_dflash2() {
        println!(
            "{}: DFlash2 (block-diffusion)",
            lang.tr("Режим спекулятивного декодирования", "Speculative mode")
        );
    }
    Ok(dm)
}

fn resolve_or_prompt_draft(
    target_path: &Path,
    engine: &Engine,
    threads: Option<usize>,
    is_tty: bool,
    lang: Lang,
) -> Result<Option<DraftModel>> {
    let Ok(target_gguf) = GgufFile::open(target_path) else {
        return Ok(None);
    };
    let summary = target_gguf.summary();
    let db = Database::open_default().ok();
    let saved_draft = db
        .as_ref()
        .and_then(|d| d.get_saved_draft_path(target_path).ok())
        .flatten();
    let extra_candidates: Vec<PathBuf> = db
        .as_ref()
        .and_then(|d| d.list_models().ok())
        .map(|ms| ms.into_iter().map(|m| m.gguf_path).collect())
        .unwrap_or_default();

    match discover_draft_model(
        target_path,
        &summary,
        &engine.plan,
        saved_draft.as_deref(),
        &extra_candidates,
    ) {
        DraftDiscovery::Local(dp) => {
            println!(
                "{}: {}",
                lang.tr(
                    "Найдена и подключена draft-модель по умолчанию",
                    "Auto-enabled default draft model"
                ),
                dp.display()
            );
            Ok(Some(load_draft_model(&dp, threads, lang)?))
        }
        DraftDiscovery::DownloadAvailable(entry) => {
            let suppressed = db
                .as_ref()
                .and_then(|d| d.is_draft_prompt_suppressed(target_path).ok())
                .unwrap_or(false);
            if suppressed {
                return Ok(None);
            }

            if !is_tty || !io::stdin().is_terminal() {
                eprintln!(
                    "{}: {} (~{}). {}",
                    lang.tr(
                        "Для этой модели доступна DFlash2 draft-модель (нужна докачка)",
                        "A DFlash2 draft model is available for this model (download required)"
                    ),
                    entry.name,
                    format_bytes(entry.approx_size_bytes),
                    lang.tr(
                        "Запустите в интерактивном режиме для скачивания или передайте --no-draft.",
                        "Run interactively to download or pass --no-draft."
                    )
                );
                return Ok(None);
            }

            println!(
                "\n{} {} (~{}):",
                lang.tr(
                    "Для этой модели доступна DFlash2 draft-модель, но её необходимо докачать:",
                    "A DFlash2 draft model is available for this model, but needs to be downloaded:"
                ),
                entry.name,
                format_bytes(entry.approx_size_bytes)
            );
            println!(
                "  [1] {}",
                lang.tr(
                    "Скачать и использовать по умолчанию",
                    "Download and use by default"
                )
            );
            println!("  [2] {}", lang.tr("Пропустить", "Skip"));
            println!(
                "  [3] {}",
                lang.tr(
                    "Пропустить и не показывать для этой модели",
                    "Skip and don't show again for this model"
                )
            );
            print!("{} [1/2/3, default=2]: ", lang.tr("Выбор", "Choice"));
            io::stdout().flush()?;

            let mut choice = String::new();
            io::stdin().lock().read_line(&mut choice)?;
            match choice.trim() {
                "1" => {
                    let dest_dir = target_path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or_else(|| Path::new("models"));
                    let dest = dest_dir.join(entry.filename);
                    match download_draft_file(&entry, &dest, lang) {
                        Ok(()) => {
                            if let Some(d) = db.as_ref() {
                                let _ = d.set_saved_draft_path(target_path, &dest);
                            }
                            Ok(Some(load_draft_model(&dest, threads, lang)?))
                        }
                        Err(err) => {
                            eprintln!(
                                "{}: {err}",
                                lang.tr(
                                    "Не удалось скачать draft-модель (продолжаем без неё)",
                                    "Failed to download draft model (continuing without it)"
                                )
                            );
                            Ok(None)
                        }
                    }
                }
                "3" => {
                    if let Some(d) = db.as_ref() {
                        let _ = d.set_draft_prompt_suppressed(target_path, true);
                    }
                    Ok(None)
                }
                _ => Ok(None),
            }
        }
        DraftDiscovery::None => Ok(None),
    }
}

fn download_draft_file(entry: &DraftCatalogEntry, dest: &Path, lang: Lang) -> Result<()> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("gguf.part");
    println!(
        "{} {} -> {}...",
        lang.tr("Скачивание", "Downloading"),
        entry.url,
        dest.display()
    );
    let status = std::process::Command::new("curl")
        .args(["-fSL", "--progress-bar", "-o"])
        .arg(&tmp)
        .arg(entry.url)
        .status()
        .context("failed to invoke curl for draft download")?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        anyhow::bail!("curl exited with status {status}");
    }
    // Validate GGUF header before moving into place.
    GgufFile::open(&tmp).with_context(|| {
        let _ = std::fs::remove_file(&tmp);
        "downloaded file is not a valid GGUF"
    })?;
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

fn run_turn(
    engine: &mut Engine,
    draft_model: Option<&mut DraftModel>,
    system_prompt: Option<&str>,
    user_text: &str,
    max_tokens: Option<usize>,
    sampler: SamplerConfig,
    lang: Lang,
) -> Result<()> {
    let formatted = format_chat_prompt(engine, system_prompt, user_text);
    let effective_max = max_tokens.unwrap_or_else(|| {
        engine
            .max_context_tokens()
            .saturating_sub(engine.context_used())
            .max(1)
    });
    let is_tty = io::stdout().is_terminal();
    let mut parser = ReasoningStreamParser::new();
    let mut in_reasoning = false;
    let mut saw_reasoning = false;

    let stats = engine.generate_with_draft_model(
        &formatted,
        effective_max,
        sampler,
        draft_model,
        |chunk| {
            let segs = parser.push(chunk);
            emit_segments(segs, is_tty, lang, &mut in_reasoning, &mut saw_reasoning);
        },
    )?;
    let tail = parser.finish();
    emit_segments(tail, is_tty, lang, &mut in_reasoning, &mut saw_reasoning);
    if in_reasoning && is_tty {
        print!("\x1b[0m");
    }
    println!();

    let ttft_str = if stats.ttft_ms < 1000.0 {
        format!("{:.0} {}", stats.ttft_ms, lang.tr("мс", "ms"))
    } else {
        format!("{:.2} {}", stats.ttft_ms / 1000.0, lang.tr("с", "s"))
    };

    let (tpot_str, decode_str) = if stats.generated_tokens > 1 {
        (
            format!("{:.1} {}", stats.tpot_ms, lang.tr("мс", "ms")),
            format!("{:.1} tok/s", stats.eval_tok_per_sec),
        )
    } else {
        ("—".to_string(), "—".to_string())
    };

    println!(
        "\n[TTFT: {} | TPOT: {} | {}: {} | prefill: {:.1} tok/s | throughput: {:.1} tok/s | RAM: {} | {}: {:.0}% | {}: {}]",
        ttft_str,
        tpot_str,
        lang.tr("скорость", "decode"),
        decode_str,
        stats.prompt_eval_tok_per_sec,
        stats.throughput_tok_per_sec,
        format_bytes(stats.cache_stats.used_bytes()),
        lang.tr("кэш", "cache"),
        stats.cache_stats.hit_rate() * 100.0,
        lang.tr("диск", "disk"),
        format_bytes(stats.turn_source_bytes_read),
    );
    Ok(())
}

fn format_chat_prompt(engine: &Engine, system_prompt: Option<&str>, user_text: &str) -> String {
    let sys = if engine.context_used() == 0 {
        system_prompt.map(str::trim).filter(|s| !s.is_empty())
    } else {
        None
    };

    // Detect chat template markers directly from the model's tokenizer vocabulary & metadata.
    if engine.tokenizer.encode("<|user|>", false).len() == 1 {
        let no_newline = engine
            .tokenizer
            .chat_template
            .as_deref()
            .is_some_and(|tpl| tpl.contains("'|>' + message['content']"));
        let sys_prefix = match sys {
            Some(s) if no_newline => format!("<|system|>{s}<|end|>"),
            Some(s) => format!("<|system|>\n{s}<|end|>\n"),
            None => String::new(),
        };
        if no_newline {
            return format!("{sys_prefix}<|user|>{user_text}<|end|><|assistant|>");
        }
        return format!("{sys_prefix}<|user|>\n{user_text}<|end|>\n<|assistant|>\n");
    }
    if engine.tokenizer.encode("<|im_start|>", false).len() == 1 {
        let sys_prefix = sys
            .map(|s| format!("<|im_start|>system\n{s}<|im_end|>\n"))
            .unwrap_or_default();
        return format!(
            "{sys_prefix}<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"
        );
    }
    if engine.tokenizer.encode("<|start_header_id|>", false).len() == 1 {
        let sys_prefix = sys
            .map(|s| format!("<|start_header_id|>system<|end_header_id|>\n\n{s}<|eot_id|>"))
            .unwrap_or_default();
        return format!(
            "{sys_prefix}<|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }
    if engine.tokenizer.encode("<start_of_turn>", false).len() == 1 {
        let content = match sys {
            Some(s) => format!("{s}\n\n{user_text}"),
            None => user_text.to_string(),
        };
        return format!("<start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n");
    }
    if engine.context_used() > 0 {
        format!("\n{user_text}")
    } else if let Some(s) = sys {
        format!("{s}\n\n{user_text}")
    } else {
        user_text.to_string()
    }
}
