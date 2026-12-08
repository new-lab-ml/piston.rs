use std::io::{self, BufRead, IsTerminal, Write};
use std::path::Path;

use anyhow::{Context, Result};
use piston_engine::{Engine, SamplerConfig};
use piston_hw::{PlacementMode, format_bytes};
use piston_i18n::Lang;
use piston_server::reasoning::{ParsedSegment, ReasoningStreamParser};

pub struct RunOptions<'a> {
    pub path: &'a Path,
    pub draft_path: Option<&'a Path>,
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

    println!(
        "{}: {}{} | {}: {} | {}: {} | {}: {} | {}: {} ({}/{})",
        lang.tr("Архитектура", "Arch"),
        engine.config.architecture,
        moe_info,
        lang.tr("Стратегия", "Strategy"),
        strategy,
        lang.tr("Потоки", "Threads"),
        engine.plan.recommended_threads,
        lang.tr("Бюджет ОЗУ", "RAM budget"),
        format_bytes(engine.plan.safe_ram_budget_bytes),
        lang.tr("Закреплено", "Pinned"),
        format_bytes(cache_stats.pinned_bytes),
        engine.pinned_tensors,
        engine.total_tensors,
    );

    let mut draft_engine = if let Some(dp) = draft_path {
        println!(
            "{} {}...",
            lang.tr("Загрузка draft-модели", "Loading draft model"),
            dp.display()
        );
        Some(Engine::load(dp, threads).with_context(|| {
            format!(
                "{}: {}",
                lang.tr(
                    "Не удалось загрузить draft-модель",
                    "Failed to load draft model"
                ),
                dp.display()
            )
        })?)
    } else {
        None
    };

    if let Some(p) = prompt {
        run_turn(
            &mut engine,
            draft_engine.as_mut(),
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
            if let Some(d) = draft_engine.as_mut() {
                d.reset_context();
            }
            continue;
        }
        if let Err(err) = run_turn(
            &mut engine,
            draft_engine.as_mut(),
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

fn run_turn(
    engine: &mut Engine,
    draft_engine: Option<&mut Engine>,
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

    let stats =
        engine.generate_with_draft(&formatted, effective_max, sampler, draft_engine, |chunk| {
            let segs = parser.push(chunk);
            emit_segments(segs, is_tty, lang, &mut in_reasoning, &mut saw_reasoning);
        })?;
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
