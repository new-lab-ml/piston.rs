use std::io::{self, BufRead, Write};
use std::path::Path;

use anyhow::{Context, Result};
use piston_engine::{Engine, SamplerConfig};
use piston_hw::format_bytes;
use piston_i18n::Lang;

pub fn run(
    path: &Path,
    prompt: Option<&str>,
    max_tokens: usize,
    temperature: f32,
    threads: Option<usize>,
    lang: Lang,
) -> Result<()> {
    println!(
        "{} {}...",
        lang.tr("Загрузка модели", "Loading model"),
        path.display()
    );
    let mut engine = Engine::load(path, threads).with_context(|| {
        format!(
            "{}: {}",
            lang.tr("Не удалось загрузить модель", "Failed to load model"),
            path.display()
        )
    })?;

    println!(
        "{}: {} | {}: {:?} | {}: {} | {}: {}",
        lang.tr("Архитектура", "Arch"),
        engine.config.architecture,
        lang.tr("Стратегия", "Strategy"),
        engine.plan.mode,
        lang.tr("Потоки", "Threads"),
        engine.plan.recommended_threads,
        lang.tr("Бюджет ОЗУ", "RAM budget"),
        format_bytes(engine.plan.safe_ram_budget_bytes),
    );

    let sampler = SamplerConfig {
        temperature,
        ..SamplerConfig::default()
    };

    if let Some(p) = prompt {
        run_turn(&mut engine, p, max_tokens, sampler, lang)?;
        return Ok(());
    }

    println!(
        "{}\n",
        lang.tr(
            "Интерактивный режим (введите 'exit' для выхода):",
            "Interactive mode (type 'exit' to quit):"
        )
    );
    let stdin = io::stdin();
    loop {
        print!("> ");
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
        run_turn(&mut engine, trimmed, max_tokens, sampler, lang)?;
        println!();
    }

    Ok(())
}

fn run_turn(
    engine: &mut Engine,
    user_text: &str,
    max_tokens: usize,
    sampler: SamplerConfig,
    lang: Lang,
) -> Result<()> {
    let formatted = format_chat_prompt(engine, user_text);
    let stats = engine.generate(&formatted, max_tokens, sampler, |chunk| {
        print!("{chunk}");
        let _ = io::stdout().flush();
    })?;
    println!();
    println!(
        "\n[{} {} tok @ {:.1} tok/s | {} {} tok @ {:.1} tok/s | RAM: {} | {}: {:.0}%]",
        lang.tr("промпт:", "prompt:"),
        stats.prompt_tokens,
        stats.prompt_eval_tok_per_sec,
        lang.tr("ответ:", "gen:"),
        stats.generated_tokens,
        stats.eval_tok_per_sec,
        format_bytes(stats.cache_stats.used_bytes()),
        lang.tr("кэш", "cache"),
        stats.cache_stats.hit_rate() * 100.0,
    );
    Ok(())
}

fn format_chat_prompt(engine: &Engine, user_text: &str) -> String {
    // Detect chat template markers directly from the model's tokenizer vocabulary.
    let encoded_phi = engine.tokenizer.encode("<|user|>", false);
    if encoded_phi.len() == 1 {
        return format!("<|user|>\n{user_text}<|end|>\n<|assistant|>\n");
    }
    let encoded_chatml = engine.tokenizer.encode("<|im_start|>", false);
    if encoded_chatml.len() == 1 {
        return format!("<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n");
    }
    user_text.to_string()
}
