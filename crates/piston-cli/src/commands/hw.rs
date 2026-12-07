use piston_hw::{HardwareProfile, format_bytes};
use piston_i18n::Lang;

pub fn run(lang: Lang) {
    let hw = HardwareProfile::detect();
    print_hardware(&hw, lang);
}

pub fn print_hardware(hw: &HardwareProfile, lang: Lang) {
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
