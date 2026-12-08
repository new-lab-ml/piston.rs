use std::path::{Path, PathBuf};

use piston_gguf::{GgufFile, ModelSummary};
use piston_hw::PlacementPlan;

/// Catalog entry for a downloadable DFlash2 draft model matching a target model family.
#[derive(Debug, Clone, Copy)]
pub struct DraftCatalogEntry {
    pub name: &'static str,
    pub family_keywords: &'static [&'static str],
    pub filename: &'static str,
    pub url: &'static str,
    pub approx_size_bytes: u64,
    pub is_dflash2: bool,
}

/// Built-in catalog of lightweight DFlash2 block-diffusion draft checkpoints.
pub const DFLASH2_CATALOG: &[DraftCatalogEntry] = &[
    DraftCatalogEntry {
        name: "Qwen4-A3B-DFlash2-Q4_K_M",
        family_keywords: &["qwen4", "qwen3.5", "qwen35", "qwen3"],
        filename: "Qwen4-DFlash2-Draft-Q4_K_M.gguf",
        url: "https://huggingface.co/z-lab/Qwen3.5-DFlash2-GGUF/resolve/main/Qwen3.5-DFlash2-Q4_K_M.gguf",
        approx_size_bytes: 380 * 1024 * 1024,
        is_dflash2: true,
    },
    DraftCatalogEntry {
        name: "Phi-4-mini-DFlash2-Q4_K_M",
        family_keywords: &["phi-4", "phi4", "phi3"],
        filename: "Phi-4-mini-DFlash2-Draft-Q4_K_M.gguf",
        url: "https://huggingface.co/z-lab/Phi-4-mini-DFlash2-GGUF/resolve/main/Phi-4-mini-DFlash2-Q4_K_M.gguf",
        approx_size_bytes: 290 * 1024 * 1024,
        is_dflash2: true,
    },
    DraftCatalogEntry {
        name: "Llama-3-DFlash2-Q4_K_M",
        family_keywords: &["llama-3", "llama3", "llama"],
        filename: "Llama-3-DFlash2-Draft-Q4_K_M.gguf",
        url: "https://huggingface.co/z-lab/Llama-3-DFlash2-GGUF/resolve/main/Llama-3-DFlash2-Q4_K_M.gguf",
        approx_size_bytes: 350 * 1024 * 1024,
        is_dflash2: true,
    },
];

/// Result of automatic draft-model discovery for a target GGUF model.
#[derive(Debug, Clone)]
pub enum DraftDiscovery {
    /// A compatible local draft model was found and should be used by default.
    Local(PathBuf),
    /// No local draft found, but a DFlash2 draft model is available to download.
    DownloadAvailable(DraftCatalogEntry),
    /// No compatible draft model found or known.
    None,
}

/// Checks if `candidate` is a compatible draft model for `target_summary` within `target_plan`.
pub fn is_compatible_draft(
    target_path: &Path,
    target_summary: &ModelSummary,
    target_plan: &PlacementPlan,
    candidate_path: &Path,
) -> bool {
    if candidate_path == target_path || !candidate_path.is_file() {
        return false;
    }
    let Ok(cand_gguf) = GgufFile::open(candidate_path) else {
        return false;
    };
    let cand_summary = cand_gguf.summary();

    // Vocab size must match when both are known.
    if let (Some(tv), Some(cv)) = (target_summary.vocab_size, cand_summary.vocab_size)
        && tv != cv
    {
        return false;
    }

    // Draft model must be strictly smaller than the target model and fit in remaining RAM headroom.
    if cand_summary.total_tensor_bytes >= target_summary.total_tensor_bytes {
        return false;
    }
    let target_used = target_plan
        .pinned_ram_bytes
        .saturating_add(target_plan.estimated_kv_cache_bytes)
        .saturating_add(target_plan.runtime_overhead_bytes);
    let headroom = target_plan
        .safe_ram_budget_bytes
        .saturating_sub(target_used);
    cand_summary.total_tensor_bytes <= headroom.max(512 * 1024 * 1024)
}

/// Searches for a compatible local draft model (prioritizing DFlash2 checkpoints),
/// or returns a downloadable DFlash2 catalog entry if none is present locally.
pub fn discover_draft_model(
    target_path: &Path,
    target_summary: &ModelSummary,
    target_plan: &PlacementPlan,
    saved_draft: Option<&Path>,
    extra_candidates: &[PathBuf],
) -> DraftDiscovery {
    // 1. Explicit saved preference from piston-db.
    if let Some(saved) = saved_draft
        && is_compatible_draft(target_path, target_summary, target_plan, saved)
    {
        return DraftDiscovery::Local(saved.to_path_buf());
    }

    // 2. Scan sibling directory, ./models/, and registered candidates for DFlash2 / draft GGUFs.
    let mut search_dirs = Vec::new();
    if let Some(parent) = target_path.parent() {
        search_dirs.push(parent.to_path_buf());
    }
    let cwd_models = PathBuf::from("models");
    if cwd_models.is_dir() && !search_dirs.contains(&cwd_models) {
        search_dirs.push(cwd_models);
    }

    let mut local_candidates: Vec<PathBuf> = extra_candidates.to_vec();
    for dir in search_dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    local_candidates.push(p);
                }
            }
        }
    }

    // Prioritize DFlash2-named files first, then any explicit *draft* files.
    local_candidates.sort_by_key(|p| {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.contains("dflash2") {
            0
        } else if name.contains("dflash") {
            1
        } else if name.contains("draft") {
            2
        } else {
            3
        }
    });

    for cand in local_candidates {
        let name = cand
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let looks_like_draft =
            name.contains("dflash") || name.contains("draft") || extra_candidates.contains(&cand);
        if looks_like_draft && is_compatible_draft(target_path, target_summary, target_plan, &cand)
        {
            return DraftDiscovery::Local(cand);
        }
    }

    // 3. Match against DFlash2 downloadable catalog.
    let target_ident = format!(
        "{} {} {}",
        target_summary.architecture,
        target_summary.name.as_deref().unwrap_or(""),
        target_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
    )
    .to_ascii_lowercase();

    for entry in DFLASH2_CATALOG {
        if entry
            .family_keywords
            .iter()
            .any(|kw| target_ident.contains(kw))
        {
            return DraftDiscovery::DownloadAvailable(*entry);
        }
    }

    DraftDiscovery::None
}

#[cfg(test)]
mod tests {
    use super::*;
    use piston_hw::{HardwareProfile, SimdCaps, plan_placement};
    use std::collections::BTreeMap;

    fn test_summary(name: &str, arch: &str, bytes: u64) -> ModelSummary {
        ModelSummary {
            architecture: arch.to_string(),
            name: Some(name.to_string()),
            file_size_bytes: bytes,
            tensor_data_offset: 4096,
            total_tensor_bytes: bytes,
            shared_critical_bytes: bytes / 4,
            attention_bytes: bytes / 4,
            dense_ffn_bytes: bytes / 2,
            moe_experts_bytes: 0,
            other_bytes: 0,
            tensor_count: 100,
            block_count: Some(24),
            context_length: Some(4096),
            embedding_length: Some(2048),
            head_count: Some(16),
            head_count_kv: Some(4),
            attention_key_length: Some(128),
            expert_count: None,
            expert_used_count: None,
            vocab_size: Some(100_000),
            quant_histogram: BTreeMap::new(),
        }
    }

    #[test]
    fn discovers_downloadable_dflash2_for_known_family() {
        let hw = HardwareProfile {
            arch: "x86_64",
            cpu_brand: "Test".into(),
            physical_cores: 6,
            logical_threads: 12,
            simd: SimdCaps::default(),
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_ram_bytes: 10 * 1024 * 1024 * 1024,
            total_swap_bytes: 0,
        };
        let summary = test_summary("Phi-4-mini-instruct", "phi3", 2_400_000_000);
        let plan = plan_placement(&hw, &summary);
        let res = discover_draft_model(
            Path::new("/nonexistent/Phi-4-mini-instruct-Q4_K_M.gguf"),
            &summary,
            &plan,
            None,
            &[],
        );
        match res {
            DraftDiscovery::DownloadAvailable(entry) => {
                assert!(entry.is_dflash2);
                assert!(entry.name.contains("Phi-4"));
            }
            other => panic!("expected DownloadAvailable, got {other:?}"),
        }
    }
}
