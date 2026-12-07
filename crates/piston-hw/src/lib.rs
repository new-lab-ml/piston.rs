//! Hardware detection, safe memory budgeting, and RAM/Disk placement planning.

use piston_gguf::ModelSummary;
use sysinfo::System;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Detected CPU SIMD capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SimdCaps {
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    pub avx512vnni: bool,
    pub neon: bool,
}

impl SimdCaps {
    /// Probes the current CPU at runtime.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                ..Self::default()
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::default()
        }
    }

    /// Returns a human-readable list of active SIMD instruction sets.
    pub fn active_labels(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.avx512vnni {
            out.push("AVX-512 VNNI");
        }
        if self.avx512f {
            out.push("AVX-512F");
        }
        if self.avx512bw {
            out.push("AVX-512BW");
        }
        if self.avx512vl {
            out.push("AVX-512VL");
        }
        if self.avx2 {
            out.push("AVX2");
        }
        if self.fma {
            out.push("FMA");
        }
        if self.f16c {
            out.push("F16C");
        }
        if self.neon {
            out.push("NEON");
        }
        out
    }
}

/// Snapshot of host hardware and memory resources.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardwareProfile {
    pub arch: &'static str,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub simd: SimdCaps,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub total_swap_bytes: u64,
}

impl HardwareProfile {
    /// Probes the host machine using `sysinfo` and runtime CPUID.
    pub fn detect() -> Self {
        let mut sys = System::new_all();
        sys.refresh_memory();
        sys.refresh_cpu_all();

        let logical_threads = sys.cpus().len().max(1);
        let physical_cores = sys.physical_core_count().unwrap_or(logical_threads).max(1);
        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.to_string());

        Self {
            arch: std::env::consts::ARCH,
            cpu_brand,
            physical_cores,
            logical_threads,
            simd: SimdCaps::detect(),
            total_ram_bytes: sys.total_memory(),
            available_ram_bytes: sys.available_memory(),
            total_swap_bytes: sys.total_swap(),
        }
    }

    /// Computes a safe RAM budget for inference so the OS remains responsive.
    ///
    /// Reserves at least 1.5 GiB (or 15% of total RAM) overall, and keeps at least
    /// 512 MiB of currently available RAM untouched for foreground apps.
    pub fn safe_ram_budget_bytes(&self) -> u64 {
        let os_reserve = (self.total_ram_bytes / 100 * 15).max(1536 * MIB);
        let from_total = self.total_ram_bytes.saturating_sub(os_reserve);
        let avail_headroom = (self.available_ram_bytes / 10).max(512 * MIB);
        let from_avail = self.available_ram_bytes.saturating_sub(avail_headroom);
        from_total.min(from_avail)
    }

    /// Recommended worker thread count for memory-bandwidth-bound CPU inference.
    pub fn recommended_threads(&self) -> usize {
        self.physical_cores.max(1)
    }
}

/// Strategy chosen by the resource planner for a given model + hardware pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementMode {
    /// Entire model and working buffers fit comfortably in RAM.
    FullRam,
    /// Shared/attention weights pinned in RAM; MoE experts cached in RAM + streamed from disk.
    HybridMoeCache,
    /// Critical weights and hot layers pinned in RAM; cold layers streamed from disk.
    HybridLayerStream,
    /// Extremely tight RAM; minimal active buffers in RAM with aggressive disk streaming.
    DiskStreamMinimal,
}

/// Concrete memory & disk routing plan for running a GGUF model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    pub mode: PlacementMode,
    pub recommended_threads: usize,
    pub safe_ram_budget_bytes: u64,
    pub runtime_overhead_bytes: u64,
    pub estimated_kv_cache_bytes: u64,
    pub working_context_tokens: u64,
    pub pinned_ram_bytes: u64,
    pub dynamic_cache_ram_bytes: u64,
    pub disk_streamed_bytes: u64,
}

/// Estimates KV-cache size in bytes for `ctx_tokens` at F16 (2 bytes per element, K+V).
pub fn estimate_kv_cache_bytes(model: &ModelSummary, ctx_tokens: u64) -> u64 {
    let layers = model.block_count.unwrap_or(32);
    let embd = model.embedding_length.unwrap_or(2048);
    let heads = model.head_count.unwrap_or(16).max(1);
    let kv_heads = model.head_count_kv.unwrap_or(heads);
    let head_dim = embd / heads;
    // 2 (K and V) * 2 bytes (F16) * layers * kv_heads * head_dim * ctx_tokens
    2u64.saturating_mul(2)
        .saturating_mul(layers)
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(ctx_tokens)
}

/// Builds an automatic RAM vs. Disk placement plan for `model` on `hw`.
pub fn plan_placement(hw: &HardwareProfile, model: &ModelSummary) -> PlacementPlan {
    let safe_budget = hw.safe_ram_budget_bytes();
    let working_ctx = model.context_length.unwrap_or(4096).min(4096);
    let kv_bytes = estimate_kv_cache_bytes(model, working_ctx);
    let runtime_overhead = 256 * MIB;

    let budget_for_weights = safe_budget.saturating_sub(kv_bytes.saturating_add(runtime_overhead));
    let total_weights = model.total_tensor_bytes;

    if total_weights <= budget_for_weights && total_weights > 0 {
        return PlacementPlan {
            mode: PlacementMode::FullRam,
            recommended_threads: hw.recommended_threads(),
            safe_ram_budget_bytes: safe_budget,
            runtime_overhead_bytes: runtime_overhead,
            estimated_kv_cache_bytes: kv_bytes,
            working_context_tokens: working_ctx,
            pinned_ram_bytes: total_weights,
            dynamic_cache_ram_bytes: 0,
            disk_streamed_bytes: 0,
        };
    }

    if model.is_moe() {
        let core_weights = model
            .shared_critical_bytes
            .saturating_add(model.attention_bytes)
            .saturating_add(model.other_bytes);

        if core_weights <= budget_for_weights {
            let expert_cache = budget_for_weights
                .saturating_sub(core_weights)
                .min(model.moe_experts_bytes);
            let disk_streamed = total_weights.saturating_sub(core_weights + expert_cache);
            return PlacementPlan {
                mode: PlacementMode::HybridMoeCache,
                recommended_threads: hw.recommended_threads(),
                safe_ram_budget_bytes: safe_budget,
                runtime_overhead_bytes: runtime_overhead,
                estimated_kv_cache_bytes: kv_bytes,
                working_context_tokens: working_ctx,
                pinned_ram_bytes: core_weights,
                dynamic_cache_ram_bytes: expert_cache,
                disk_streamed_bytes: disk_streamed,
            };
        }
    }

    if model.shared_critical_bytes <= budget_for_weights {
        let layer_cache = budget_for_weights.saturating_sub(model.shared_critical_bytes);
        let pinned = model.shared_critical_bytes;
        let cached = layer_cache.min(total_weights.saturating_sub(pinned));
        let disk_streamed = total_weights.saturating_sub(pinned + cached);
        return PlacementPlan {
            mode: PlacementMode::HybridLayerStream,
            recommended_threads: hw.recommended_threads(),
            safe_ram_budget_bytes: safe_budget,
            runtime_overhead_bytes: runtime_overhead,
            estimated_kv_cache_bytes: kv_bytes,
            working_context_tokens: working_ctx,
            pinned_ram_bytes: pinned,
            dynamic_cache_ram_bytes: cached,
            disk_streamed_bytes: disk_streamed,
        };
    }

    let minimal_ram = budget_for_weights.min(total_weights);
    PlacementPlan {
        mode: PlacementMode::DiskStreamMinimal,
        recommended_threads: hw.recommended_threads(),
        safe_ram_budget_bytes: safe_budget,
        runtime_overhead_bytes: runtime_overhead,
        estimated_kv_cache_bytes: kv_bytes,
        working_context_tokens: working_ctx,
        pinned_ram_bytes: minimal_ram,
        dynamic_cache_ram_bytes: 0,
        disk_streamed_bytes: total_weights.saturating_sub(minimal_ram),
    }
}

/// Formats a byte count into a human-readable string (GiB / MiB / KiB).
pub fn format_bytes(bytes: u64) -> String {
    if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn sample_hw(total_gib: u64, avail_gib: u64) -> HardwareProfile {
        HardwareProfile {
            arch: "x86_64",
            cpu_brand: "Test CPU".to_string(),
            physical_cores: 6,
            logical_threads: 12,
            simd: SimdCaps {
                avx2: true,
                fma: true,
                ..SimdCaps::default()
            },
            total_ram_bytes: total_gib * GIB,
            available_ram_bytes: avail_gib * GIB,
            total_swap_bytes: 4 * GIB,
        }
    }

    #[test]
    fn small_dense_model_fits_in_full_ram() {
        let hw = sample_hw(16, 10);
        let model = ModelSummary {
            architecture: "phi3".into(),
            name: Some("Phi-4-mini".into()),
            file_size_bytes: 2_500 * MIB,
            tensor_data_offset: 4096,
            total_tensor_bytes: 2_400 * MIB,
            shared_critical_bytes: 200 * MIB,
            attention_bytes: 800 * MIB,
            dense_ffn_bytes: 1_400 * MIB,
            moe_experts_bytes: 0,
            other_bytes: 0,
            tensor_count: 200,
            block_count: Some(32),
            context_length: Some(4096),
            embedding_length: Some(3072),
            head_count: Some(24),
            head_count_kv: Some(8),
            expert_count: None,
            expert_used_count: None,
            vocab_size: Some(100_000),
            quant_histogram: BTreeMap::new(),
        };

        let plan = plan_placement(&hw, &model);
        assert_eq!(plan.mode, PlacementMode::FullRam);
        assert_eq!(plan.disk_streamed_bytes, 0);
        assert_eq!(plan.recommended_threads, 6);
    }

    #[test]
    fn large_moe_model_uses_hybrid_moe_cache_on_16gb_ram() {
        let hw = sample_hw(16, 9);
        let model = ModelSummary {
            architecture: "qwen3moe".into(),
            name: Some("Qwen4-35B-A3B".into()),
            file_size_bytes: 19 * GIB,
            tensor_data_offset: 4096,
            total_tensor_bytes: 19 * GIB,
            shared_critical_bytes: 512 * MIB,
            attention_bytes: 1_500 * MIB,
            dense_ffn_bytes: 0,
            moe_experts_bytes: 17 * GIB,
            other_bytes: 0,
            tensor_count: 400,
            block_count: Some(40),
            context_length: Some(32768),
            embedding_length: Some(2048),
            head_count: Some(16),
            head_count_kv: Some(4),
            expert_count: Some(128),
            expert_used_count: Some(8),
            vocab_size: Some(151_936),
            quant_histogram: BTreeMap::new(),
        };

        let plan = plan_placement(&hw, &model);
        assert_eq!(plan.mode, PlacementMode::HybridMoeCache);
        assert!(plan.pinned_ram_bytes >= model.shared_critical_bytes + model.attention_bytes);
        assert!(plan.dynamic_cache_ram_bytes > 0);
        assert!(plan.disk_streamed_bytes > 0);
    }
}
