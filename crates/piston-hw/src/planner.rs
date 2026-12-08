use piston_gguf::ModelSummary;

use crate::detect::{HardwareProfile, MIB};

/// KV-cache quantization mode (SealKV 4-bit default, automatic 2-bit fallback under memory pressure).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvQuantMode {
    /// SealKV 4-bit TCQ (~4.5 bits/element effective including block headers).
    Seal4Bit,
    /// SealKV 2-bit TCQ (~2.5 bits/element effective including block headers).
    Seal2Bit,
    /// Uncompressed F16 (2 bytes/element).
    F16,
    /// Uncompressed F32 (4 bytes/element).
    F32,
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

/// Concrete multi-tier (RAM / VRAM / Disk) routing plan for running a GGUF model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    pub mode: PlacementMode,
    pub kv_quant_mode: KvQuantMode,
    pub recommended_threads: usize,
    pub safe_ram_budget_bytes: u64,
    pub vram_budget_bytes: u64,
    pub runtime_overhead_bytes: u64,
    pub estimated_kv_cache_bytes: u64,
    pub working_context_tokens: u64,
    pub pinned_ram_bytes: u64,
    pub dynamic_cache_ram_bytes: u64,
    pub disk_streamed_bytes: u64,
}

/// Estimates KV-cache size in bytes for `ctx_tokens` under `mode`.
pub fn estimate_kv_cache_bytes_with_mode(
    model: &ModelSummary,
    ctx_tokens: u64,
    mode: KvQuantMode,
) -> u64 {
    let layers = model.block_count.unwrap_or(32);
    let embd = model.embedding_length.unwrap_or(2048);
    let heads = model.head_count.unwrap_or(16).max(1);
    let kv_heads = model.head_count_kv.unwrap_or(heads);
    let head_dim = model.attention_key_length.unwrap_or(embd / heads);
    // 2 (K and V) * layers * kv_heads * head_dim * ctx_tokens
    let elems = 2u64
        .saturating_mul(layers)
        .saturating_mul(kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(ctx_tokens);
    match mode {
        KvQuantMode::F32 => elems.saturating_mul(4),
        KvQuantMode::F16 => elems.saturating_mul(2),
        // SealKV 4-bit + per-block offset/scale headers (~4.5 bits/elem = 9/16 bytes/elem).
        KvQuantMode::Seal4Bit => elems.saturating_mul(9).div_ceil(16),
        // SealKV 2-bit + per-block offset/scale headers (~2.5 bits/elem = 5/16 bytes/elem).
        KvQuantMode::Seal2Bit => elems.saturating_mul(5).div_ceil(16),
    }
}

/// Estimates KV-cache size in bytes for `ctx_tokens` using default SealKV 4-bit quantization.
pub fn estimate_kv_cache_bytes(model: &ModelSummary, ctx_tokens: u64) -> u64 {
    estimate_kv_cache_bytes_with_mode(model, ctx_tokens, KvQuantMode::Seal4Bit)
}

/// Builds an automatic RAM / VRAM / Disk placement plan for `model` on `hw`.
///
/// Uses SealKV 4-bit by default and automatically switches to SealKV 2-bit when
/// 4-bit KV cache would squeeze weight placement or exceed 25% of the safe RAM budget.
pub fn plan_placement(hw: &HardwareProfile, model: &ModelSummary) -> PlacementPlan {
    let safe_budget = hw.safe_ram_budget_bytes();
    let working_ctx = model.context_length.unwrap_or(4096).min(4096);
    let runtime_overhead = 256 * MIB;
    let total_weights = model.total_tensor_bytes;

    let kv_4bit = estimate_kv_cache_bytes_with_mode(model, working_ctx, KvQuantMode::Seal4Bit);
    let kv_2bit = estimate_kv_cache_bytes_with_mode(model, working_ctx, KvQuantMode::Seal2Bit);

    let budget_4bit = safe_budget.saturating_sub(kv_4bit.saturating_add(runtime_overhead));
    let core_needed = if model.is_moe() {
        model
            .shared_critical_bytes
            .saturating_add(model.attention_bytes)
            .saturating_add(model.other_bytes)
    } else {
        model.shared_critical_bytes
    };

    // Auto-switch to Seal2Bit if 4-bit KV exceeds 25% of safe RAM or prevents fitting model weights.
    let use_2bit = kv_4bit > safe_budget / 4
        || (total_weights > budget_4bit
            && total_weights
                <= safe_budget.saturating_sub(kv_2bit.saturating_add(runtime_overhead)))
        || (core_needed > budget_4bit
            && core_needed <= safe_budget.saturating_sub(kv_2bit.saturating_add(runtime_overhead)));

    let (kv_quant_mode, kv_bytes) = if use_2bit {
        (KvQuantMode::Seal2Bit, kv_2bit)
    } else {
        (KvQuantMode::Seal4Bit, kv_4bit)
    };

    let budget_for_weights = safe_budget.saturating_sub(kv_bytes.saturating_add(runtime_overhead));

    if total_weights <= budget_for_weights && total_weights > 0 {
        return PlacementPlan {
            mode: PlacementMode::FullRam,
            kv_quant_mode,
            recommended_threads: hw.recommended_threads(),
            safe_ram_budget_bytes: safe_budget,
            vram_budget_bytes: 0,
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
                kv_quant_mode,
                recommended_threads: hw.recommended_threads(),
                safe_ram_budget_bytes: safe_budget,
                vram_budget_bytes: 0,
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
            kv_quant_mode,
            recommended_threads: hw.recommended_threads(),
            safe_ram_budget_bytes: safe_budget,
            vram_budget_bytes: 0,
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
        kv_quant_mode,
        recommended_threads: hw.recommended_threads(),
        safe_ram_budget_bytes: safe_budget,
        vram_budget_bytes: 0,
        runtime_overhead_bytes: runtime_overhead,
        estimated_kv_cache_bytes: kv_bytes,
        working_context_tokens: working_ctx,
        pinned_ram_bytes: minimal_ram,
        dynamic_cache_ram_bytes: 0,
        disk_streamed_bytes: total_weights.saturating_sub(minimal_ram),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::detect::{GIB, SimdCaps};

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

    fn assert_invariants(plan: &PlacementPlan, model: &ModelSummary) {
        assert_eq!(
            plan.pinned_ram_bytes + plan.dynamic_cache_ram_bytes + plan.disk_streamed_bytes,
            model.total_tensor_bytes,
            "all model tensor bytes must be accounted for across RAM and disk"
        );
        let weight_ram = plan.pinned_ram_bytes + plan.dynamic_cache_ram_bytes;
        let total_ram = weight_ram + plan.estimated_kv_cache_bytes + plan.runtime_overhead_bytes;
        if plan.safe_ram_budget_bytes >= plan.estimated_kv_cache_bytes + plan.runtime_overhead_bytes
        {
            assert!(
                total_ram <= plan.safe_ram_budget_bytes,
                "planned RAM usage ({total_ram}) must not exceed safe budget ({})",
                plan.safe_ram_budget_bytes
            );
        } else {
            assert_eq!(weight_ram, 0);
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
            attention_key_length: None,
            expert_count: None,
            expert_used_count: None,
            vocab_size: Some(100_000),
            quant_histogram: BTreeMap::new(),
        };

        let plan = plan_placement(&hw, &model);
        assert_eq!(plan.mode, PlacementMode::FullRam);
        assert_eq!(plan.disk_streamed_bytes, 0);
        assert_eq!(plan.recommended_threads, 9);
        assert_invariants(&plan, &model);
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
            attention_key_length: Some(128),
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
        assert_invariants(&plan, &model);
    }

    #[test]
    fn large_dense_model_streams_cold_layers_from_disk() {
        let hw = sample_hw(16, 6);
        let model = ModelSummary {
            architecture: "llama".into(),
            name: Some("Llama-14B-Q4".into()),
            file_size_bytes: 9 * GIB,
            tensor_data_offset: 4096,
            total_tensor_bytes: 9 * GIB,
            shared_critical_bytes: 600 * MIB,
            attention_bytes: 2 * GIB,
            dense_ffn_bytes: 9 * GIB - 2 * GIB - 600 * MIB,
            moe_experts_bytes: 0,
            other_bytes: 0,
            tensor_count: 320,
            block_count: Some(40),
            context_length: Some(8192),
            embedding_length: Some(5120),
            head_count: Some(40),
            head_count_kv: Some(8),
            attention_key_length: Some(128),
            expert_count: None,
            expert_used_count: None,
            vocab_size: Some(128_256),
            quant_histogram: BTreeMap::new(),
        };

        let plan = plan_placement(&hw, &model);
        assert_eq!(plan.mode, PlacementMode::HybridLayerStream);
        assert_eq!(plan.pinned_ram_bytes, model.shared_critical_bytes);
        assert!(plan.dynamic_cache_ram_bytes > 0);
        assert!(plan.disk_streamed_bytes > 0);
        assert_invariants(&plan, &model);
    }

    #[test]
    fn tight_ram_falls_back_to_disk_stream_minimal() {
        let hw = sample_hw(4, 2);
        let model = ModelSummary {
            architecture: "llama".into(),
            name: Some("Huge-Dense".into()),
            file_size_bytes: 12 * GIB,
            tensor_data_offset: 4096,
            total_tensor_bytes: 12 * GIB,
            shared_critical_bytes: 2 * GIB,
            attention_bytes: 4 * GIB,
            dense_ffn_bytes: 6 * GIB,
            moe_experts_bytes: 0,
            other_bytes: 0,
            tensor_count: 300,
            block_count: Some(40),
            context_length: Some(4096),
            embedding_length: Some(4096),
            head_count: Some(32),
            head_count_kv: Some(8),
            attention_key_length: Some(128),
            expert_count: None,
            expert_used_count: None,
            vocab_size: Some(128_000),
            quant_histogram: BTreeMap::new(),
        };

        let plan = plan_placement(&hw, &model);
        assert_eq!(plan.mode, PlacementMode::DiskStreamMinimal);
        assert!(plan.disk_streamed_bytes > 0);
        assert_invariants(&plan, &model);
    }
}
