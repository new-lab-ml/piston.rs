use std::fs::File;
use std::hint::black_box;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use piston_gguf::ModelSummary;

use crate::detect::HardwareProfile;
use crate::planner::{PlacementMode, PlacementPlan};

/// Primary bottleneck limiting token generation speed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bottleneck {
    RamBandwidth,
    DiskIo,
    CpuCompute,
}

/// Measured host bandwidths used to project token generation speed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeasuredBandwidth {
    /// Measured sequential/parallel RAM read throughput in bytes/sec.
    pub ram_read_bytes_per_sec: f64,
    /// Measured model file read throughput in bytes/sec (if disk streaming is needed).
    pub disk_read_bytes_per_sec: Option<f64>,
}

/// Estimated token generation (decode) throughput for a model on host hardware.
#[derive(Debug, Clone, PartialEq)]
pub struct ThroughputEstimate {
    /// Active model weight bytes read per generated token.
    pub active_weight_bytes_per_token: u64,
    /// Estimated RAM bytes read per generated token.
    pub ram_bytes_per_token: u64,
    /// Estimated disk bytes read per generated token.
    pub disk_bytes_per_token: u64,
    /// Measured RAM read bandwidth (bytes/sec).
    pub ram_bandwidth_bytes_per_sec: f64,
    /// Measured disk read bandwidth (bytes/sec), if measured.
    pub disk_bandwidth_bytes_per_sec: Option<f64>,
    /// Realistic baseline generation speed (tokens/sec).
    pub tokens_per_sec: f64,
    /// Primary performance bottleneck.
    pub bottleneck: Bottleneck,
}

impl ThroughputEstimate {
    /// Average generation latency per token in milliseconds.
    pub fn ms_per_token(&self) -> f64 {
        if self.tokens_per_sec > 0.0 {
            1000.0 / self.tokens_per_sec
        } else {
            0.0
        }
    }
}

/// Measures actual multi-threaded RAM read bandwidth (bytes/sec) using a 48 MiB buffer
/// (exceeding typical CPU L3 caches) without hardcoded hardware assumptions.
pub fn measure_ram_bandwidth_bytes_per_sec(threads: usize) -> f64 {
    const BUFFER_BYTES: usize = 48 * 1024 * 1024;
    const PASSES: usize = 2;

    let workers = threads.max(1);
    let len_u64 = BUFFER_BYTES / std::mem::size_of::<u64>();
    // Touch every page so the OS maps physical RAM instead of a shared zero page.
    let data: Vec<u64> = (0..len_u64 as u64)
        .map(|i| i.wrapping_mul(6364136223846793005))
        .collect();

    let chunk_size = (len_u64 / workers).max(1);
    let start = Instant::now();

    for _ in 0..PASSES {
        std::thread::scope(|s| {
            for chunk in data.chunks(chunk_size) {
                s.spawn(move || {
                    let mut acc = 0u64;
                    for &v in chunk {
                        acc = acc.wrapping_add(v);
                    }
                    black_box(acc);
                });
            }
        });
    }

    let elapsed = start.elapsed().as_secs_f64().max(1e-9);
    (BUFFER_BYTES * PASSES) as f64 / elapsed
}

/// Measures actual sequential read throughput (bytes/sec) from `path` starting at `offset`.
pub fn measure_disk_bandwidth_bytes_per_sec(path: &Path, offset: u64) -> Option<f64> {
    const SAMPLE_BYTES: usize = 16 * 1024 * 1024;

    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len <= offset {
        return None;
    }

    let to_read = (file_len - offset).min(SAMPLE_BYTES as u64) as usize;
    if to_read == 0 {
        return None;
    }

    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut buf = vec![0u8; to_read];

    let start = Instant::now();
    file.read_exact(&mut buf).ok()?;
    black_box(&buf);
    let elapsed = start.elapsed().as_secs_f64().max(1e-9);

    Some(to_read as f64 / elapsed)
}

/// Estimates decode throughput (tokens/sec) from model structure, hardware SIMD,
/// placement plan, and measured host bandwidths.
pub fn estimate_throughput(
    hw: &HardwareProfile,
    model: &ModelSummary,
    plan: &PlacementPlan,
    measured: MeasuredBandwidth,
) -> ThroughputEstimate {
    let active_bytes = active_weight_bytes_per_token(model);
    let (ram_bytes, disk_bytes) = split_ram_and_disk_bytes(active_bytes, plan);

    let simd_efficiency = simd_compute_efficiency(hw);
    let effective_ram_bw = (measured.ram_read_bytes_per_sec * simd_efficiency).max(1.0);
    let disk_bw = measured.disk_read_bytes_per_sec.map(|b| b.max(1.0));

    let ram_time = ram_bytes as f64 / effective_ram_bw;
    let disk_time = match (disk_bytes, disk_bw) {
        (0, _) => 0.0,
        (bytes, Some(bw)) => bytes as f64 / bw,
        (_, None) => 0.0,
    };

    // Double-buffered prefetch overlaps disk I/O with RAM/compute work.
    let total_time = ram_time.max(disk_time) + 0.25 * ram_time.min(disk_time);
    let tokens_per_sec = if total_time > 0.0 {
        1.0 / total_time
    } else {
        0.0
    };

    let bottleneck = if simd_efficiency < 0.5 {
        Bottleneck::CpuCompute
    } else if disk_time > ram_time {
        Bottleneck::DiskIo
    } else {
        Bottleneck::RamBandwidth
    };

    ThroughputEstimate {
        active_weight_bytes_per_token: active_bytes,
        ram_bytes_per_token: ram_bytes,
        disk_bytes_per_token: disk_bytes,
        ram_bandwidth_bytes_per_sec: measured.ram_read_bytes_per_sec,
        disk_bandwidth_bytes_per_sec: disk_bw,
        tokens_per_sec,
        bottleneck,
    }
}

fn active_weight_bytes_per_token(model: &ModelSummary) -> u64 {
    if model.is_moe() {
        let total_experts = model.expert_count.unwrap_or(1).max(1);
        let used_experts = model.expert_used_count.unwrap_or(1).min(total_experts);
        let active_moe =
            (model.moe_experts_bytes as f64 * (used_experts as f64 / total_experts as f64)) as u64;
        model
            .shared_critical_bytes
            .saturating_add(model.attention_bytes)
            .saturating_add(model.other_bytes)
            .saturating_add(active_moe)
            .max(1)
    } else {
        model.total_tensor_bytes.max(1)
    }
}

fn split_ram_and_disk_bytes(active_bytes: u64, plan: &PlacementPlan) -> (u64, u64) {
    if plan.disk_streamed_bytes == 0 || plan.mode == PlacementMode::FullRam {
        return (active_bytes, 0);
    }

    let streamable_active = active_bytes.saturating_sub(plan.pinned_ram_bytes);
    let total_non_pinned = plan
        .dynamic_cache_ram_bytes
        .saturating_add(plan.disk_streamed_bytes);

    if total_non_pinned == 0 || streamable_active == 0 {
        return (active_bytes, 0);
    }

    let raw_disk_ratio = plan.disk_streamed_bytes as f64 / total_non_pinned as f64;
    let cache_discount = if plan.dynamic_cache_ram_bytes > 0 {
        0.75
    } else {
        1.0
    };
    let effective_miss_ratio = (raw_disk_ratio * cache_discount).clamp(0.0, 1.0);
    let disk_bytes = (streamable_active as f64 * effective_miss_ratio) as u64;
    let ram_bytes = active_bytes.saturating_sub(disk_bytes);

    (ram_bytes, disk_bytes)
}

fn simd_compute_efficiency(hw: &HardwareProfile) -> f64 {
    if hw.simd.avx512vnni || hw.simd.avx512f {
        1.0
    } else if (hw.simd.avx2 && hw.simd.fma) || hw.simd.neon {
        0.9
    } else {
        0.25
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::detect::{GIB, MIB, SimdCaps};
    use crate::planner::plan_placement;

    fn test_hw(avx512: bool) -> HardwareProfile {
        HardwareProfile {
            arch: "x86_64",
            cpu_brand: "Test CPU".to_string(),
            physical_cores: 6,
            logical_threads: 12,
            simd: SimdCaps {
                avx2: true,
                fma: true,
                avx512f: avx512,
                avx512vnni: avx512,
                ..SimdCaps::default()
            },
            total_ram_bytes: 16 * GIB,
            available_ram_bytes: 10 * GIB,
            total_swap_bytes: 4 * GIB,
        }
    }

    #[test]
    fn dense_full_ram_is_ram_bandwidth_bound() {
        let hw = test_hw(true);
        let model = ModelSummary {
            architecture: "phi3".into(),
            name: Some("Phi-4-mini".into()),
            file_size_bytes: 2_500 * MIB,
            tensor_data_offset: 4096,
            total_tensor_bytes: 2_400 * MIB,
            shared_critical_bytes: 480 * MIB,
            attention_bytes: 500 * MIB,
            dense_ffn_bytes: 1_420 * MIB,
            moe_experts_bytes: 0,
            other_bytes: 0,
            tensor_count: 196,
            block_count: Some(32),
            context_length: Some(131072),
            embedding_length: Some(3072),
            head_count: Some(24),
            head_count_kv: Some(8),
            attention_key_length: None,
            expert_count: None,
            expert_used_count: None,
            vocab_size: Some(200_000),
            quant_histogram: BTreeMap::new(),
        };
        let plan = plan_placement(&hw, &model);
        let measured = MeasuredBandwidth {
            ram_read_bytes_per_sec: 25_000_000_000.0,
            disk_read_bytes_per_sec: None,
        };
        let est = estimate_throughput(&hw, &model, &plan, measured);

        assert_eq!(est.bottleneck, Bottleneck::RamBandwidth);
        assert_eq!(est.disk_bytes_per_token, 0);
        assert!(est.tokens_per_sec > 5.0 && est.tokens_per_sec < 25.0);
        assert!(est.ms_per_token() > 0.0);
    }

    #[test]
    fn moe_with_disk_streaming_uses_only_active_experts() {
        let hw = test_hw(true);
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
        let measured = MeasuredBandwidth {
            ram_read_bytes_per_sec: 25_000_000_000.0,
            disk_read_bytes_per_sec: Some(2_000_000_000.0),
        };
        let est = estimate_throughput(&hw, &model, &plan, measured);

        assert!(est.active_weight_bytes_per_token < 4 * GIB);
        assert!(est.disk_bytes_per_token > 0);
        assert!(est.tokens_per_sec > 1.0);
    }

    #[test]
    fn ram_bandwidth_measurement_returns_positive_value() {
        let bw = measure_ram_bandwidth_bytes_per_sec(2);
        assert!(bw > 100_000_000.0);
    }
}
