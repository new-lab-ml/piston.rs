use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

fn profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PISTON_PROFILE").is_some())
}

#[derive(Default)]
struct StepProf {
    qkv_us: u64,
    attn_us: u64,
    wo_us: u64,
    ffn_up_us: u64,
    swiglu_us: u64,
    ffn_down_us: u64,
    norm_rope_us: u64,
    load_us: u64,
    out_us: u64,
}

impl StepProf {
    fn print(&self, label: &str, batch: usize) {
        let total = self.qkv_us
            + self.attn_us
            + self.wo_us
            + self.ffn_up_us
            + self.swiglu_us
            + self.ffn_down_us
            + self.norm_rope_us
            + self.load_us
            + self.out_us;
        eprintln!(
            "[PROF {label} b={batch}] total={:.2}ms | qkv={:.2} attn={:.2} wo={:.2} ffn_up={:.2} swiglu={:.2} ffn_dn={:.2} nr={:.2} load={:.2} out={:.2}",
            total as f64 / 1000.0,
            self.qkv_us as f64 / 1000.0,
            self.attn_us as f64 / 1000.0,
            self.wo_us as f64 / 1000.0,
            self.ffn_up_us as f64 / 1000.0,
            self.swiglu_us as f64 / 1000.0,
            self.ffn_down_us as f64 / 1000.0,
            self.norm_rope_us as f64 / 1000.0,
            self.load_us as f64 / 1000.0,
            self.out_us as f64 / 1000.0,
        );
    }
}

use piston_cache::{CacheStats, WeightCache, WeightKey};
use piston_gguf::{GgmlType, GgufFile, TensorInfo};
use piston_hw::{HardwareProfile, PlacementMode, PlacementPlan, plan_placement};
use piston_io::{DiskWeightSource, MmapWeightSource, TensorRegion, WeightSource};
use piston_kernels::{
    ScratchBuffer, add_inplace, attention_gqa, attention_gqa_batch, attention_gqa_batch_masked,
    dequantize_row, mat_mat_mul, mat_vec_mul, rmsnorm, rmsnorm_batch, rope_inplace_ext,
    swiglu_batch_fused, swiglu_inplace, top_k_softmax_routing,
};

enum WeightBytes<'a> {
    Pinned(&'a [u8]),
    Cached(Arc<[u8]>),
}

impl std::ops::Deref for WeightBytes<'_> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            WeightBytes::Pinned(s) => s,
            WeightBytes::Cached(a) => a,
        }
    }
}

struct WeightStore {
    source: Arc<dyn WeightSource>,
    cache: WeightCache,
    pinned_slots: Vec<Option<Arc<[u8]>>>,
    pinned_hits: std::sync::atomic::AtomicU64,
}

impl WeightStore {
    #[inline]
    fn load_bytes(&self, slot: &TensorSlot) -> Result<WeightBytes<'_>, EngineError> {
        if let Some(Some(arc)) = self.pinned_slots.get(slot.index) {
            self.pinned_hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(WeightBytes::Pinned(arc));
        }
        Ok(WeightBytes::Cached(self.cache.get_or_load(
            WeightKey::tensor(slot.index),
            slot.region,
            self.source.as_ref(),
        )?))
    }

    fn load_expert_bytes(
        &self,
        slot: &TensorSlot,
        expert_idx: usize,
        expert_count: usize,
    ) -> Result<Arc<[u8]>, EngineError> {
        let slice_len = slot.region.len / expert_count.max(1);
        let region = TensorRegion {
            file_offset: slot.region.file_offset + (expert_idx * slice_len) as u64,
            len: slice_len,
        };
        Ok(self.cache.get_or_load(
            WeightKey::expert(slot.index, expert_idx),
            region,
            self.source.as_ref(),
        )?)
    }

    fn stats(&self) -> CacheStats {
        let mut s = self.cache.stats();
        s.hits += self.pinned_hits.load(std::sync::atomic::Ordering::Relaxed);
        s
    }
}

use crate::config::ModelConfig;
use crate::error::EngineError;
use crate::sampler::{Sampler, SamplerConfig};
use crate::speculative::{NgramDrafter, verify_deterministic_draft};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
struct TensorSlot {
    index: usize,
    ggml_type: GgmlType,
    region: TensorRegion,
    rows: usize,
    cols: usize,
}

impl TensorSlot {
    fn from_info(
        index: usize,
        info: &TensorInfo,
        tensor_data_offset: u64,
    ) -> Result<Self, EngineError> {
        let region = TensorRegion::whole_tensor(tensor_data_offset, info)?;
        let cols = info.dims.first().copied().unwrap_or(1) as usize;
        let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
        Ok(Self {
            index,
            ggml_type: info.ggml_type,
            region,
            rows,
            cols,
        })
    }
}

#[allow(clippy::large_enum_variant)]
enum QkvWeights {
    Fused {
        qkv: TensorSlot,
    },
    Split {
        q: TensorSlot,
        k: TensorSlot,
        v: TensorSlot,
        q_bias: Option<TensorSlot>,
        k_bias: Option<TensorSlot>,
        v_bias: Option<TensorSlot>,
    },
}

enum FfnWeights {
    DenseFused {
        gate_up: TensorSlot,
        down: TensorSlot,
    },
    DenseSplit {
        gate: TensorSlot,
        up: TensorSlot,
        down: TensorSlot,
    },
    Moe {
        router: TensorSlot,
        gate_exps: TensorSlot,
        up_exps: TensorSlot,
        down_exps: TensorSlot,
        shared_gate: Option<TensorSlot>,
        shared_up: Option<TensorSlot>,
        shared_down: Option<TensorSlot>,
    },
}

struct LayerWeights {
    attn_norm: TensorSlot,
    qkv: QkvWeights,
    q_norm: Option<TensorSlot>,
    k_norm: Option<TensorSlot>,
    attn_output: TensorSlot,
    ffn_norm: TensorSlot,
    ffn: FfnWeights,
}

/// Progress update emitted while pinning critical weights during [`Engine::load_with_progress`].
#[derive(Debug, Clone, Copy)]
pub struct LoadProgress {
    pub pinned_tensors: usize,
    pub total_tensors_to_pin: usize,
    pub pinned_bytes: u64,
}

/// Statistics returned after completing a generation turn.
#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    /// Time To First Token (prefill + first token sampling) in milliseconds.
    pub ttft_ms: f64,
    /// Time Per Output Token / Inter-Token Latency in milliseconds.
    pub tpot_ms: f64,
    pub prompt_eval_ms: f64,
    pub eval_ms: f64,
    pub total_ms: f64,
    pub prompt_eval_tok_per_sec: f64,
    /// Per-user decode speed (tokens/sec).
    pub eval_tok_per_sec: f64,
    /// Total system throughput (prompt + generated tokens / total time).
    pub throughput_tok_per_sec: f64,
    pub cache_stats: CacheStats,
    pub source_bytes_read: u64,
    pub turn_source_bytes_read: u64,
}

struct BatchScratch {
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    qkv_fused: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    ffn_fused: Vec<f32>,
    att_out: Vec<f32>,
    logits: Vec<f32>,
}

impl BatchScratch {
    fn new() -> Self {
        Self {
            x: Vec::new(),
            xb: Vec::new(),
            xb2: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            qkv_fused: Vec::new(),
            hb: Vec::new(),
            hb2: Vec::new(),
            ffn_fused: Vec::new(),
            att_out: Vec::new(),
            logits: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        batch: usize,
        embd: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_dim: usize,
        vocab_size: usize,
    ) {
        let ensure_len = |buf: &mut Vec<f32>, len: usize| {
            if buf.len() < len {
                buf.resize(len, 0.0);
            }
        };
        ensure_len(&mut self.x, batch * embd);
        ensure_len(&mut self.xb, batch * embd);
        ensure_len(&mut self.xb2, batch * embd);
        ensure_len(&mut self.q, batch * q_dim);
        ensure_len(&mut self.k, batch * kv_dim);
        ensure_len(&mut self.v, batch * kv_dim);
        ensure_len(&mut self.qkv_fused, batch * (q_dim + 2 * kv_dim));
        ensure_len(&mut self.hb, batch * ffn_dim);
        ensure_len(&mut self.hb2, batch * ffn_dim);
        ensure_len(&mut self.ffn_fused, batch * ffn_dim * 2);
        ensure_len(&mut self.att_out, batch * q_dim);
        ensure_len(&mut self.logits, batch * vocab_size);
    }
}

/// Core transformer inference engine with hybrid RAM/Disk weight caching.
pub struct Engine {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub hw: HardwareProfile,
    pub plan: PlacementPlan,
    pub total_tensors: usize,
    pub pinned_tensors: usize,
    weights: WeightStore,
    token_embd: TensorSlot,
    output: TensorSlot,
    output_norm: TensorSlot,
    layers: Vec<LayerWeights>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    kv_pos: usize,
    pending_eos: Option<u32>,
    token_history: Vec<u32>,
    drafter: NgramDrafter,
    scratch: ScratchBuffer,
    batch: BatchScratch,
    fused_qkv_buf: Vec<f32>,
    fused_ffn_buf: Vec<f32>,
    norm_f32_cache: HashMap<usize, Vec<f32>>,
    rope_factors: Option<Vec<f32>>,
    threads: usize,
}

impl Engine {
    /// Loads a GGUF model, plans RAM/Disk placement for the host, and pins critical weights.
    pub fn load(
        path: impl AsRef<Path>,
        threads_override: Option<usize>,
    ) -> Result<Self, EngineError> {
        Self::load_with_progress(path, threads_override, |_| {})
    }

    /// Loads a GGUF model and reports weight-pinning progress via `on_progress`.
    pub fn load_with_progress<F>(
        path: impl AsRef<Path>,
        threads_override: Option<usize>,
        mut on_progress: F,
    ) -> Result<Self, EngineError>
    where
        F: FnMut(LoadProgress),
    {
        let path = path.as_ref();
        let gguf = Arc::new(GgufFile::open(path)?);
        let total_tensors = gguf.tensors.len();
        let summary = gguf.summary();
        let mut hw = HardwareProfile::detect();
        if let Some(t) = threads_override {
            let t = t.max(1);
            hw.physical_cores = t;
            hw.logical_threads = t;
        }
        let plan = plan_placement(&hw, &summary);
        let config = ModelConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let source: Arc<dyn WeightSource> = if plan.mode == PlacementMode::FullRam {
            Arc::new(MmapWeightSource::new(Arc::clone(&gguf)))
        } else {
            Arc::new(DiskWeightSource::open(path)?)
        };

        let cache = WeightCache::new(plan.safe_ram_budget_bytes);
        let tensor_map: HashMap<&str, usize> = gguf
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.as_str(), i))
            .collect();

        let slot = |name: &str| -> Result<TensorSlot, EngineError> {
            let &idx = tensor_map
                .get(name)
                .ok_or_else(|| EngineError::MissingTensor(name.to_string()))?;
            TensorSlot::from_info(idx, &gguf.tensors[idx], gguf.tensor_data_offset)
        };
        let opt_slot = |name: &str| -> Result<Option<TensorSlot>, EngineError> {
            match tensor_map.get(name) {
                Some(&idx) => Ok(Some(TensorSlot::from_info(
                    idx,
                    &gguf.tensors[idx],
                    gguf.tensor_data_offset,
                )?)),
                None => Ok(None),
            }
        };

        let token_embd = slot("token_embd.weight")?;
        let output = opt_slot("output.weight")?.unwrap_or_else(|| token_embd.clone());
        let output_norm = slot("output_norm.weight")?;

        let mut layers = Vec::with_capacity(config.block_count);
        for l in 0..config.block_count {
            let attn_norm = slot(&format!("blk.{l}.attn_norm.weight"))?;
            let qkv = if let Some(fused) = opt_slot(&format!("blk.{l}.attn_qkv.weight"))? {
                QkvWeights::Fused { qkv: fused }
            } else {
                QkvWeights::Split {
                    q: slot(&format!("blk.{l}.attn_q.weight"))?,
                    k: slot(&format!("blk.{l}.attn_k.weight"))?,
                    v: slot(&format!("blk.{l}.attn_v.weight"))?,
                    q_bias: opt_slot(&format!("blk.{l}.attn_q.bias"))?,
                    k_bias: opt_slot(&format!("blk.{l}.attn_k.bias"))?,
                    v_bias: opt_slot(&format!("blk.{l}.attn_v.bias"))?,
                }
            };
            let q_norm = opt_slot(&format!("blk.{l}.attn_q_norm.weight"))?;
            let k_norm = opt_slot(&format!("blk.{l}.attn_k_norm.weight"))?;
            let attn_output = slot(&format!("blk.{l}.attn_output.weight"))?;
            let ffn_norm = slot(&format!("blk.{l}.ffn_norm.weight"))?;

            let ffn = if let Some(router) = opt_slot(&format!("blk.{l}.ffn_gate_inp.weight"))? {
                FfnWeights::Moe {
                    router,
                    gate_exps: slot(&format!("blk.{l}.ffn_gate_exps.weight"))?,
                    up_exps: slot(&format!("blk.{l}.ffn_up_exps.weight"))?,
                    down_exps: slot(&format!("blk.{l}.ffn_down_exps.weight"))?,
                    shared_gate: opt_slot(&format!("blk.{l}.ffn_gate_shexp.weight"))?,
                    shared_up: opt_slot(&format!("blk.{l}.ffn_up_shexp.weight"))?,
                    shared_down: opt_slot(&format!("blk.{l}.ffn_down_shexp.weight"))?,
                }
            } else if let Some(gate) = opt_slot(&format!("blk.{l}.ffn_gate.weight"))? {
                FfnWeights::DenseSplit {
                    gate,
                    up: slot(&format!("blk.{l}.ffn_up.weight"))?,
                    down: slot(&format!("blk.{l}.ffn_down.weight"))?,
                }
            } else {
                FfnWeights::DenseFused {
                    gate_up: slot(&format!("blk.{l}.ffn_up.weight"))?,
                    down: slot(&format!("blk.{l}.ffn_down.weight"))?,
                }
            };

            layers.push(LayerWeights {
                attn_norm,
                qkv,
                q_norm,
                k_norm,
                attn_output,
                ffn_norm,
                ffn,
            });
        }

        let working_ctx = (plan.working_context_tokens as usize).min(config.context_length);
        let rope_factors_slot = if working_ctx > config.rope_orig_context_length {
            opt_slot("rope_factors_long.weight")?.or(opt_slot("blk.0.rope_factors_long.weight")?)
        } else {
            opt_slot("rope_factors_short.weight")?.or(opt_slot("blk.0.rope_factors_short.weight")?)
        };
        let rope_factors = if let Some(rf) = rope_factors_slot {
            let raw = source.read_region(rf.region)?;
            let mut f32_buf = vec![0.0f32; rf.cols];
            dequantize_row(rf.ggml_type, &raw, &mut f32_buf)?;
            Some(f32_buf)
        } else {
            None
        };
        let q_dim = config.head_count * config.head_dim;
        let kv_dim = config.head_count_kv * config.head_dim;
        let k_cache = vec![vec![0.0f32; working_ctx * kv_dim]; config.block_count];
        let v_cache = vec![vec![0.0f32; working_ctx * kv_dim]; config.block_count];

        let scratch = ScratchBuffer::new(
            config.embedding_length,
            q_dim,
            kv_dim,
            config.feed_forward_length,
            config.head_count,
            working_ctx,
            config.vocab_size,
            config.expert_count,
        );

        let ffn_buf_len = config.feed_forward_length * 2;
        let mut engine = Self {
            threads: plan.recommended_threads,
            config,
            tokenizer,
            hw,
            plan,
            total_tensors,
            pinned_tensors: 0,
            weights: WeightStore {
                source,
                cache,
                pinned_slots: vec![None; total_tensors],
                pinned_hits: std::sync::atomic::AtomicU64::new(0),
            },
            token_embd,
            output,
            output_norm,
            layers,
            k_cache,
            v_cache,
            kv_pos: 0,
            pending_eos: None,
            token_history: Vec::new(),
            drafter: NgramDrafter::new(),
            scratch,
            batch: BatchScratch::new(),
            fused_qkv_buf: vec![0.0; q_dim + 2 * kv_dim],
            fused_ffn_buf: vec![0.0; ffn_buf_len],
            norm_f32_cache: HashMap::new(),
            rope_factors,
        };

        engine.pin_critical_weights(&mut on_progress)?;
        if engine.plan.mode == PlacementMode::FullRam {
            // Release the 2+ GiB file mmap now that all weights are pinned in RAM cache.
            drop(gguf);
            engine.weights.source = Arc::new(DiskWeightSource::open(path)?);
        }
        Ok(engine)
    }

    /// Returns the number of tokens currently stored in the KV cache.
    pub fn context_used(&self) -> usize {
        self.kv_pos
    }

    /// Returns the current cache telemetry snapshot.
    pub fn cache_stats(&self) -> CacheStats {
        self.weights.stats()
    }

    /// Clears conversation history and resets the KV cache position to zero.
    pub fn reset_context(&mut self) {
        self.kv_pos = 0;
        self.pending_eos = None;
        self.token_history.clear();
        self.drafter.reset();
    }

    fn pin_critical_weights<F>(&mut self, on_progress: &mut F) -> Result<(), EngineError>
    where
        F: FnMut(LoadProgress),
    {
        let mut to_pin: Vec<TensorSlot> = Vec::with_capacity(self.total_tensors);
        to_pin.push(self.token_embd.clone());
        if self.output.index != self.token_embd.index {
            to_pin.push(self.output.clone());
        }
        to_pin.push(self.output_norm.clone());

        for layer in &self.layers {
            to_pin.push(layer.attn_norm.clone());
            to_pin.push(layer.ffn_norm.clone());
            if let Some(qn) = &layer.q_norm {
                to_pin.push(qn.clone());
            }
            if let Some(kn) = &layer.k_norm {
                to_pin.push(kn.clone());
            }
            if matches!(
                self.plan.mode,
                PlacementMode::FullRam | PlacementMode::HybridMoeCache
            ) {
                match &layer.qkv {
                    QkvWeights::Fused { qkv } => to_pin.push(qkv.clone()),
                    QkvWeights::Split { q, k, v, .. } => {
                        to_pin.push(q.clone());
                        to_pin.push(k.clone());
                        to_pin.push(v.clone());
                    }
                }
                to_pin.push(layer.attn_output.clone());
            }
            match &layer.ffn {
                FfnWeights::DenseFused { gate_up, down } => {
                    if self.plan.mode == PlacementMode::FullRam {
                        to_pin.push(gate_up.clone());
                        to_pin.push(down.clone());
                    }
                }
                FfnWeights::DenseSplit { gate, up, down } => {
                    if self.plan.mode == PlacementMode::FullRam {
                        to_pin.push(gate.clone());
                        to_pin.push(up.clone());
                        to_pin.push(down.clone());
                    }
                }
                FfnWeights::Moe {
                    router,
                    shared_gate,
                    shared_up,
                    shared_down,
                    ..
                } => {
                    to_pin.push(router.clone());
                    if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                        to_pin.push(sg.clone());
                        to_pin.push(su.clone());
                        to_pin.push(sd.clone());
                    }
                }
            }
        }

        let total_to_pin = to_pin.len();
        let mut pinned_count = 0usize;
        for slot in &to_pin {
            if self
                .weights
                .cache
                .pin(
                    WeightKey::tensor(slot.index),
                    slot.region,
                    self.weights.source.as_ref(),
                )
                .is_ok()
            {
                pinned_count += 1;
                if let Ok(arc) = self.weights.cache.get_or_load(
                    WeightKey::tensor(slot.index),
                    slot.region,
                    self.weights.source.as_ref(),
                ) && let Some(entry) = self.weights.pinned_slots.get_mut(slot.index)
                {
                    *entry = Some(arc);
                }
            }
            on_progress(LoadProgress {
                pinned_tensors: pinned_count,
                total_tensors_to_pin: total_to_pin,
                pinned_bytes: self.weights.cache.stats().pinned_bytes,
            });
        }
        self.pinned_tensors = pinned_count;

        // Pre-decode small 1D norm vectors to f32 once at startup.
        self.preload_norm(&self.output_norm.clone())?;
        for l in 0..self.layers.len() {
            let an = self.layers[l].attn_norm.clone();
            let fn_ = self.layers[l].ffn_norm.clone();
            self.preload_norm(&an)?;
            self.preload_norm(&fn_)?;
        }

        Ok(())
    }

    fn preload_norm(&mut self, slot: &TensorSlot) -> Result<(), EngineError> {
        if self.norm_f32_cache.contains_key(&slot.index) {
            return Ok(());
        }
        let mut out = vec![0.0f32; slot.cols];
        {
            let raw = self.weights.load_bytes(slot)?;
            dequantize_row(slot.ggml_type, &raw, &mut out)?;
        }
        self.norm_f32_cache.insert(slot.index, out);
        Ok(())
    }

    /// Runs one forward pass for `token_id` at `pos`, updating KV caches and returning logits.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<&[f32], EngineError> {
        let tid = token_id as usize;
        if tid >= self.config.vocab_size {
            return Err(EngineError::TokenOutOfRange(
                token_id,
                self.config.vocab_size,
            ));
        }
        let embd = self.config.embedding_length;
        let embd_bytes = self.weights.load_bytes(&self.token_embd)?;
        let row_bytes = self
            .token_embd
            .ggml_type
            .byte_size(embd as u64)
            .ok_or_else(|| {
                EngineError::InvalidConfig(format!(
                    "unsupported embedding quant type {}",
                    self.token_embd.ggml_type
                ))
            })? as usize;
        let row_slice = &embd_bytes[tid * row_bytes..(tid + 1) * row_bytes];
        dequantize_row(self.token_embd.ggml_type, row_slice, &mut self.scratch.x)?;

        let q_dim = self.config.head_count * self.config.head_dim;
        let kv_dim = self.config.head_count_kv * self.config.head_dim;
        let eps = self.config.rms_norm_eps;
        let simd = self.hw.simd;
        let threads = self.threads;

        let prof_on = profile_enabled();
        let mut prof = StepProf::default();

        for l in 0..self.config.block_count {
            let t0 = if prof_on { Some(Instant::now()) } else { None };
            let attn_norm_w = &self.norm_f32_cache[&self.layers[l].attn_norm.index];
            rmsnorm(
                &mut self.scratch.xb[..embd],
                &self.scratch.x,
                attn_norm_w,
                eps,
            )?;
            if let Some(t) = t0 {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            match &self.layers[l].qkv {
                QkvWeights::Fused { qkv } => {
                    let tl = if prof_on { Some(Instant::now()) } else { None };
                    let w = self.weights.load_bytes(qkv)?;
                    if let Some(t) = tl {
                        prof.load_us += t.elapsed().as_micros() as u64;
                    }
                    let tm = if prof_on { Some(Instant::now()) } else { None };
                    mat_vec_mul(
                        qkv.ggml_type,
                        &w,
                        qkv.rows,
                        qkv.cols,
                        &self.scratch.xb[..embd],
                        &mut self.fused_qkv_buf[..qkv.rows],
                        threads,
                        simd,
                    )?;
                    if let Some(t) = tm {
                        prof.qkv_us += t.elapsed().as_micros() as u64;
                    }
                    self.scratch.q.copy_from_slice(&self.fused_qkv_buf[..q_dim]);
                    self.scratch
                        .k
                        .copy_from_slice(&self.fused_qkv_buf[q_dim..q_dim + kv_dim]);
                    self.scratch
                        .v
                        .copy_from_slice(&self.fused_qkv_buf[q_dim + kv_dim..q_dim + 2 * kv_dim]);
                }
                QkvWeights::Split {
                    q,
                    k,
                    v,
                    q_bias,
                    k_bias,
                    v_bias,
                } => {
                    let wq = self.weights.load_bytes(q)?;
                    mat_vec_mul(
                        q.ggml_type,
                        &wq,
                        q.rows,
                        q.cols,
                        &self.scratch.xb[..embd],
                        &mut self.scratch.q,
                        threads,
                        simd,
                    )?;
                    let wk = self.weights.load_bytes(k)?;
                    mat_vec_mul(
                        k.ggml_type,
                        &wk,
                        k.rows,
                        k.cols,
                        &self.scratch.xb[..embd],
                        &mut self.scratch.k,
                        threads,
                        simd,
                    )?;
                    let wv = self.weights.load_bytes(v)?;
                    mat_vec_mul(
                        v.ggml_type,
                        &wv,
                        v.rows,
                        v.cols,
                        &self.scratch.xb[..embd],
                        &mut self.scratch.v,
                        threads,
                        simd,
                    )?;
                    if let Some(b) = q_bias {
                        let raw_b = self.weights.load_bytes(b)?;
                        let mut b_f32 = vec![0.0f32; b.cols];
                        dequantize_row(b.ggml_type, &raw_b, &mut b_f32)?;
                        for (dst, &bv) in self.scratch.q.iter_mut().zip(b_f32.iter()) {
                            *dst += bv;
                        }
                    }
                    if let Some(b) = k_bias {
                        let raw_b = self.weights.load_bytes(b)?;
                        let mut b_f32 = vec![0.0f32; b.cols];
                        dequantize_row(b.ggml_type, &raw_b, &mut b_f32)?;
                        for (dst, &bv) in self.scratch.k.iter_mut().zip(b_f32.iter()) {
                            *dst += bv;
                        }
                    }
                    if let Some(b) = v_bias {
                        let raw_b = self.weights.load_bytes(b)?;
                        let mut b_f32 = vec![0.0f32; b.cols];
                        dequantize_row(b.ggml_type, &raw_b, &mut b_f32)?;
                        for (dst, &bv) in self.scratch.v.iter_mut().zip(b_f32.iter()) {
                            *dst += bv;
                        }
                    }
                }
            }

            // Apply RoPE across Q and K heads (supports partial rope_dim, LongRoPE factors, attn_factor).
            let tr = if prof_on { Some(Instant::now()) } else { None };
            apply_partial_rope(
                &mut self.scratch.q,
                self.config.head_count,
                self.config.head_dim,
                self.config.rope_dim,
                pos,
                self.config.rope_freq_base,
                self.config.rope_freq_scale,
                self.config.rope_attn_factor,
                self.rope_factors.as_deref(),
                self.config.neox_rope,
            )?;
            apply_partial_rope(
                &mut self.scratch.k,
                self.config.head_count_kv,
                self.config.head_dim,
                self.config.rope_dim,
                pos,
                self.config.rope_freq_base,
                self.config.rope_freq_scale,
                self.config.rope_attn_factor,
                self.rope_factors.as_deref(),
                self.config.neox_rope,
            )?;

            // Store K and V into layer KV cache
            let k_off = pos * kv_dim;
            self.k_cache[l][k_off..k_off + kv_dim].copy_from_slice(&self.scratch.k);
            self.v_cache[l][k_off..k_off + kv_dim].copy_from_slice(&self.scratch.v);
            if let Some(t) = tr {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            // Attention
            let ta = if prof_on { Some(Instant::now()) } else { None };
            attention_gqa(
                &mut self.scratch.xb[..q_dim],
                &self.scratch.q,
                &self.k_cache[l],
                &self.v_cache[l],
                &mut self.scratch.att,
                pos,
                self.config.head_count,
                self.config.head_count_kv,
                self.config.head_dim,
            )?;
            if let Some(t) = ta {
                prof.attn_us += t.elapsed().as_micros() as u64;
            }

            let tl = if prof_on { Some(Instant::now()) } else { None };
            let wo_slot = &self.layers[l].attn_output;
            let wo = self.weights.load_bytes(wo_slot)?;
            if let Some(t) = tl {
                prof.load_us += t.elapsed().as_micros() as u64;
            }
            let tw = if prof_on { Some(Instant::now()) } else { None };
            mat_vec_mul(
                wo_slot.ggml_type,
                &wo,
                wo_slot.rows,
                wo_slot.cols,
                &self.scratch.xb[..q_dim],
                &mut self.scratch.xb2,
                threads,
                simd,
            )?;
            if let Some(t) = tw {
                prof.wo_us += t.elapsed().as_micros() as u64;
            }
            for i in 0..embd {
                self.scratch.x[i] += self.scratch.xb2[i];
            }

            // FFN block
            let tn = if prof_on { Some(Instant::now()) } else { None };
            let ffn_norm_w = &self.norm_f32_cache[&self.layers[l].ffn_norm.index];
            rmsnorm(
                &mut self.scratch.xb[..embd],
                &self.scratch.x,
                ffn_norm_w,
                eps,
            )?;
            if let Some(t) = tn {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            match &self.layers[l].ffn {
                FfnWeights::DenseFused { gate_up, down } => {
                    let ffn_dim = down.cols;
                    let tl = if prof_on { Some(Instant::now()) } else { None };
                    let w_gu = self.weights.load_bytes(gate_up)?;
                    if let Some(t) = tl {
                        prof.load_us += t.elapsed().as_micros() as u64;
                    }
                    let tu = if prof_on { Some(Instant::now()) } else { None };
                    mat_vec_mul(
                        gate_up.ggml_type,
                        &w_gu,
                        gate_up.rows,
                        gate_up.cols,
                        &self.scratch.xb[..embd],
                        &mut self.fused_ffn_buf[..gate_up.rows],
                        threads,
                        simd,
                    )?;
                    if let Some(t) = tu {
                        prof.ffn_up_us += t.elapsed().as_micros() as u64;
                    }
                    let ts = if prof_on { Some(Instant::now()) } else { None };
                    self.scratch.hb[..ffn_dim].copy_from_slice(&self.fused_ffn_buf[..ffn_dim]);
                    self.scratch.hb2[..ffn_dim]
                        .copy_from_slice(&self.fused_ffn_buf[ffn_dim..2 * ffn_dim]);
                    swiglu_inplace(
                        &mut self.scratch.hb[..ffn_dim],
                        &self.scratch.hb2[..ffn_dim],
                    )?;
                    if let Some(t) = ts {
                        prof.swiglu_us += t.elapsed().as_micros() as u64;
                    }

                    let tl2 = if prof_on { Some(Instant::now()) } else { None };
                    let w_down = self.weights.load_bytes(down)?;
                    if let Some(t) = tl2 {
                        prof.load_us += t.elapsed().as_micros() as u64;
                    }
                    let td = if prof_on { Some(Instant::now()) } else { None };
                    mat_vec_mul(
                        down.ggml_type,
                        &w_down,
                        down.rows,
                        down.cols,
                        &self.scratch.hb[..ffn_dim],
                        &mut self.scratch.xb2,
                        threads,
                        simd,
                    )?;
                    if let Some(t) = td {
                        prof.ffn_down_us += t.elapsed().as_micros() as u64;
                    }
                    for i in 0..embd {
                        self.scratch.x[i] += self.scratch.xb2[i];
                    }
                }
                FfnWeights::DenseSplit { gate, up, down } => {
                    let ffn_dim = down.cols;
                    let w_g = self.weights.load_bytes(gate)?;
                    mat_vec_mul(
                        gate.ggml_type,
                        &w_g,
                        gate.rows,
                        gate.cols,
                        &self.scratch.xb[..embd],
                        &mut self.scratch.hb[..ffn_dim],
                        threads,
                        simd,
                    )?;
                    let w_u = self.weights.load_bytes(up)?;
                    mat_vec_mul(
                        up.ggml_type,
                        &w_u,
                        up.rows,
                        up.cols,
                        &self.scratch.xb[..embd],
                        &mut self.scratch.hb2[..ffn_dim],
                        threads,
                        simd,
                    )?;
                    swiglu_inplace(
                        &mut self.scratch.hb[..ffn_dim],
                        &self.scratch.hb2[..ffn_dim],
                    )?;

                    let w_down = self.weights.load_bytes(down)?;
                    mat_vec_mul(
                        down.ggml_type,
                        &w_down,
                        down.rows,
                        down.cols,
                        &self.scratch.hb[..ffn_dim],
                        &mut self.scratch.xb2,
                        threads,
                        simd,
                    )?;
                    for i in 0..embd {
                        self.scratch.x[i] += self.scratch.xb2[i];
                    }
                }
                FfnWeights::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_gate,
                    shared_up,
                    shared_down,
                } => {
                    let w_r = self.weights.load_bytes(router)?;
                    mat_vec_mul(
                        router.ggml_type,
                        &w_r,
                        router.rows,
                        router.cols,
                        &self.scratch.xb[..embd],
                        &mut self.scratch.moe_logits,
                        threads,
                        simd,
                    )?;
                    let selected = top_k_softmax_routing(
                        &mut self.scratch.moe_logits,
                        self.config.expert_used_count.max(1),
                    );
                    self.scratch.expert_accum.fill(0.0);

                    let n_exps = self.config.expert_count.max(1);
                    let exp_ffn = down_exps.cols;
                    for (exp_id, weight) in selected {
                        let wg = self.weights.load_expert_bytes(gate_exps, exp_id, n_exps)?;
                        let wu = self.weights.load_expert_bytes(up_exps, exp_id, n_exps)?;
                        let wd = self.weights.load_expert_bytes(down_exps, exp_id, n_exps)?;

                        mat_vec_mul(
                            gate_exps.ggml_type,
                            &wg,
                            exp_ffn,
                            embd,
                            &self.scratch.xb[..embd],
                            &mut self.scratch.hb[..exp_ffn],
                            threads,
                            simd,
                        )?;
                        mat_vec_mul(
                            up_exps.ggml_type,
                            &wu,
                            exp_ffn,
                            embd,
                            &self.scratch.xb[..embd],
                            &mut self.scratch.hb2[..exp_ffn],
                            threads,
                            simd,
                        )?;
                        swiglu_inplace(
                            &mut self.scratch.hb[..exp_ffn],
                            &self.scratch.hb2[..exp_ffn],
                        )?;
                        mat_vec_mul(
                            down_exps.ggml_type,
                            &wd,
                            embd,
                            exp_ffn,
                            &self.scratch.hb[..exp_ffn],
                            &mut self.scratch.xb2,
                            threads,
                            simd,
                        )?;
                        for i in 0..embd {
                            self.scratch.expert_accum[i] += weight * self.scratch.xb2[i];
                        }
                    }

                    if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                        let sh_dim = sd.cols;
                        let wsg = self.weights.load_bytes(sg)?;
                        mat_vec_mul(
                            sg.ggml_type,
                            &wsg,
                            sg.rows,
                            sg.cols,
                            &self.scratch.xb[..embd],
                            &mut self.scratch.hb[..sh_dim],
                            threads,
                            simd,
                        )?;
                        let wsu = self.weights.load_bytes(su)?;
                        mat_vec_mul(
                            su.ggml_type,
                            &wsu,
                            su.rows,
                            su.cols,
                            &self.scratch.xb[..embd],
                            &mut self.scratch.hb2[..sh_dim],
                            threads,
                            simd,
                        )?;
                        swiglu_inplace(
                            &mut self.scratch.hb[..sh_dim],
                            &self.scratch.hb2[..sh_dim],
                        )?;
                        let wsd = self.weights.load_bytes(sd)?;
                        mat_vec_mul(
                            sd.ggml_type,
                            &wsd,
                            sd.rows,
                            sd.cols,
                            &self.scratch.hb[..sh_dim],
                            &mut self.scratch.xb2,
                            threads,
                            simd,
                        )?;
                        for i in 0..embd {
                            self.scratch.expert_accum[i] += self.scratch.xb2[i];
                        }
                    }

                    for i in 0..embd {
                        self.scratch.x[i] += self.scratch.expert_accum[i];
                    }
                }
            }
        }

        let to = if prof_on { Some(Instant::now()) } else { None };
        let out_norm_w = &self.norm_f32_cache[&self.output_norm.index];
        rmsnorm(
            &mut self.scratch.xb[..embd],
            &self.scratch.x,
            out_norm_w,
            eps,
        )?;

        let out_w = self.weights.load_bytes(&self.output)?;
        mat_vec_mul(
            self.output.ggml_type,
            &out_w,
            self.output.rows,
            self.output.cols,
            &self.scratch.xb[..embd],
            &mut self.scratch.logits,
            threads,
            simd,
        )?;
        if let Some(t) = to {
            prof.out_us += t.elapsed().as_micros() as u64;
            prof.print("decode", 1);
        }

        Ok(&self.scratch.logits)
    }

    /// Runs a batched forward pass for `tokens` at positions `start_pos .. start_pos + tokens.len()`,
    /// returning `[tokens.len() * vocab_size]` logits.
    pub fn forward_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<&[f32], EngineError> {
        self.forward_batch_impl(tokens, start_pos, false, true, None)?;
        Ok(&self.batch.logits[..tokens.len() * self.config.vocab_size])
    }

    fn forward_batch_impl(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        last_token_logits_only: bool,
        compute_logits: bool,
        tree_mask: Option<(&[usize], &[&[usize]])>,
    ) -> Result<(), EngineError> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(());
        }
        let vocab = self.config.vocab_size;
        if batch == 1 {
            self.forward_token(tokens[0], start_pos)?;
            if compute_logits {
                self.batch.logits.resize(vocab, 0.0);
                self.batch.logits[..vocab].copy_from_slice(&self.scratch.logits[..vocab]);
            }
            return Ok(());
        }

        let embd = self.config.embedding_length;
        let q_dim = self.config.head_count * self.config.head_dim;
        let kv_dim = self.config.head_count_kv * self.config.head_dim;
        let ffn_len = self.config.feed_forward_length;
        let eps = self.config.rms_norm_eps;
        let simd = self.hw.simd;
        let threads = self.threads;

        self.batch
            .ensure(batch, embd, q_dim, kv_dim, ffn_len, vocab);

        let embd_bytes = self.weights.load_bytes(&self.token_embd)?;
        let row_bytes = self
            .token_embd
            .ggml_type
            .byte_size(embd as u64)
            .ok_or_else(|| {
                EngineError::InvalidConfig(format!(
                    "unsupported embedding quant type {}",
                    self.token_embd.ggml_type
                ))
            })? as usize;

        for (b, &token_id) in tokens.iter().enumerate() {
            let tid = token_id as usize;
            if tid >= vocab {
                return Err(EngineError::TokenOutOfRange(token_id, vocab));
            }
            let row_slice = &embd_bytes[tid * row_bytes..(tid + 1) * row_bytes];
            dequantize_row(
                self.token_embd.ggml_type,
                row_slice,
                &mut self.batch.x[b * embd..(b + 1) * embd],
            )?;
        }

        let prof_on = profile_enabled();
        let mut prof = StepProf::default();

        for l in 0..self.config.block_count {
            let tn = if prof_on { Some(Instant::now()) } else { None };
            let attn_norm_w = &self.norm_f32_cache[&self.layers[l].attn_norm.index];
            rmsnorm_batch(
                &mut self.batch.xb,
                &self.batch.x,
                attn_norm_w,
                embd,
                batch,
                eps,
                threads,
            )?;
            if let Some(t) = tn {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            match &self.layers[l].qkv {
                QkvWeights::Fused { qkv } => {
                    let tl = if prof_on { Some(Instant::now()) } else { None };
                    let w = self.weights.load_bytes(qkv)?;
                    if let Some(t) = tl {
                        prof.load_us += t.elapsed().as_micros() as u64;
                    }
                    let fused_rows = qkv.rows;
                    let tm = if prof_on { Some(Instant::now()) } else { None };
                    mat_mat_mul(
                        qkv.ggml_type,
                        &w,
                        fused_rows,
                        qkv.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.qkv_fused[..batch * fused_rows],
                        batch,
                        threads,
                        simd,
                    )?;
                    if let Some(t) = tm {
                        prof.qkv_us += t.elapsed().as_micros() as u64;
                    }
                    for b in 0..batch {
                        let src = &self.batch.qkv_fused[b * fused_rows..(b + 1) * fused_rows];
                        self.batch.q[b * q_dim..(b + 1) * q_dim].copy_from_slice(&src[..q_dim]);
                        self.batch.k[b * kv_dim..(b + 1) * kv_dim]
                            .copy_from_slice(&src[q_dim..q_dim + kv_dim]);
                        self.batch.v[b * kv_dim..(b + 1) * kv_dim]
                            .copy_from_slice(&src[q_dim + kv_dim..q_dim + 2 * kv_dim]);
                    }
                }
                QkvWeights::Split {
                    q,
                    k,
                    v,
                    q_bias,
                    k_bias,
                    v_bias,
                } => {
                    let wq = self.weights.load_bytes(q)?;
                    mat_mat_mul(
                        q.ggml_type,
                        &wq,
                        q.rows,
                        q.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.q[..batch * q_dim],
                        batch,
                        threads,
                        simd,
                    )?;
                    let wk = self.weights.load_bytes(k)?;
                    mat_mat_mul(
                        k.ggml_type,
                        &wk,
                        k.rows,
                        k.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.k[..batch * kv_dim],
                        batch,
                        threads,
                        simd,
                    )?;
                    let wv = self.weights.load_bytes(v)?;
                    mat_mat_mul(
                        v.ggml_type,
                        &wv,
                        v.rows,
                        v.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.v[..batch * kv_dim],
                        batch,
                        threads,
                        simd,
                    )?;
                    if let Some(bias) = q_bias {
                        let raw_b = self.weights.load_bytes(bias)?;
                        let mut b_f32 = vec![0.0f32; bias.cols];
                        dequantize_row(bias.ggml_type, &raw_b, &mut b_f32)?;
                        for b in 0..batch {
                            for (dst, &bv) in self.batch.q[b * q_dim..(b + 1) * q_dim]
                                .iter_mut()
                                .zip(b_f32.iter())
                            {
                                *dst += bv;
                            }
                        }
                    }
                    if let Some(bias) = k_bias {
                        let raw_b = self.weights.load_bytes(bias)?;
                        let mut b_f32 = vec![0.0f32; bias.cols];
                        dequantize_row(bias.ggml_type, &raw_b, &mut b_f32)?;
                        for b in 0..batch {
                            for (dst, &bv) in self.batch.k[b * kv_dim..(b + 1) * kv_dim]
                                .iter_mut()
                                .zip(b_f32.iter())
                            {
                                *dst += bv;
                            }
                        }
                    }
                    if let Some(bias) = v_bias {
                        let raw_b = self.weights.load_bytes(bias)?;
                        let mut b_f32 = vec![0.0f32; bias.cols];
                        dequantize_row(bias.ggml_type, &raw_b, &mut b_f32)?;
                        for b in 0..batch {
                            for (dst, &bv) in self.batch.v[b * kv_dim..(b + 1) * kv_dim]
                                .iter_mut()
                                .zip(b_f32.iter())
                            {
                                *dst += bv;
                            }
                        }
                    }
                }
            }

            let tr = if prof_on { Some(Instant::now()) } else { None };
            for b in 0..batch {
                let rope_pos = if let Some((pos_offs, _)) = tree_mask {
                    start_pos + pos_offs[b]
                } else {
                    start_pos + b
                };
                apply_partial_rope(
                    &mut self.batch.q[b * q_dim..(b + 1) * q_dim],
                    self.config.head_count,
                    self.config.head_dim,
                    self.config.rope_dim,
                    rope_pos,
                    self.config.rope_freq_base,
                    self.config.rope_freq_scale,
                    self.config.rope_attn_factor,
                    self.rope_factors.as_deref(),
                    self.config.neox_rope,
                )?;
                apply_partial_rope(
                    &mut self.batch.k[b * kv_dim..(b + 1) * kv_dim],
                    self.config.head_count_kv,
                    self.config.head_dim,
                    self.config.rope_dim,
                    rope_pos,
                    self.config.rope_freq_base,
                    self.config.rope_freq_scale,
                    self.config.rope_attn_factor,
                    self.rope_factors.as_deref(),
                    self.config.neox_rope,
                )?;
                let k_off = (start_pos + b) * kv_dim;
                self.k_cache[l][k_off..k_off + kv_dim]
                    .copy_from_slice(&self.batch.k[b * kv_dim..(b + 1) * kv_dim]);
                self.v_cache[l][k_off..k_off + kv_dim]
                    .copy_from_slice(&self.batch.v[b * kv_dim..(b + 1) * kv_dim]);
            }
            if let Some(t) = tr {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            let ta = if prof_on { Some(Instant::now()) } else { None };
            if let Some((_, branch_parents)) = tree_mask {
                attention_gqa_batch_masked(
                    &mut self.batch.att_out,
                    &self.batch.q,
                    &self.k_cache[l],
                    &self.v_cache[l],
                    start_pos,
                    branch_parents,
                    self.config.head_count,
                    self.config.head_count_kv,
                    self.config.head_dim,
                    threads,
                )?;
            } else {
                attention_gqa_batch(
                    &mut self.batch.att_out,
                    &self.batch.q,
                    &self.k_cache[l],
                    &self.v_cache[l],
                    start_pos,
                    batch,
                    self.config.head_count,
                    self.config.head_count_kv,
                    self.config.head_dim,
                    threads,
                )?;
            }
            if let Some(t) = ta {
                prof.attn_us += t.elapsed().as_micros() as u64;
            }

            let tl = if prof_on { Some(Instant::now()) } else { None };
            let wo_slot = &self.layers[l].attn_output;
            let wo = self.weights.load_bytes(wo_slot)?;
            if let Some(t) = tl {
                prof.load_us += t.elapsed().as_micros() as u64;
            }
            let tw = if prof_on { Some(Instant::now()) } else { None };
            mat_mat_mul(
                wo_slot.ggml_type,
                &wo,
                wo_slot.rows,
                wo_slot.cols,
                &self.batch.att_out[..batch * q_dim],
                &mut self.batch.xb2[..batch * embd],
                batch,
                threads,
                simd,
            )?;
            if let Some(t) = tw {
                prof.wo_us += t.elapsed().as_micros() as u64;
            }
            add_inplace(
                &mut self.batch.x[..batch * embd],
                &self.batch.xb2[..batch * embd],
            );

            let tn = if prof_on { Some(Instant::now()) } else { None };
            let ffn_norm_w = &self.norm_f32_cache[&self.layers[l].ffn_norm.index];
            rmsnorm_batch(
                &mut self.batch.xb,
                &self.batch.x,
                ffn_norm_w,
                embd,
                batch,
                eps,
                threads,
            )?;
            if let Some(t) = tn {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            match &self.layers[l].ffn {
                FfnWeights::DenseFused { gate_up, down } => {
                    let ffn_dim = down.cols;
                    let tl = if prof_on { Some(Instant::now()) } else { None };
                    let w_gu = self.weights.load_bytes(gate_up)?;
                    if let Some(t) = tl {
                        prof.load_us += t.elapsed().as_micros() as u64;
                    }
                    let gu_rows = gate_up.rows;
                    let tu = if prof_on { Some(Instant::now()) } else { None };
                    mat_mat_mul(
                        gate_up.ggml_type,
                        &w_gu,
                        gu_rows,
                        gate_up.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.ffn_fused[..batch * gu_rows],
                        batch,
                        threads,
                        simd,
                    )?;
                    if let Some(t) = tu {
                        prof.ffn_up_us += t.elapsed().as_micros() as u64;
                    }
                    let ts = if prof_on { Some(Instant::now()) } else { None };
                    swiglu_batch_fused(
                        &mut self.batch.hb,
                        &self.batch.ffn_fused,
                        ffn_dim,
                        batch,
                        threads,
                    )?;
                    if let Some(t) = ts {
                        prof.swiglu_us += t.elapsed().as_micros() as u64;
                    }
                    let tl2 = if prof_on { Some(Instant::now()) } else { None };
                    let w_down = self.weights.load_bytes(down)?;
                    if let Some(t) = tl2 {
                        prof.load_us += t.elapsed().as_micros() as u64;
                    }
                    let td = if prof_on { Some(Instant::now()) } else { None };
                    mat_mat_mul(
                        down.ggml_type,
                        &w_down,
                        down.rows,
                        down.cols,
                        &self.batch.hb[..batch * ffn_dim],
                        &mut self.batch.xb2[..batch * embd],
                        batch,
                        threads,
                        simd,
                    )?;
                    if let Some(t) = td {
                        prof.ffn_down_us += t.elapsed().as_micros() as u64;
                    }
                    add_inplace(
                        &mut self.batch.x[..batch * embd],
                        &self.batch.xb2[..batch * embd],
                    );
                }
                FfnWeights::DenseSplit { gate, up, down } => {
                    let ffn_dim = down.cols;
                    let w_g = self.weights.load_bytes(gate)?;
                    mat_mat_mul(
                        gate.ggml_type,
                        &w_g,
                        gate.rows,
                        gate.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.hb[..batch * ffn_dim],
                        batch,
                        threads,
                        simd,
                    )?;
                    let w_u = self.weights.load_bytes(up)?;
                    mat_mat_mul(
                        up.ggml_type,
                        &w_u,
                        up.rows,
                        up.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.hb2[..batch * ffn_dim],
                        batch,
                        threads,
                        simd,
                    )?;
                    for b in 0..batch {
                        swiglu_inplace(
                            &mut self.batch.hb[b * ffn_dim..(b + 1) * ffn_dim],
                            &self.batch.hb2[b * ffn_dim..(b + 1) * ffn_dim],
                        )?;
                    }
                    let w_down = self.weights.load_bytes(down)?;
                    mat_mat_mul(
                        down.ggml_type,
                        &w_down,
                        down.rows,
                        down.cols,
                        &self.batch.hb[..batch * ffn_dim],
                        &mut self.batch.xb2[..batch * embd],
                        batch,
                        threads,
                        simd,
                    )?;
                    for i in 0..(batch * embd) {
                        self.batch.x[i] += self.batch.xb2[i];
                    }
                }
                FfnWeights::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_gate,
                    shared_up,
                    shared_down,
                } => {
                    let w_r = self.weights.load_bytes(router)?;
                    let n_exps = self.config.expert_count.max(1);
                    let exp_ffn = down_exps.cols;
                    let mut router_logits = vec![0.0f32; batch * router.rows];
                    mat_mat_mul(
                        router.ggml_type,
                        &w_r,
                        router.rows,
                        router.cols,
                        &self.batch.xb[..batch * embd],
                        &mut router_logits,
                        batch,
                        threads,
                        simd,
                    )?;

                    for b in 0..batch {
                        let rl = &mut router_logits[b * router.rows..(b + 1) * router.rows];
                        let selected =
                            top_k_softmax_routing(rl, self.config.expert_used_count.max(1));
                        self.scratch.expert_accum.fill(0.0);
                        let xb_b = &self.batch.xb[b * embd..(b + 1) * embd];

                        for (exp_id, weight) in selected {
                            let wg = self.weights.load_expert_bytes(gate_exps, exp_id, n_exps)?;
                            let wu = self.weights.load_expert_bytes(up_exps, exp_id, n_exps)?;
                            let wd = self.weights.load_expert_bytes(down_exps, exp_id, n_exps)?;
                            mat_vec_mul(
                                gate_exps.ggml_type,
                                &wg,
                                exp_ffn,
                                embd,
                                xb_b,
                                &mut self.scratch.hb[..exp_ffn],
                                threads,
                                simd,
                            )?;
                            mat_vec_mul(
                                up_exps.ggml_type,
                                &wu,
                                exp_ffn,
                                embd,
                                xb_b,
                                &mut self.scratch.hb2[..exp_ffn],
                                threads,
                                simd,
                            )?;
                            swiglu_inplace(
                                &mut self.scratch.hb[..exp_ffn],
                                &self.scratch.hb2[..exp_ffn],
                            )?;
                            mat_vec_mul(
                                down_exps.ggml_type,
                                &wd,
                                embd,
                                exp_ffn,
                                &self.scratch.hb[..exp_ffn],
                                &mut self.scratch.xb2,
                                threads,
                                simd,
                            )?;
                            for i in 0..embd {
                                self.scratch.expert_accum[i] += weight * self.scratch.xb2[i];
                            }
                        }

                        for i in 0..embd {
                            self.batch.x[b * embd + i] += self.scratch.expert_accum[i];
                        }
                    }

                    if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                        let sh_dim = sd.cols;
                        let wsg = self.weights.load_bytes(sg)?;
                        mat_mat_mul(
                            sg.ggml_type,
                            &wsg,
                            sg.rows,
                            sg.cols,
                            &self.batch.xb[..batch * embd],
                            &mut self.batch.hb[..batch * sh_dim],
                            batch,
                            threads,
                            simd,
                        )?;
                        let wsu = self.weights.load_bytes(su)?;
                        mat_mat_mul(
                            su.ggml_type,
                            &wsu,
                            su.rows,
                            su.cols,
                            &self.batch.xb[..batch * embd],
                            &mut self.batch.hb2[..batch * sh_dim],
                            batch,
                            threads,
                            simd,
                        )?;
                        for b in 0..batch {
                            swiglu_inplace(
                                &mut self.batch.hb[b * sh_dim..(b + 1) * sh_dim],
                                &self.batch.hb2[b * sh_dim..(b + 1) * sh_dim],
                            )?;
                        }
                        let wsd = self.weights.load_bytes(sd)?;
                        mat_mat_mul(
                            sd.ggml_type,
                            &wsd,
                            sd.rows,
                            sd.cols,
                            &self.batch.hb[..batch * sh_dim],
                            &mut self.batch.xb2[..batch * embd],
                            batch,
                            threads,
                            simd,
                        )?;
                        for i in 0..(batch * embd) {
                            self.batch.x[i] += self.batch.xb2[i];
                        }
                    }
                }
            }
        }

        if !compute_logits {
            if prof_on {
                prof.print("prefill_nologits", batch);
            }
            return Ok(());
        }

        let to = if prof_on { Some(Instant::now()) } else { None };
        let out_norm_w = &self.norm_f32_cache[&self.output_norm.index];
        if last_token_logits_only {
            let last_b = batch - 1;
            rmsnorm(
                &mut self.scratch.xb[..embd],
                &self.batch.x[last_b * embd..(last_b + 1) * embd],
                out_norm_w,
                eps,
            )?;
            let out_w = self.weights.load_bytes(&self.output)?;
            mat_vec_mul(
                self.output.ggml_type,
                &out_w,
                self.output.rows,
                self.output.cols,
                &self.scratch.xb[..embd],
                &mut self.scratch.logits,
                threads,
                simd,
            )?;
            if let Some(t) = to {
                prof.out_us += t.elapsed().as_micros() as u64;
                prof.print("prefill", batch);
            }
            return Ok(());
        }

        for b in 0..batch {
            rmsnorm(
                &mut self.batch.xb[b * embd..(b + 1) * embd],
                &self.batch.x[b * embd..(b + 1) * embd],
                out_norm_w,
                eps,
            )?;
        }

        let out_w = self.weights.load_bytes(&self.output)?;
        mat_mat_mul(
            self.output.ggml_type,
            &out_w,
            self.output.rows,
            self.output.cols,
            &self.batch.xb[..batch * embd],
            &mut self.batch.logits[..batch * vocab],
            batch,
            threads,
            simd,
        )?;

        Ok(())
    }

    /// Generates up to `max_tokens` from `prompt`, preserving KV cache and history across turns.
    pub fn generate<F>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        on_chunk: F,
    ) -> Result<GenerationStats, EngineError>
    where
        F: FnMut(&str),
    {
        self.generate_with_draft(prompt, max_tokens, sampler_cfg, None, on_chunk)
    }

    /// Generates up to `max_tokens` from `prompt`, using either an optional external
    /// draft model (`--draft`) or the built-in zero-model n-gram drafter for lossless
    /// speculative decoding.
    pub fn generate_with_draft<F>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        mut draft_engine: Option<&mut Engine>,
        mut on_chunk: F,
    ) -> Result<GenerationStats, EngineError>
    where
        F: FnMut(&str),
    {
        let add_bos = self.kv_pos == 0 && self.tokenizer.add_bos_token;
        let prompt_tokens = self.tokenizer.encode(prompt, add_bos);
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidConfig("empty prompt".into()));
        }

        let max_ctx = self.plan.working_context_tokens as usize;
        if self.kv_pos >= max_ctx {
            return Err(EngineError::InvalidConfig(format!(
                "context window full ({max_ctx} tokens)"
            )));
        }

        let turn_start = Instant::now();
        let bytes_before = self.weights.source.bytes_read();
        let eval_start = Instant::now();
        let mut pos = self.kv_pos;
        let mut eval_buf = Vec::new();
        let prefill_tokens: &[u32] = if let Some(eos) = self.pending_eos.take() {
            eval_buf.reserve(1 + prompt_tokens.len());
            eval_buf.push(eos);
            eval_buf.extend_from_slice(&prompt_tokens);
            let max_eval = eval_buf.len().min(max_ctx.saturating_sub(pos));
            &eval_buf[..max_eval]
        } else {
            let max_eval = prompt_tokens.len().min(max_ctx.saturating_sub(pos));
            &prompt_tokens[..max_eval]
        };
        const PREFILL_CHUNK: usize = 32;
        let vocab = self.config.vocab_size;

        let num_chunks = prefill_tokens.len().div_ceil(PREFILL_CHUNK);
        for (c_idx, chunk) in prefill_tokens.chunks(PREFILL_CHUNK).enumerate() {
            let is_last = c_idx + 1 == num_chunks;
            self.forward_batch_impl(chunk, pos, true, is_last, None)?;
            self.token_history.extend_from_slice(chunk);
            pos += chunk.len();
        }
        if let Some(draft) = draft_engine.as_deref_mut() {
            let mut d_pos = draft.kv_pos;
            let d_chunks = prefill_tokens.len().div_ceil(PREFILL_CHUNK);
            for (c_idx, chunk) in prefill_tokens.chunks(PREFILL_CHUNK).enumerate() {
                if d_pos + chunk.len() <= draft.plan.working_context_tokens as usize {
                    let is_last = c_idx + 1 == d_chunks;
                    draft.forward_batch_impl(chunk, d_pos, true, is_last, None)?;
                    draft.token_history.extend_from_slice(chunk);
                    d_pos += chunk.len();
                }
            }
            draft.kv_pos = d_pos;
        }
        let eval_count = prefill_tokens.len();
        let prompt_elapsed = eval_start.elapsed().as_secs_f64().max(1e-6);
        let prompt_eval_tok_per_sec = eval_count as f64 / prompt_elapsed;

        let mut sampler = Sampler::new(sampler_cfg);
        let mut generated_tokens = 0usize;
        const NGRAM_DRAFT_MAX: usize = 8;
        const MODEL_DRAFT_MAX: usize = 4;

        let mut next_tok = sampler.sample(&mut self.scratch.logits, &self.token_history);
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;

        while generated_tokens < max_tokens && pos < max_ctx {
            if self.tokenizer.is_stop_token(next_tok) {
                self.pending_eos = Some(next_tok);
                break;
            }
            if ttft_ms.is_none() {
                ttft_ms = Some(turn_start.elapsed().as_secs_f64() * 1000.0);
                decode_start = Some(Instant::now());
            }
            let piece = self.tokenizer.decode(&[next_tok]);
            if !piece.is_empty() {
                on_chunk(&piece);
            }
            self.token_history.push(next_tok);
            generated_tokens += 1;

            if generated_tokens >= max_tokens || pos >= max_ctx {
                break;
            }

            let remaining = (max_tokens - generated_tokens).min(max_ctx - pos - 1);
            let draft_tokens = if let Some(draft) = draft_engine.as_deref_mut() {
                let d_limit = MODEL_DRAFT_MAX.min(remaining);
                let mut drafted = Vec::with_capacity(d_limit);
                let mut d_pos = draft.kv_pos;
                let d_max_ctx = draft.plan.working_context_tokens as usize;
                let mut d_tok = next_tok;
                for _ in 0..d_limit {
                    if d_pos >= d_max_ctx || d_tok as usize >= draft.config.vocab_size {
                        break;
                    }
                    draft.forward_token(d_tok, d_pos)?;
                    draft.token_history.push(d_tok);
                    d_pos += 1;
                    let mut d_sampler = Sampler::new(SamplerConfig {
                        temperature: 0.0,
                        ..sampler_cfg
                    });
                    d_tok = d_sampler.sample(&mut draft.scratch.logits, &draft.token_history);
                    drafted.push(d_tok);
                    if draft.tokenizer.is_stop_token(d_tok) {
                        break;
                    }
                }
                draft.kv_pos = d_pos;
                drafted
            } else {
                let draft_limit = NGRAM_DRAFT_MAX.min(remaining);
                if draft_limit > 0 {
                    self.drafter.draft(&self.token_history, draft_limit)
                } else {
                    Vec::new()
                }
            };

            if draft_tokens.is_empty() {
                self.forward_token(next_tok, pos)?;
                pos += 1;
                next_tok = sampler.sample(&mut self.scratch.logits, &self.token_history);
                continue;
            }

            // Batched verification of [next_tok, draft_0, ..., draft_{k-1}] in a single weight pass.
            let mut verify_tokens = Vec::with_capacity(1 + draft_tokens.len());
            verify_tokens.push(next_tok);
            verify_tokens.extend_from_slice(&draft_tokens);
            self.forward_batch(&verify_tokens, pos)?;

            let mut accepted = 0usize;
            let mut hit_stop = false;
            let mut rejected_next = None;

            for (i, &dtok) in draft_tokens.iter().enumerate() {
                let off = i * vocab;
                self.scratch.logits[..vocab].copy_from_slice(&self.batch.logits[off..off + vocab]);
                if verify_deterministic_draft(
                    &mut self.scratch.logits[..vocab],
                    dtok,
                    sampler_cfg,
                    &mut sampler,
                    &self.token_history,
                ) {
                    accepted += 1;
                    if self.tokenizer.is_stop_token(dtok) {
                        self.token_history.push(dtok);
                        hit_stop = true;
                        break;
                    }
                    let piece = self.tokenizer.decode(&[dtok]);
                    if !piece.is_empty() {
                        on_chunk(&piece);
                    }
                    self.token_history.push(dtok);
                    generated_tokens += 1;
                } else {
                    // The repeat penalty is already applied by `verify_deterministic_draft`.
                    let corrected =
                        sampler.sample_without_penalty(&mut self.scratch.logits[..vocab]);
                    rejected_next = Some(corrected);
                    break;
                }
            }

            pos += 1 + accepted;
            if let Some(draft) = draft_engine.as_deref_mut() {
                // Roll back draft KV cache to match the accepted target prefix.
                let unaccepted = draft_tokens.len().saturating_sub(accepted);
                draft.kv_pos = draft.kv_pos.saturating_sub(unaccepted);
                let target_hist_len = self.token_history.len();
                if draft.token_history.len() > target_hist_len {
                    draft.token_history.truncate(target_hist_len);
                }
            }
            if hit_stop {
                break;
            }
            if let Some(tok) = rejected_next {
                next_tok = tok;
            } else {
                // All drafted tokens accepted; sample next from the final position's logits.
                let last_off = draft_tokens.len() * vocab;
                self.scratch.logits[..vocab]
                    .copy_from_slice(&self.batch.logits[last_off..last_off + vocab]);
                next_tok = sampler.sample(&mut self.scratch.logits, &self.token_history);
            }
        }
        self.kv_pos = pos;

        let total_ms = turn_start.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = ttft_ms.unwrap_or(total_ms);
        let decode_elapsed_ms = decode_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);

        let (eval_tok_per_sec, tpot_ms) = if generated_tokens > 1 && decode_elapsed_ms > 0.0 {
            let decode_tokens = (generated_tokens - 1) as f64;
            let secs = (decode_elapsed_ms / 1000.0).max(1e-6);
            (decode_tokens / secs, decode_elapsed_ms / decode_tokens)
        } else if generated_tokens == 1 {
            (1000.0 / ttft_ms.max(1e-3), ttft_ms)
        } else {
            (0.0, 0.0)
        };
        let throughput_tok_per_sec =
            (eval_count + generated_tokens) as f64 / (total_ms / 1000.0).max(1e-6);
        let source_bytes_read = self.weights.source.bytes_read();

        Ok(GenerationStats {
            prompt_tokens: eval_count,
            generated_tokens,
            ttft_ms,
            tpot_ms,
            prompt_eval_ms: prompt_elapsed * 1000.0,
            eval_ms: decode_elapsed_ms,
            total_ms,
            prompt_eval_tok_per_sec,
            eval_tok_per_sec,
            throughput_tok_per_sec,
            cache_stats: self.cache_stats(),
            source_bytes_read,
            turn_source_bytes_read: source_bytes_read.saturating_sub(bytes_before),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_partial_rope(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_freq_base: f32,
    rope_freq_scale: f32,
    attn_factor: f32,
    factors: Option<&[f32]>,
    neox_style: bool,
) -> Result<(), EngineError> {
    if rope_dim >= head_dim {
        rope_inplace_ext(
            vec,
            num_heads,
            head_dim,
            pos,
            rope_freq_base,
            rope_freq_scale,
            attn_factor,
            factors,
            neox_style,
        )?;
        return Ok(());
    }
    for h in 0..num_heads {
        let slice = &mut vec[h * head_dim..h * head_dim + rope_dim];
        rope_inplace_ext(
            slice,
            1,
            rope_dim,
            pos,
            rope_freq_base,
            rope_freq_scale,
            attn_factor,
            factors,
            neox_style,
        )?;
    }
    Ok(())
}
