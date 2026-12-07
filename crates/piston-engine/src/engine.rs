use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use piston_cache::{CacheStats, WeightCache, WeightKey};
use piston_gguf::{GgmlType, GgufFile, TensorInfo};
use piston_hw::{HardwareProfile, PlacementMode, PlacementPlan, plan_placement};
use piston_io::{DiskWeightSource, MmapWeightSource, TensorRegion, WeightSource};
use piston_kernels::{
    ScratchBuffer, attention_gqa, dequantize_row, mat_vec_mul, rmsnorm, rope_inplace,
    swiglu_inplace, top_k_softmax_routing,
};

use crate::config::ModelConfig;
use crate::error::EngineError;
use crate::sampler::{Sampler, SamplerConfig};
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
    pub prompt_eval_ms: f64,
    pub eval_ms: f64,
    pub total_ms: f64,
    pub prompt_eval_tok_per_sec: f64,
    pub eval_tok_per_sec: f64,
    pub cache_stats: CacheStats,
    pub source_bytes_read: u64,
    pub turn_source_bytes_read: u64,
}

/// Core transformer inference engine with hybrid RAM/Disk weight caching.
pub struct Engine {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub hw: HardwareProfile,
    pub plan: PlacementPlan,
    pub total_tensors: usize,
    pub pinned_tensors: usize,
    source: Arc<dyn WeightSource>,
    cache: WeightCache,
    tensor_data_offset: u64,
    token_embd: TensorSlot,
    output: TensorSlot,
    output_norm: TensorSlot,
    layers: Vec<LayerWeights>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    kv_pos: usize,
    token_history: Vec<u32>,
    scratch: ScratchBuffer,
    fused_qkv_buf: Vec<f32>,
    fused_ffn_buf: Vec<f32>,
    norm_f32_cache: HashMap<usize, Vec<f32>>,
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
            hw.physical_cores = t.max(1);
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
            source,
            cache,
            tensor_data_offset: gguf.tensor_data_offset,
            token_embd,
            output,
            output_norm,
            layers,
            k_cache,
            v_cache,
            kv_pos: 0,
            token_history: Vec::new(),
            scratch,
            fused_qkv_buf: vec![0.0; q_dim + 2 * kv_dim],
            fused_ffn_buf: vec![0.0; ffn_buf_len],
            norm_f32_cache: HashMap::new(),
        };

        engine.pin_critical_weights(&mut on_progress)?;
        Ok(engine)
    }

    /// Returns the number of tokens currently stored in the KV cache.
    pub fn context_used(&self) -> usize {
        self.kv_pos
    }

    /// Returns the current cache telemetry snapshot.
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Clears conversation history and resets the KV cache position to zero.
    pub fn reset_context(&mut self) {
        self.kv_pos = 0;
        self.token_history.clear();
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
                .cache
                .pin(
                    WeightKey::tensor(slot.index),
                    slot.region,
                    self.source.as_ref(),
                )
                .is_ok()
            {
                pinned_count += 1;
            }
            on_progress(LoadProgress {
                pinned_tensors: pinned_count,
                total_tensors_to_pin: total_to_pin,
                pinned_bytes: self.cache.stats().pinned_bytes,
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
        let raw = self.cache.get_or_load(
            WeightKey::tensor(slot.index),
            slot.region,
            self.source.as_ref(),
        )?;
        let mut out = vec![0.0f32; slot.cols];
        dequantize_row(slot.ggml_type, &raw, &mut out)?;
        self.norm_f32_cache.insert(slot.index, out);
        Ok(())
    }

    fn load_tensor_bytes(&self, slot: &TensorSlot) -> Result<Arc<[u8]>, EngineError> {
        Ok(self.cache.get_or_load(
            WeightKey::tensor(slot.index),
            slot.region,
            self.source.as_ref(),
        )?)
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
        let embd_bytes = self.load_tensor_bytes(&self.token_embd)?;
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

        for l in 0..self.config.block_count {
            let attn_norm_w = &self.norm_f32_cache[&self.layers[l].attn_norm.index];
            rmsnorm(
                &mut self.scratch.xb[..embd],
                &self.scratch.x,
                attn_norm_w,
                eps,
            )?;

            match &self.layers[l].qkv {
                QkvWeights::Fused { qkv } => {
                    let w = self.load_tensor_bytes(qkv)?;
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
                    let wq = self.load_tensor_bytes(q)?;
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
                    let wk = self.load_tensor_bytes(k)?;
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
                    let wv = self.load_tensor_bytes(v)?;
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
                        let raw_b = self.load_tensor_bytes(b)?;
                        let mut b_f32 = vec![0.0f32; b.cols];
                        dequantize_row(b.ggml_type, &raw_b, &mut b_f32)?;
                        for (dst, &bv) in self.scratch.q.iter_mut().zip(b_f32.iter()) {
                            *dst += bv;
                        }
                    }
                    if let Some(b) = k_bias {
                        let raw_b = self.load_tensor_bytes(b)?;
                        let mut b_f32 = vec![0.0f32; b.cols];
                        dequantize_row(b.ggml_type, &raw_b, &mut b_f32)?;
                        for (dst, &bv) in self.scratch.k.iter_mut().zip(b_f32.iter()) {
                            *dst += bv;
                        }
                    }
                    if let Some(b) = v_bias {
                        let raw_b = self.load_tensor_bytes(b)?;
                        let mut b_f32 = vec![0.0f32; b.cols];
                        dequantize_row(b.ggml_type, &raw_b, &mut b_f32)?;
                        for (dst, &bv) in self.scratch.v.iter_mut().zip(b_f32.iter()) {
                            *dst += bv;
                        }
                    }
                }
            }

            // Apply RoPE across Q and K heads (supports partial rope_dim).
            apply_partial_rope(
                &mut self.scratch.q,
                self.config.head_count,
                self.config.head_dim,
                self.config.rope_dim,
                pos,
                self.config.rope_freq_base,
                self.config.neox_rope,
            )?;
            apply_partial_rope(
                &mut self.scratch.k,
                self.config.head_count_kv,
                self.config.head_dim,
                self.config.rope_dim,
                pos,
                self.config.rope_freq_base,
                self.config.neox_rope,
            )?;

            // Store K and V into layer KV cache
            let k_off = pos * kv_dim;
            self.k_cache[l][k_off..k_off + kv_dim].copy_from_slice(&self.scratch.k);
            self.v_cache[l][k_off..k_off + kv_dim].copy_from_slice(&self.scratch.v);

            // Attention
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

            let wo_slot = &self.layers[l].attn_output;
            let wo = self.load_tensor_bytes(wo_slot)?;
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
            for i in 0..embd {
                self.scratch.x[i] += self.scratch.xb2[i];
            }

            // FFN block
            let ffn_norm_w = &self.norm_f32_cache[&self.layers[l].ffn_norm.index];
            rmsnorm(
                &mut self.scratch.xb[..embd],
                &self.scratch.x,
                ffn_norm_w,
                eps,
            )?;

            match &self.layers[l].ffn {
                FfnWeights::DenseFused { gate_up, down } => {
                    let ffn_dim = down.cols;
                    let w_gu = self.load_tensor_bytes(gate_up)?;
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
                    self.scratch.hb[..ffn_dim].copy_from_slice(&self.fused_ffn_buf[..ffn_dim]);
                    self.scratch.hb2[..ffn_dim]
                        .copy_from_slice(&self.fused_ffn_buf[ffn_dim..2 * ffn_dim]);
                    swiglu_inplace(
                        &mut self.scratch.hb[..ffn_dim],
                        &self.scratch.hb2[..ffn_dim],
                    )?;

                    let w_down = self.load_tensor_bytes(down)?;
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
                FfnWeights::DenseSplit { gate, up, down } => {
                    let ffn_dim = down.cols;
                    let w_g = self.load_tensor_bytes(gate)?;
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
                    let w_u = self.load_tensor_bytes(up)?;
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

                    let w_down = self.load_tensor_bytes(down)?;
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
                    let w_r = self.load_tensor_bytes(router)?;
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
                        let wg = self.load_expert_slice(gate_exps, exp_id, n_exps)?;
                        let wu = self.load_expert_slice(up_exps, exp_id, n_exps)?;
                        let wd = self.load_expert_slice(down_exps, exp_id, n_exps)?;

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
                        let wsg = self.load_tensor_bytes(sg)?;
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
                        let wsu = self.load_tensor_bytes(su)?;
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
                        let wsd = self.load_tensor_bytes(sd)?;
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

        let out_norm_w = &self.norm_f32_cache[&self.output_norm.index];
        rmsnorm(
            &mut self.scratch.xb[..embd],
            &self.scratch.x,
            out_norm_w,
            eps,
        )?;

        let out_w = self.load_tensor_bytes(&self.output)?;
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

        Ok(&self.scratch.logits)
    }

    fn load_expert_slice(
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
        let _ = self.tensor_data_offset;
        Ok(self.cache.get_or_load(
            WeightKey::expert(slot.index, expert_idx),
            region,
            self.source.as_ref(),
        )?)
    }

    /// Generates up to `max_tokens` from `prompt`, preserving KV cache and history across turns.
    pub fn generate<F>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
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
        let bytes_before = self.source.bytes_read();
        let eval_start = Instant::now();
        let mut pos = self.kv_pos;
        let mut eval_count = 0usize;
        for &tok in &prompt_tokens {
            if pos >= max_ctx {
                break;
            }
            self.forward_token(tok, pos)?;
            self.token_history.push(tok);
            pos += 1;
            eval_count += 1;
        }
        let prompt_elapsed = eval_start.elapsed().as_secs_f64().max(1e-6);
        let prompt_eval_tok_per_sec = eval_count as f64 / prompt_elapsed;

        let mut sampler = Sampler::new(sampler_cfg);
        let mut generated_tokens = 0usize;

        let gen_start = Instant::now();
        let mut next_tok = sampler.sample(&mut self.scratch.logits, &self.token_history);
        while generated_tokens < max_tokens && pos < max_ctx {
            if self.tokenizer.is_stop_token(next_tok) {
                if pos < max_ctx {
                    self.forward_token(next_tok, pos)?;
                    self.token_history.push(next_tok);
                    pos += 1;
                }
                break;
            }
            let piece = self.tokenizer.decode(&[next_tok]);
            if !piece.is_empty() {
                on_chunk(&piece);
            }
            self.token_history.push(next_tok);
            generated_tokens += 1;

            self.forward_token(next_tok, pos)?;
            pos += 1;
            next_tok = sampler.sample(&mut self.scratch.logits, &self.token_history);
        }
        self.kv_pos = pos;

        let gen_elapsed = gen_start.elapsed().as_secs_f64().max(1e-6);
        let eval_tok_per_sec = generated_tokens as f64 / gen_elapsed;
        let total_ms = turn_start.elapsed().as_secs_f64() * 1000.0;
        let source_bytes_read = self.source.bytes_read();

        Ok(GenerationStats {
            prompt_tokens: eval_count,
            generated_tokens,
            prompt_eval_ms: prompt_elapsed * 1000.0,
            eval_ms: gen_elapsed * 1000.0,
            total_ms,
            prompt_eval_tok_per_sec,
            eval_tok_per_sec,
            cache_stats: self.cache.stats(),
            source_bytes_read,
            turn_source_bytes_read: source_bytes_read.saturating_sub(bytes_before),
        })
    }
}

fn apply_partial_rope(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_freq_base: f32,
    neox_style: bool,
) -> Result<(), EngineError> {
    if rope_dim >= head_dim {
        rope_inplace(
            vec,
            num_heads,
            head_dim,
            pos,
            rope_freq_base,
            1.0,
            neox_style,
        )?;
        return Ok(());
    }
    for h in 0..num_heads {
        let slice = &mut vec[h * head_dim..h * head_dim + rope_dim];
        rope_inplace(slice, 1, rope_dim, pos, rope_freq_base, 1.0, neox_style)?;
    }
    Ok(())
}
