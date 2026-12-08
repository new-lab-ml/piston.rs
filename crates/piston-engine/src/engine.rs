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
use piston_hw::{HardwareProfile, KvQuantMode, PlacementMode, PlacementPlan, plan_placement};
use piston_io::{BufferPool, DirectWeightSource, TensorRegion, WeightSource};
use piston_kernels::{
    LayerSealKvCache, ScratchBuffer, SealBits, add_inplace, attention_gqa_batch_masked,
    attention_gqa_sealkv, attention_gqa_sealkv_batch, dequantize_row, is_supported_quant_type,
    mat_mat_mul, mat_vec_mul, rmsnorm, rmsnorm_batch, rope_inplace_ext, swiglu_batch_fused,
    swiglu_inplace, top_k_softmax_routing,
};

enum DraftRef<'a> {
    Engine(&'a mut Engine),
    Model(&'a mut DraftModel),
}

impl DraftRef<'_> {
    fn engine_mut(&mut self) -> &mut Engine {
        match self {
            Self::Engine(e) => e,
            Self::Model(m) => m.engine_mut(),
        }
    }
}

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

use crate::config::{FfnActivation, ModelConfig};
use crate::dflash2::DraftModel;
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
        if !is_supported_quant_type(info.ggml_type) {
            return Err(EngineError::UnsupportedQuantType {
                tensor: info.name.clone(),
                ty: info.ggml_type,
            });
        }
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
        bias: Option<TensorSlot>,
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

struct FullAttnWeights {
    qkv: QkvWeights,
    q_norm: Option<TensorSlot>,
    k_norm: Option<TensorSlot>,
    output: TensorSlot,
    output_bias: Option<TensorSlot>,
    gated_q: bool,
}

enum DeltaNetQkv {
    Fused { qkv_z: TensorSlot },
    Split { qkv: TensorSlot, gate: TensorSlot },
}

enum DeltaNetBetaAlpha {
    Fused { ba: TensorSlot },
    Split { beta: TensorSlot, alpha: TensorSlot },
}

struct DeltaNetWeights {
    qkv: DeltaNetQkv,
    beta_alpha: DeltaNetBetaAlpha,
    ssm_conv1d: TensorSlot,
    ssm_dt_bias: TensorSlot,
    ssm_a: TensorSlot,
    ssm_norm: TensorSlot,
    ssm_out: TensorSlot,
}

#[allow(clippy::large_enum_variant)]
enum LayerAttn {
    Full(FullAttnWeights),
    DeltaNet(DeltaNetWeights),
}

#[allow(clippy::large_enum_variant)]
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
    DenseNoGate {
        up: TensorSlot,
        down: TensorSlot,
    },
    Moe {
        router: TensorSlot,
        gate_exps: TensorSlot,
        up_exps: TensorSlot,
        down_exps: TensorSlot,
        shared_gate_inp: Option<TensorSlot>,
        shared_gate: Option<TensorSlot>,
        shared_up: Option<TensorSlot>,
        shared_down: Option<TensorSlot>,
    },
}

#[derive(Clone)]
struct HcMixWeights {
    norm: TensorSlot,
    up: TensorSlot,
    down_inject: Option<TensorSlot>,
    down: Option<TensorSlot>,
    inject: Option<TensorSlot>,
}

#[derive(Clone)]
enum LayerNormKind {
    Standard {
        weight: TensorSlot,
        bias: Option<TensorSlot>,
    },
    HyperConn(HcMixWeights),
    Parallel,
}

struct PleLayerWeights {
    key: TensorSlot,
    value: TensorSlot,
    norm_key: TensorSlot,
    norm_query: TensorSlot,
    norm_conv: TensorSlot,
    conv1d: TensorSlot,
}

struct LayerWeights {
    attn_norm: LayerNormKind,
    attn: LayerAttn,
    ffn_norm: LayerNormKind,
    post_ffn_norm: Option<TensorSlot>,
    ple: Option<PleLayerWeights>,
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
    res_hc: Vec<f32>,
    hc_inject: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    q_gate: Vec<f32>,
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
            res_hc: Vec::new(),
            hc_inject: Vec::new(),
            xb: Vec::new(),
            xb2: Vec::new(),
            q: Vec::new(),
            q_gate: Vec::new(),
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
        hc_mult: usize,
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
        if hc_mult > 1 {
            ensure_len(&mut self.res_hc, batch * embd * hc_mult);
            ensure_len(&mut self.hc_inject, batch * hc_mult);
        }
        ensure_len(&mut self.xb, batch * embd);
        ensure_len(&mut self.xb2, batch * embd);
        ensure_len(&mut self.q, batch * q_dim);
        ensure_len(&mut self.q_gate, batch * q_dim);
        ensure_len(&mut self.k, batch * kv_dim);
        ensure_len(&mut self.v, batch * kv_dim);
        ensure_len(&mut self.qkv_fused, batch * (q_dim * 2 + 2 * kv_dim));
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
    per_layer_token_embd: Option<TensorSlot>,
    per_layer_token_embd_scale: f32,
    output: TensorSlot,
    output_bias: Option<TensorSlot>,
    output_norm: LayerNormKind,
    layers: Vec<LayerWeights>,
    kv_caches: Vec<LayerSealKvCache>,
    conv_states: Vec<Vec<f32>>,
    ssm_states: Vec<Vec<f32>>,
    ple_conv_states: Vec<Vec<f32>>,
    kv_pos: usize,
    pending_eos: Option<u32>,
    token_history: Vec<u32>,
    drafter: NgramDrafter,
    scratch: ScratchBuffer,
    batch: BatchScratch,
    res_hc_buf: Vec<f32>,
    hc_inject_buf: Vec<f32>,
    fused_qkv_buf: Vec<f32>,
    q_gate_buf: Vec<f32>,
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

        // Pre-allocate a managed 4K-aligned buffer pool (32 MiB) for Direct I/O / io_uring streaming.
        let io_pool = BufferPool::new(32 * 1024 * 1024);
        let source: Arc<dyn WeightSource> = Arc::new(DirectWeightSource::open(path, io_pool)?);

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
        let per_layer_token_embd = if config.ple_n_heads > 0 {
            Some(slot("per_layer_token_embd.weight")?)
        } else {
            None
        };
        let per_layer_token_embd_scale =
            if let Some(s_slot) = opt_slot("per_layer_token_embd.scale")? {
                let raw = source.read_region(s_slot.region)?;
                let mut val = [0.0f32; 1];
                dequantize_row(s_slot.ggml_type, &raw, &mut val)?;
                val[0]
            } else {
                1.0
            };
        let output = opt_slot("output.weight")?.unwrap_or_else(|| token_embd.clone());
        let output_bias = opt_slot("output.bias")?;
        let output_norm = if config.is_hc() {
            let norm = opt_slot("output_hc_norm.weight")?
                .map(Ok)
                .unwrap_or_else(|| slot("hc_head_norm.weight"))?;
            let up = opt_slot("output_hc_up.weight")?
                .map(Ok)
                .unwrap_or_else(|| slot("hc_head_up.weight"))?;
            let down = opt_slot("output_hc_down.weight")?
                .map(Ok)
                .unwrap_or_else(|| slot("hc_head_down.weight"))?;
            LayerNormKind::HyperConn(HcMixWeights {
                norm,
                up,
                down_inject: None,
                down: Some(down),
                inject: None,
            })
        } else {
            LayerNormKind::Standard {
                weight: slot("output_norm.weight")?,
                bias: opt_slot("output_norm.bias")?,
            }
        };

        let load_hc_mix = |prefix: &str| -> Result<HcMixWeights, EngineError> {
            let norm = slot(&format!("{prefix}_norm.weight"))?;
            let up = slot(&format!("{prefix}_up.weight"))?;
            let down_inject = opt_slot(&format!("{prefix}_down_inject.weight"))?;
            let (down, inject) = if down_inject.is_some() {
                (None, None)
            } else {
                (
                    Some(slot(&format!("{prefix}_down.weight"))?),
                    Some(slot(&format!("{prefix}_inject.weight"))?),
                )
            };
            Ok(HcMixWeights {
                norm,
                up,
                down_inject,
                down,
                inject,
            })
        };

        let q_dim = config.head_count * config.head_dim;
        let kv_dim = config.head_count_kv * config.head_dim;

        let mut layers = Vec::with_capacity(config.block_count);
        for l in 0..config.block_count {
            let attn_norm = if config.is_hc() {
                LayerNormKind::HyperConn(load_hc_mix(&format!("blk.{l}.hc_attn"))?)
            } else {
                LayerNormKind::Standard {
                    weight: slot(&format!("blk.{l}.attn_norm.weight"))?,
                    bias: opt_slot(&format!("blk.{l}.attn_norm.bias"))?,
                }
            };
            let is_recr = config.is_recurrent_layer(l)
                || tensor_map.contains_key(format!("blk.{l}.ssm_conv1d.weight").as_str());
            let attn = if is_recr {
                let qkv = if let Some(qkv_z) = opt_slot(&format!("blk.{l}.attn_qkv_gate.weight"))? {
                    DeltaNetQkv::Fused { qkv_z }
                } else {
                    DeltaNetQkv::Split {
                        qkv: slot(&format!("blk.{l}.attn_qkv.weight"))?,
                        gate: slot(&format!("blk.{l}.attn_gate.weight"))?,
                    }
                };
                let beta_alpha =
                    if let Some(ba) = opt_slot(&format!("blk.{l}.ssm_beta_alpha.weight"))? {
                        DeltaNetBetaAlpha::Fused { ba }
                    } else {
                        DeltaNetBetaAlpha::Split {
                            beta: slot(&format!("blk.{l}.ssm_beta.weight"))?,
                            alpha: slot(&format!("blk.{l}.ssm_alpha.weight"))?,
                        }
                    };
                LayerAttn::DeltaNet(DeltaNetWeights {
                    qkv,
                    beta_alpha,
                    ssm_conv1d: slot(&format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_dt_bias: slot(&format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_a: slot(&format!("blk.{l}.ssm_a"))?,
                    ssm_norm: slot(&format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out: slot(&format!("blk.{l}.ssm_out.weight"))?,
                })
            } else {
                let (qkv, gated_q) =
                    if let Some(fused) = opt_slot(&format!("blk.{l}.attn_qkv.weight"))? {
                        (
                            QkvWeights::Fused {
                                qkv: fused,
                                bias: opt_slot(&format!("blk.{l}.attn_qkv.bias"))?,
                            },
                            false,
                        )
                    } else {
                        let q = slot(&format!("blk.{l}.attn_q.weight"))?;
                        let gated_q = q.rows == q_dim * 2;
                        if q.rows != q_dim && !gated_q {
                            return Err(EngineError::InvalidTensorShape {
                                tensor: format!("blk.{l}.attn_q.weight"),
                                expected: format!("[{}, {} or {}]", q.cols, q_dim, q_dim * 2),
                                actual: vec![q.cols as u64, q.rows as u64],
                            });
                        }
                        (
                            QkvWeights::Split {
                                q,
                                k: slot(&format!("blk.{l}.attn_k.weight"))?,
                                v: slot(&format!("blk.{l}.attn_v.weight"))?,
                                q_bias: opt_slot(&format!("blk.{l}.attn_q.bias"))?,
                                k_bias: opt_slot(&format!("blk.{l}.attn_k.bias"))?,
                                v_bias: opt_slot(&format!("blk.{l}.attn_v.bias"))?,
                            },
                            gated_q,
                        )
                    };
                let q_norm = opt_slot(&format!("blk.{l}.attn_q_norm.weight"))?;
                let k_norm = opt_slot(&format!("blk.{l}.attn_k_norm.weight"))?;
                let output = slot(&format!("blk.{l}.attn_output.weight"))?;
                let output_bias = opt_slot(&format!("blk.{l}.attn_output.bias"))?;
                LayerAttn::Full(FullAttnWeights {
                    qkv,
                    q_norm,
                    k_norm,
                    output,
                    output_bias,
                    gated_q,
                })
            };

            let ffn_norm = if config.is_hc() {
                LayerNormKind::HyperConn(load_hc_mix(&format!("blk.{l}.hc_ffn"))?)
            } else if let Some(s) = opt_slot(&format!("blk.{l}.ffn_norm.weight"))? {
                LayerNormKind::Standard {
                    weight: s,
                    bias: opt_slot(&format!("blk.{l}.ffn_norm.bias"))?,
                }
            } else if let Some(s) = opt_slot(&format!("blk.{l}.post_attention_norm.weight"))? {
                LayerNormKind::Standard {
                    weight: s,
                    bias: opt_slot(&format!("blk.{l}.post_attention_norm.bias"))?,
                }
            } else {
                // Models with parallel attention + FFN (e.g. GPT-NeoX, GPT-J, Phi-2, Cohere)
                // reuse the attention norm output for both branches.
                LayerNormKind::Parallel
            };
            let post_ffn_norm = opt_slot(&format!("blk.{l}.post_ffw_norm.weight"))?;
            let ple = if config.is_ple_layer(l) {
                Some(PleLayerWeights {
                    key: slot(&format!("blk.{l}.ple_key.weight"))?,
                    value: slot(&format!("blk.{l}.ple_value.weight"))?,
                    norm_key: slot(&format!("blk.{l}.ple_norm_key.weight"))?,
                    norm_query: slot(&format!("blk.{l}.ple_norm_query.weight"))?,
                    norm_conv: slot(&format!("blk.{l}.ple_norm_conv.weight"))?,
                    conv1d: slot(&format!("blk.{l}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };

            let ffn = if let Some(router) = opt_slot(&format!("blk.{l}.ffn_gate_inp.weight"))? {
                FfnWeights::Moe {
                    router,
                    gate_exps: slot(&format!("blk.{l}.ffn_gate_exps.weight"))?,
                    up_exps: slot(&format!("blk.{l}.ffn_up_exps.weight"))?,
                    down_exps: slot(&format!("blk.{l}.ffn_down_exps.weight"))?,
                    shared_gate_inp: opt_slot(&format!("blk.{l}.ffn_gate_inp_shexp.weight"))?,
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
                let up = slot(&format!("blk.{l}.ffn_up.weight"))?;
                let down = slot(&format!("blk.{l}.ffn_down.weight"))?;
                if up.rows == down.cols * 2 {
                    FfnWeights::DenseFused { gate_up: up, down }
                } else {
                    FfnWeights::DenseNoGate { up, down }
                }
            };

            layers.push(LayerWeights {
                attn_norm,
                attn,
                ffn_norm,
                post_ffn_norm,
                ple,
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
        let seal_bits = match plan.kv_quant_mode {
            KvQuantMode::Seal2Bit => SealBits::Two,
            _ => SealBits::Four,
        };
        let mut kv_caches = Vec::with_capacity(config.block_count);
        let mut conv_states = Vec::with_capacity(config.block_count);
        let mut ssm_states = Vec::with_capacity(config.block_count);
        let mut ple_conv_states = Vec::with_capacity(config.block_count);
        for l in 0..config.block_count {
            if config.is_ple_layer(l) {
                let hc_dim = config.hc_mult.max(1) * config.embedding_length;
                let hist = config.ple_conv_kernel.saturating_sub(1) * config.ple_ngram_size;
                ple_conv_states.push(vec![0.0f32; hist * hc_dim]);
            } else {
                ple_conv_states.push(Vec::new());
            }
            if config.is_recurrent_layer(l) {
                kv_caches.push(LayerSealKvCache::new(seal_bits, 0, 0, 0));
                let key_dim = config.ssm_d_state * config.ssm_n_group;
                let value_dim = config.ssm_d_inner;
                let conv_channels = key_dim * 2 + value_dim;
                let conv_hist = config.ssm_d_conv.saturating_sub(1);
                conv_states.push(vec![0.0f32; conv_hist * conv_channels]);
                let num_v_heads = config.ssm_dt_rank.max(1);
                let head_v_dim = value_dim / num_v_heads;
                ssm_states.push(vec![0.0f32; head_v_dim * head_v_dim * num_v_heads]);
            } else {
                kv_caches.push(LayerSealKvCache::new(
                    seal_bits,
                    config.head_count_kv,
                    config.head_dim,
                    working_ctx,
                ));
                conv_states.push(Vec::new());
                ssm_states.push(Vec::new());
            }
        }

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
        let fused_qkv_len = (q_dim * 2 + 2 * kv_dim)
            .max(config.ssm_d_state * config.ssm_n_group * 2 + config.ssm_d_inner * 2);
        let hc_dim = config.hc_mult.max(1) * config.embedding_length;
        let hc_mult = config.hc_mult.max(1);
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
            per_layer_token_embd,
            per_layer_token_embd_scale,
            output,
            output_bias,
            output_norm,
            layers,
            kv_caches,
            conv_states,
            ssm_states,
            ple_conv_states,
            kv_pos: 0,
            pending_eos: None,
            token_history: Vec::new(),
            drafter: NgramDrafter::new(),
            scratch,
            batch: BatchScratch::new(),
            res_hc_buf: vec![0.0; hc_dim],
            hc_inject_buf: vec![0.0; hc_mult],
            fused_qkv_buf: vec![0.0; fused_qkv_len],
            q_gate_buf: vec![0.0; q_dim],
            fused_ffn_buf: vec![0.0; ffn_buf_len],
            norm_f32_cache: HashMap::new(),
            rope_factors,
        };

        engine.pin_critical_weights(&mut on_progress)?;
        drop(gguf);
        Ok(engine)
    }

    /// Returns the number of tokens currently stored in the KV cache.
    pub fn context_used(&self) -> usize {
        self.kv_pos
    }

    pub fn working_context_tokens(&self) -> usize {
        self.plan.working_context_tokens as usize
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub fn batch_logits(&self) -> &[f32] {
        &self.batch.logits
    }

    /// Runs a single parallel forward pass over a DFlash2 diffusion block `[anchor, MASK, ...]`,
    /// populating `batch_logits()` for all block positions in one weight pass.
    pub fn forward_block_noncausal(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), EngineError> {
        self.forward_batch_impl(tokens, start_pos, true, false, None)?;
        self.kv_pos = start_pos + tokens.len();
        self.token_history.extend_from_slice(tokens);
        Ok(())
    }

    /// Runs sequential autoregressive drafting for standard non-DFlash2 draft models.
    pub fn draft_autoregressive(
        &mut self,
        anchor_tok: u32,
        max_draft: usize,
    ) -> Result<Vec<u32>, EngineError> {
        let mut drafted = Vec::with_capacity(max_draft);
        let mut d_pos = self.kv_pos;
        let d_max_ctx = self.plan.working_context_tokens as usize;
        let mut d_tok = anchor_tok;
        for _ in 0..max_draft {
            if d_pos >= d_max_ctx || d_tok as usize >= self.config.vocab_size {
                break;
            }
            self.forward_token(d_tok, d_pos)?;
            self.token_history.push(d_tok);
            d_pos += 1;
            let mut d_sampler = Sampler::new(SamplerConfig {
                temperature: 0.0,
                ..SamplerConfig::default()
            });
            d_tok = d_sampler.sample(&mut self.scratch.logits, &self.token_history);
            drafted.push(d_tok);
            if self.tokenizer.is_stop_token(d_tok) {
                break;
            }
        }
        self.kv_pos = d_pos;
        Ok(drafted)
    }

    /// Returns the effective context window limit for this loaded model.
    pub fn max_context_tokens(&self) -> usize {
        (self.plan.working_context_tokens as usize).min(self.config.context_length)
    }

    /// Returns the current cache telemetry snapshot.
    pub fn cache_stats(&self) -> CacheStats {
        self.weights.stats()
    }

    /// Clears conversation history and resets the KV cache and recurrent states to zero.
    pub fn reset_context(&mut self) {
        self.kv_pos = 0;
        self.pending_eos = None;
        self.token_history.clear();
        self.drafter.reset();
        for kv in &mut self.kv_caches {
            kv.clear();
        }
        for cs in &mut self.conv_states {
            cs.fill(0.0);
        }
        for ss in &mut self.ssm_states {
            ss.fill(0.0);
        }
        for ps in &mut self.ple_conv_states {
            ps.fill(0.0);
        }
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
        let push_norm = |nk: &LayerNormKind, dst: &mut Vec<TensorSlot>| match nk {
            LayerNormKind::Standard { weight, bias } => {
                dst.push(weight.clone());
                if let Some(b) = bias {
                    dst.push(b.clone());
                }
            }
            LayerNormKind::HyperConn(hc) => {
                dst.push(hc.norm.clone());
                dst.push(hc.up.clone());
                if let Some(s) = &hc.down_inject {
                    dst.push(s.clone());
                }
                if let Some(s) = &hc.down {
                    dst.push(s.clone());
                }
                if let Some(s) = &hc.inject {
                    dst.push(s.clone());
                }
            }
            LayerNormKind::Parallel => {}
        };
        if let Some(ob) = &self.output_bias {
            to_pin.push(ob.clone());
        }
        push_norm(&self.output_norm, &mut to_pin);

        for layer in &self.layers {
            push_norm(&layer.attn_norm, &mut to_pin);
            push_norm(&layer.ffn_norm, &mut to_pin);
            if let Some(pfn) = &layer.post_ffn_norm {
                to_pin.push(pfn.clone());
            }
            if let Some(ple) = &layer.ple {
                to_pin.push(ple.norm_key.clone());
                to_pin.push(ple.norm_query.clone());
                to_pin.push(ple.norm_conv.clone());
                to_pin.push(ple.conv1d.clone());
                to_pin.push(ple.key.clone());
                to_pin.push(ple.value.clone());
            }
            match &layer.attn {
                LayerAttn::Full(full) => {
                    if let Some(qn) = &full.q_norm {
                        to_pin.push(qn.clone());
                    }
                    if let Some(kn) = &full.k_norm {
                        to_pin.push(kn.clone());
                    }
                    if matches!(
                        self.plan.mode,
                        PlacementMode::FullRam | PlacementMode::HybridMoeCache
                    ) {
                        match &full.qkv {
                            QkvWeights::Fused { qkv, .. } => to_pin.push(qkv.clone()),
                            QkvWeights::Split { q, k, v, .. } => {
                                to_pin.push(q.clone());
                                to_pin.push(k.clone());
                                to_pin.push(v.clone());
                            }
                        }
                        to_pin.push(full.output.clone());
                    }
                }
                LayerAttn::DeltaNet(dn) => {
                    to_pin.push(dn.ssm_conv1d.clone());
                    to_pin.push(dn.ssm_dt_bias.clone());
                    to_pin.push(dn.ssm_a.clone());
                    to_pin.push(dn.ssm_norm.clone());
                    if matches!(
                        self.plan.mode,
                        PlacementMode::FullRam | PlacementMode::HybridMoeCache
                    ) {
                        match &dn.qkv {
                            DeltaNetQkv::Fused { qkv_z } => to_pin.push(qkv_z.clone()),
                            DeltaNetQkv::Split { qkv, gate } => {
                                to_pin.push(qkv.clone());
                                to_pin.push(gate.clone());
                            }
                        }
                        match &dn.beta_alpha {
                            DeltaNetBetaAlpha::Fused { ba } => to_pin.push(ba.clone()),
                            DeltaNetBetaAlpha::Split { beta, alpha } => {
                                to_pin.push(beta.clone());
                                to_pin.push(alpha.clone());
                            }
                        }
                        to_pin.push(dn.ssm_out.clone());
                    }
                }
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
                FfnWeights::DenseNoGate { up, down } => {
                    if self.plan.mode == PlacementMode::FullRam {
                        to_pin.push(up.clone());
                        to_pin.push(down.clone());
                    }
                }
                FfnWeights::Moe {
                    router,
                    shared_gate_inp,
                    shared_gate,
                    shared_up,
                    shared_down,
                    ..
                } => {
                    to_pin.push(router.clone());
                    if let Some(sgi) = shared_gate_inp {
                        to_pin.push(sgi.clone());
                    }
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

        // Pre-decode small 1D/conv vectors to f32 once at startup.
        let out_norm = self.output_norm.clone();
        let mut preload_norm_kind = |nk: &LayerNormKind| -> Result<(), EngineError> {
            match nk {
                LayerNormKind::Standard { weight, bias } => {
                    let w = weight.clone();
                    let b = bias.clone();
                    self.preload_norm(&w)?;
                    if let Some(b) = b {
                        self.preload_norm(&b)?;
                    }
                }
                LayerNormKind::HyperConn(hc) => {
                    let w = hc.norm.clone();
                    self.preload_norm(&w)?;
                }
                LayerNormKind::Parallel => {}
            }
            Ok(())
        };
        preload_norm_kind(&out_norm)?;
        if let Some(ob) = self.output_bias.clone() {
            self.preload_norm(&ob)?;
        }
        for l in 0..self.layers.len() {
            match &self.layers[l].attn_norm {
                LayerNormKind::Standard { weight, bias } => {
                    let w = weight.clone();
                    let b = bias.clone();
                    self.preload_norm(&w)?;
                    if let Some(b) = b {
                        self.preload_norm(&b)?;
                    }
                }
                LayerNormKind::HyperConn(hc) => {
                    let w = hc.norm.clone();
                    self.preload_norm(&w)?;
                }
                LayerNormKind::Parallel => {}
            }
            match &self.layers[l].ffn_norm {
                LayerNormKind::Standard { weight, bias } => {
                    let w = weight.clone();
                    let b = bias.clone();
                    self.preload_norm(&w)?;
                    if let Some(b) = b {
                        self.preload_norm(&b)?;
                    }
                }
                LayerNormKind::HyperConn(hc) => {
                    let w = hc.norm.clone();
                    self.preload_norm(&w)?;
                }
                LayerNormKind::Parallel => {}
            }
            if let Some(pfn) = self.layers[l].post_ffn_norm.clone() {
                self.preload_norm(&pfn)?;
            }
            if let Some(ple) = &self.layers[l].ple {
                let nk = ple.norm_key.clone();
                let nq = ple.norm_query.clone();
                let nc = ple.norm_conv.clone();
                let c = ple.conv1d.clone();
                self.preload_norm(&nk)?;
                self.preload_norm(&nq)?;
                self.preload_norm(&nc)?;
                self.preload_norm(&c)?;
            }
            match &self.layers[l].attn {
                LayerAttn::Full(full) => {
                    let qn = full.q_norm.clone();
                    let kn = full.k_norm.clone();
                    if let Some(qn) = qn {
                        self.preload_norm(&qn)?;
                    }
                    if let Some(kn) = kn {
                        self.preload_norm(&kn)?;
                    }
                }
                LayerAttn::DeltaNet(dn) => {
                    let c = dn.ssm_conv1d.clone();
                    let dt = dn.ssm_dt_bias.clone();
                    let a = dn.ssm_a.clone();
                    let sn = dn.ssm_norm.clone();
                    self.preload_norm(&c)?;
                    self.preload_norm(&dt)?;
                    self.preload_norm(&a)?;
                    self.preload_norm(&sn)?;
                }
            }
        }

        Ok(())
    }

    fn preload_norm(&mut self, slot: &TensorSlot) -> Result<(), EngineError> {
        if self.norm_f32_cache.contains_key(&slot.index) {
            return Ok(());
        }
        let len = slot.rows.max(1) * slot.cols.max(1);
        let mut out = vec![0.0f32; len];
        {
            let raw = self.weights.load_bytes(slot)?;
            dequantize_row(slot.ggml_type, &raw, &mut out)?;
        }
        self.norm_f32_cache.insert(slot.index, out);
        Ok(())
    }

    fn add_bias_1d(
        weights: &WeightStore,
        bias: Option<&TensorSlot>,
        dst: &mut [f32],
    ) -> Result<(), EngineError> {
        let Some(b) = bias else {
            return Ok(());
        };
        let raw = weights.load_bytes(b)?;
        let mut b_f32 = vec![0.0f32; b.cols];
        dequantize_row(b.ggml_type, &raw, &mut b_f32)?;
        for (d, &bv) in dst.iter_mut().zip(b_f32.iter()) {
            *d += bv;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_mix_fields(
        config: &ModelConfig,
        weights: &WeightStore,
        norm_f32_cache: &HashMap<usize, Vec<f32>>,
        threads: usize,
        simd: piston_hw::SimdCaps,
        res_hc: &[f32],
        mix: &HcMixWeights,
        out_mixed: &mut [f32],
        mut out_inject: Option<&mut [f32]>,
    ) -> Result<(), EngineError> {
        let embd = config.embedding_length;
        let hc = config.hc_mult;
        let hc_dim = embd * hc;
        let eps = config.rms_norm_eps;

        let norm_w = &norm_f32_cache[&mix.norm.index];
        let mut xn = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let off = c * embd;
            rmsnorm(
                &mut xn[off..off + embd],
                &res_hc[off..off + embd],
                &norm_w[off..off + embd],
                eps,
            )?;
        }

        let inv_hc = 1.0 / (hc as f32);
        let lr = config.hc_low_rank;
        let mut lo = vec![0.0f32; lr];

        if let Some(di) = &mix.down_inject {
            let w = weights.load_bytes(di)?;
            let mut di_buf = vec![0.0f32; di.rows];
            mat_vec_mul(
                di.ggml_type,
                &w,
                di.rows,
                di.cols,
                &xn,
                &mut di_buf,
                threads,
                simd,
            )?;
            for (dst, &v) in lo.iter_mut().zip(di_buf[..lr].iter()) {
                *dst = silu_f32(v * inv_hc);
            }
            if let Some(inj) = out_inject.as_deref_mut() {
                for (dst, &v) in inj.iter_mut().zip(di_buf[lr..lr + hc].iter()) {
                    *dst = v * inv_hc;
                }
            }
        } else if let Some(d) = &mix.down {
            let w = weights.load_bytes(d)?;
            mat_vec_mul(d.ggml_type, &w, d.rows, d.cols, &xn, &mut lo, threads, simd)?;
            for v in &mut lo {
                *v = silu_f32(*v * inv_hc);
            }
            if let (Some(inj), Some(inj_slot)) = (out_inject, &mix.inject) {
                let wi = weights.load_bytes(inj_slot)?;
                mat_vec_mul(
                    inj_slot.ggml_type,
                    &wi,
                    inj_slot.rows,
                    inj_slot.cols,
                    &xn,
                    inj,
                    threads,
                    simd,
                )?;
                for v in inj.iter_mut() {
                    *v *= inv_hc;
                }
            }
        }

        let wu = weights.load_bytes(&mix.up)?;
        let mut gate = vec![0.0f32; hc_dim];
        mat_vec_mul(
            mix.up.ggml_type,
            &wu,
            mix.up.rows,
            mix.up.cols,
            &lo,
            &mut gate,
            threads,
            simd,
        )?;

        out_mixed.fill(0.0);
        for c in 0..hc {
            let off = c * embd;
            for i in 0..embd {
                out_mixed[i] += xn[off + i] * sigmoid_f32(gate[off + i]);
            }
        }
        for v in out_mixed.iter_mut() {
            *v *= inv_hc;
        }
        Ok(())
    }

    fn ple_step_one(
        &mut self,
        layer_idx: usize,
        token_id: u32,
        extra_prev: &[u32],
    ) -> Result<(), EngineError> {
        let Some(ple_table) = &self.per_layer_token_embd else {
            return Ok(());
        };
        let Some(ple) = &self.layers[layer_idx].ple else {
            return Ok(());
        };

        let embd = self.config.embedding_length;
        let hc = self.config.hc_mult;
        let hc_dim = embd * hc;
        let eps = self.config.rms_norm_eps;
        let n_gram = self.config.ple_ngram_size;
        let n_heads = self.config.ple_n_heads;
        let per_gram = self.config.ple_heads_per_ngram;
        let head_dim = self.config.ple_head_dim;
        let eos = self.config.ple_eos_token_id;
        let simd = self.hw.simd;
        let threads = self.threads;

        // 1. Build n-gram context window (EOS resets history).
        let total_prev = self.token_history.len() + extra_prev.len();
        let mut ctx = vec![0u64; n_gram];
        ctx[0] = token_id as u64;
        let mut cut = false;
        for (s, slot) in ctx.iter_mut().enumerate().take(n_gram).skip(1) {
            let t = if cut || total_prev < s {
                cut = true;
                eos
            } else {
                let idx = total_prev - s;
                let pt = if idx < self.token_history.len() {
                    self.token_history[idx]
                } else {
                    extra_prev[idx - self.token_history.len()]
                };
                if pt == eos {
                    cut = true;
                }
                pt
            };
            *slot = if cut { eos as u64 } else { t as u64 };
        }

        // 2. Hash and gather `n_heads` rows lazily from `per_layer_token_embd`.
        let row_bytes = ple_table.ggml_type.byte_size(head_dim as u64).ok_or(
            EngineError::UnsupportedQuantType {
                tensor: "per_layer_token_embd.weight".into(),
                ty: ple_table.ggml_type,
            },
        )?;
        let mut ple_emb = vec![0.0f32; n_heads * head_dim];
        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(self.config.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.config.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row_idx = (mixed % self.config.ple_head_vocab_sizes[h_i])
                    + self.config.ple_head_offsets[h_i];
                let region = TensorRegion {
                    file_offset: ple_table.region.file_offset + row_idx * row_bytes,
                    len: row_bytes as usize,
                };
                let raw = self.weights.source.read_region(region)?;
                let dst = &mut ple_emb[h_i * head_dim..(h_i + 1) * head_dim];
                dequantize_row(ple_table.ggml_type, &raw, dst)?;
                if self.per_layer_token_embd_scale != 1.0 {
                    for v in dst {
                        *v *= self.per_layer_token_embd_scale;
                    }
                }
            }
        }

        // 3. Project key & value, grouped RMSNorm, signed-sqrt sigmoid gate.
        let wk = self.weights.load_bytes(&ple.key)?;
        let mut key = vec![0.0f32; hc_dim];
        mat_vec_mul(
            ple.key.ggml_type,
            &wk,
            ple.key.rows,
            ple.key.cols,
            &ple_emb,
            &mut key,
            threads,
            simd,
        )?;
        let wv = self.weights.load_bytes(&ple.value)?;
        let mut value = vec![0.0f32; embd];
        mat_vec_mul(
            ple.value.ggml_type,
            &wv,
            ple.value.rows,
            ple.value.cols,
            &ple_emb,
            &mut value,
            threads,
            simd,
        )?;

        let nk_w = &self.norm_f32_cache[&ple.norm_key.index];
        let nq_w = &self.norm_f32_cache[&ple.norm_query.index];
        let nc_w = &self.norm_f32_cache[&ple.norm_conv.index];
        let mut key_n = vec![0.0f32; hc_dim];
        let mut qry_n = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let off = c * embd;
            rmsnorm(
                &mut key_n[off..off + embd],
                &key[off..off + embd],
                &nk_w[off..off + embd],
                eps,
            )?;
            rmsnorm(
                &mut qry_n[off..off + embd],
                &self.res_hc_buf[off..off + embd],
                &nq_w[off..off + embd],
                eps,
            )?;
        }

        let scale = 1.0 / (embd as f32).sqrt();
        let mut gated = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let off = c * embd;
            let mut s = 0.0f32;
            for i in 0..embd {
                s += key_n[off + i] * qry_n[off + i];
            }
            s *= scale;
            let mag = s.abs().max(1e-6).sqrt();
            let g = sigmoid_f32(s.signum() * mag);
            for i in 0..embd {
                gated[off + i] = value[i] * g;
            }
        }

        let mut normalized = vec![0.0f32; hc_dim];
        for c in 0..hc {
            let off = c * embd;
            rmsnorm(
                &mut normalized[off..off + embd],
                &gated[off..off + embd],
                &nc_w[off..off + embd],
                eps,
            )?;
        }

        // 4. Dilated causal depthwise conv1d + SiLU.
        let kern = self.config.ple_conv_kernel;
        let dil = n_gram;
        let hist = (kern - 1) * dil;
        let conv_w = &self.norm_f32_cache[&ple.conv1d.index];
        let conv_state = &mut self.ple_conv_states[layer_idx];
        let mut conv_out = vec![0.0f32; hc_dim];
        for ch in 0..hc_dim {
            let w_c = &conv_w[ch * kern..(ch + 1) * kern];
            let s_c = &mut conv_state[ch * hist..(ch + 1) * hist];
            let mut acc = normalized[ch] * w_c[kern - 1];
            for (k, &wk) in w_c.iter().enumerate().take(kern - 1) {
                let idx = k * dil;
                acc += s_c[idx] * wk;
            }
            if hist > 1 {
                s_c.copy_within(1..hist, 0);
            }
            if hist > 0 {
                s_c[hist - 1] = normalized[ch];
            }
            conv_out[ch] = silu_f32(acc);
        }

        for i in 0..hc_dim {
            self.res_hc_buf[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }

    fn hc_combine_one(
        res_hc: &mut [f32],
        block_out: &[f32],
        inject: &[f32],
        embd: usize,
        hc: usize,
    ) {
        for (c, &inj) in inject.iter().enumerate().take(hc) {
            let w = 2.0 * sigmoid_f32(inj);
            let off = c * embd;
            for i in 0..embd {
                res_hc[off + i] += block_out[i] * w;
            }
        }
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
        if self.config.embed_scale != 1.0 {
            let s = self.config.embed_scale;
            for v in &mut self.scratch.x {
                *v *= s;
            }
        }
        let is_hc = self.config.is_hc();
        let hc = self.config.hc_mult.max(1);
        if is_hc {
            for c in 0..hc {
                self.res_hc_buf[c * embd..(c + 1) * embd].copy_from_slice(&self.scratch.x);
            }
        }

        let q_dim = self.config.head_count * self.config.head_dim;
        let kv_dim = self.config.head_count_kv * self.config.head_dim;
        let eps = self.config.rms_norm_eps;
        let simd = self.hw.simd;
        let threads = self.threads;

        let prof_on = profile_enabled();
        let mut prof = StepProf::default();

        for l in 0..self.config.block_count {
            if is_hc && self.layers[l].ple.is_some() {
                self.ple_step_one(l, token_id, &[])?;
            }
            let t0 = if prof_on { Some(Instant::now()) } else { None };
            match &self.layers[l].attn_norm {
                LayerNormKind::Standard { weight, bias } => {
                    let attn_norm_w = &self.norm_f32_cache[&weight.index];
                    let attn_norm_b = bias
                        .as_ref()
                        .map(|b| self.norm_f32_cache[&b.index].as_slice());
                    apply_norm(
                        &mut self.scratch.xb[..embd],
                        &self.scratch.x,
                        attn_norm_w,
                        attn_norm_b,
                        eps,
                    )?;
                }
                LayerNormKind::HyperConn(mix) => {
                    Self::hc_mix_fields(
                        &self.config,
                        &self.weights,
                        &self.norm_f32_cache,
                        self.threads,
                        self.hw.simd,
                        &self.res_hc_buf,
                        mix,
                        &mut self.scratch.xb[..embd],
                        Some(&mut self.hc_inject_buf),
                    )?;
                }
                LayerNormKind::Parallel => {
                    self.scratch.xb[..embd].copy_from_slice(&self.scratch.x[..embd]);
                }
            }
            if let Some(t) = t0 {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            match &self.layers[l].attn {
                LayerAttn::Full(full) => {
                    match &full.qkv {
                        QkvWeights::Fused { qkv, bias } => {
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
                            let qkv_bias = bias.clone();
                            let qkv_rows = qkv.rows;
                            Self::add_bias_1d(
                                &self.weights,
                                qkv_bias.as_ref(),
                                &mut self.fused_qkv_buf[..qkv_rows],
                            )?;
                            self.scratch.q.copy_from_slice(&self.fused_qkv_buf[..q_dim]);
                            self.scratch
                                .k
                                .copy_from_slice(&self.fused_qkv_buf[q_dim..q_dim + kv_dim]);
                            self.scratch.v.copy_from_slice(
                                &self.fused_qkv_buf[q_dim + kv_dim..q_dim + 2 * kv_dim],
                            );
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
                            if full.gated_q {
                                mat_vec_mul(
                                    q.ggml_type,
                                    &wq,
                                    q.rows,
                                    q.cols,
                                    &self.scratch.xb[..embd],
                                    &mut self.fused_qkv_buf[..q.rows],
                                    threads,
                                    simd,
                                )?;
                                split_gated_q(
                                    &self.fused_qkv_buf[..q.rows],
                                    &mut self.scratch.q,
                                    &mut self.q_gate_buf,
                                    self.config.head_count,
                                    self.config.head_dim,
                                );
                            } else {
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
                            }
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

                    let tr = if prof_on { Some(Instant::now()) } else { None };
                    if let Some(qn) = &full.q_norm {
                        let qn_w = &self.norm_f32_cache[&qn.index];
                        apply_qk_norm(
                            &mut self.scratch.q,
                            qn_w,
                            self.config.head_count,
                            self.config.head_dim,
                            eps,
                        )?;
                    }
                    if let Some(kn) = &full.k_norm {
                        let kn_w = &self.norm_f32_cache[&kn.index];
                        apply_qk_norm(
                            &mut self.scratch.k,
                            kn_w,
                            self.config.head_count_kv,
                            self.config.head_dim,
                            eps,
                        )?;
                    }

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

                    self.kv_caches[l].push_token(pos, &self.scratch.k, &self.scratch.v)?;
                    if let Some(t) = tr {
                        prof.norm_rope_us += t.elapsed().as_micros() as u64;
                    }

                    let ta = if prof_on { Some(Instant::now()) } else { None };
                    attention_gqa_sealkv(
                        &mut self.scratch.xb[..q_dim],
                        &self.scratch.q,
                        &self.kv_caches[l],
                        &mut self.scratch.att,
                        pos,
                        self.config.head_count,
                        self.config.head_count_kv,
                        self.config.head_dim,
                    )?;
                    if full.gated_q {
                        for (dst, &g) in self.scratch.xb[..q_dim]
                            .iter_mut()
                            .zip(self.q_gate_buf[..q_dim].iter())
                        {
                            *dst *= sigmoid_f32(g);
                        }
                    }
                    if let Some(t) = ta {
                        prof.attn_us += t.elapsed().as_micros() as u64;
                    }

                    let tl = if prof_on { Some(Instant::now()) } else { None };
                    let wo_slot = &full.output;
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
                    let out_bias = full.output_bias.clone();
                    Self::add_bias_1d(
                        &self.weights,
                        out_bias.as_ref(),
                        &mut self.scratch.xb2[..embd],
                    )?;
                    if let Some(t) = tw {
                        prof.wo_us += t.elapsed().as_micros() as u64;
                    }
                }
                LayerAttn::DeltaNet(dn) => {
                    let head_k_dim = self.config.ssm_d_state;
                    let num_k_heads = self.config.ssm_n_group;
                    let num_v_heads = self.config.ssm_dt_rank;
                    let value_dim = self.config.ssm_d_inner;
                    let head_v_dim = value_dim / num_v_heads;
                    let conv_channels = head_k_dim * num_k_heads * 2 + value_dim;

                    let mut z_buf = vec![0.0f32; value_dim];
                    match &dn.qkv {
                        DeltaNetQkv::Fused { qkv_z } => {
                            let w = self.weights.load_bytes(qkv_z)?;
                            mat_vec_mul(
                                qkv_z.ggml_type,
                                &w,
                                qkv_z.rows,
                                qkv_z.cols,
                                &self.scratch.xb[..embd],
                                &mut self.fused_qkv_buf[..qkv_z.rows],
                                threads,
                                simd,
                            )?;
                            z_buf.copy_from_slice(
                                &self.fused_qkv_buf[conv_channels..conv_channels + value_dim],
                            );
                        }
                        DeltaNetQkv::Split { qkv, gate } => {
                            let w_qkv = self.weights.load_bytes(qkv)?;
                            mat_vec_mul(
                                qkv.ggml_type,
                                &w_qkv,
                                qkv.rows,
                                qkv.cols,
                                &self.scratch.xb[..embd],
                                &mut self.fused_qkv_buf[..conv_channels],
                                threads,
                                simd,
                            )?;
                            let w_gate = self.weights.load_bytes(gate)?;
                            mat_vec_mul(
                                gate.ggml_type,
                                &w_gate,
                                gate.rows,
                                gate.cols,
                                &self.scratch.xb[..embd],
                                &mut z_buf,
                                threads,
                                simd,
                            )?;
                        }
                    }

                    let mut beta_raw = vec![0.0f32; num_v_heads];
                    let mut alpha_raw = vec![0.0f32; num_v_heads];
                    match &dn.beta_alpha {
                        DeltaNetBetaAlpha::Fused { ba } => {
                            let w = self.weights.load_bytes(ba)?;
                            let mut ba_buf = vec![0.0f32; num_v_heads * 2];
                            mat_vec_mul(
                                ba.ggml_type,
                                &w,
                                ba.rows,
                                ba.cols,
                                &self.scratch.xb[..embd],
                                &mut ba_buf,
                                threads,
                                simd,
                            )?;
                            beta_raw.copy_from_slice(&ba_buf[..num_v_heads]);
                            alpha_raw.copy_from_slice(&ba_buf[num_v_heads..num_v_heads * 2]);
                        }
                        DeltaNetBetaAlpha::Split { beta, alpha } => {
                            let wb = self.weights.load_bytes(beta)?;
                            mat_vec_mul(
                                beta.ggml_type,
                                &wb,
                                beta.rows,
                                beta.cols,
                                &self.scratch.xb[..embd],
                                &mut beta_raw,
                                threads,
                                simd,
                            )?;
                            let wa = self.weights.load_bytes(alpha)?;
                            mat_vec_mul(
                                alpha.ggml_type,
                                &wa,
                                alpha.rows,
                                alpha.cols,
                                &self.scratch.xb[..embd],
                                &mut alpha_raw,
                                threads,
                                simd,
                            )?;
                        }
                    }

                    let conv_w = &self.norm_f32_cache[&dn.ssm_conv1d.index];
                    let dt_bias = &self.norm_f32_cache[&dn.ssm_dt_bias.index];
                    let ssm_a = &self.norm_f32_cache[&dn.ssm_a.index];
                    let ssm_norm = &self.norm_f32_cache[&dn.ssm_norm.index];
                    let mut conv_out = vec![0.0f32; conv_channels];
                    let mut dn_out = vec![0.0f32; value_dim];
                    deltanet_step(
                        &self.fused_qkv_buf[..conv_channels],
                        &z_buf,
                        &beta_raw,
                        &alpha_raw,
                        conv_w,
                        dt_bias,
                        ssm_a,
                        ssm_norm,
                        &mut self.conv_states[l],
                        &mut self.ssm_states[l],
                        &mut conv_out,
                        &mut dn_out,
                        self.config.ssm_d_conv,
                        head_k_dim,
                        num_k_heads,
                        head_v_dim,
                        num_v_heads,
                        eps,
                    )?;

                    let w_out = self.weights.load_bytes(&dn.ssm_out)?;
                    mat_vec_mul(
                        dn.ssm_out.ggml_type,
                        &w_out,
                        dn.ssm_out.rows,
                        dn.ssm_out.cols,
                        &dn_out,
                        &mut self.scratch.xb2,
                        threads,
                        simd,
                    )?;
                }
            }
            if is_hc {
                Self::hc_combine_one(
                    &mut self.res_hc_buf,
                    &self.scratch.xb2,
                    &self.hc_inject_buf,
                    embd,
                    hc,
                );
            } else {
                for i in 0..embd {
                    self.scratch.x[i] += self.scratch.xb2[i];
                }
            }

            // FFN block
            let tn = if prof_on { Some(Instant::now()) } else { None };
            match &self.layers[l].ffn_norm {
                LayerNormKind::Standard { weight, bias } => {
                    let ffn_norm_w = &self.norm_f32_cache[&weight.index];
                    let ffn_norm_b = bias
                        .as_ref()
                        .map(|b| self.norm_f32_cache[&b.index].as_slice());
                    apply_norm(
                        &mut self.scratch.xb[..embd],
                        &self.scratch.x,
                        ffn_norm_w,
                        ffn_norm_b,
                        eps,
                    )?;
                }
                LayerNormKind::HyperConn(mix) => {
                    Self::hc_mix_fields(
                        &self.config,
                        &self.weights,
                        &self.norm_f32_cache,
                        self.threads,
                        self.hw.simd,
                        &self.res_hc_buf,
                        mix,
                        &mut self.scratch.xb[..embd],
                        Some(&mut self.hc_inject_buf),
                    )?;
                }
                LayerNormKind::Parallel => {
                    if let LayerNormKind::Standard { weight, bias } = &self.layers[l].attn_norm {
                        let w = &self.norm_f32_cache[&weight.index];
                        let b = bias
                            .as_ref()
                            .map(|b| self.norm_f32_cache[&b.index].as_slice());
                        apply_norm(&mut self.scratch.xb[..embd], &self.scratch.x, w, b, eps)?;
                    }
                }
            }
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
                    apply_gated_act(
                        &mut self.scratch.hb[..ffn_dim],
                        &self.scratch.hb2[..ffn_dim],
                        self.config.ffn_activation,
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
                    if is_hc {
                        unreachable!("DenseFused is not used with Hyper-Connections");
                    }
                }
                FfnWeights::DenseNoGate { up, down } => {
                    let ffn_dim = down.cols;
                    let w_u = self.weights.load_bytes(up)?;
                    mat_vec_mul(
                        up.ggml_type,
                        &w_u,
                        up.rows,
                        up.cols,
                        &self.scratch.xb[..embd],
                        &mut self.scratch.hb[..ffn_dim],
                        threads,
                        simd,
                    )?;
                    apply_nongated_act(&mut self.scratch.hb[..ffn_dim], self.config.ffn_activation);
                    let w_down = self.weights.load_bytes(down)?;
                    mat_vec_mul(
                        down.ggml_type,
                        &w_down,
                        down.rows,
                        down.cols,
                        &self.scratch.hb[..ffn_dim],
                        &mut self.scratch.xb2[..embd],
                        threads,
                        simd,
                    )?;
                    add_inplace(&mut self.scratch.x[..embd], &self.scratch.xb2[..embd]);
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
                    apply_gated_act(
                        &mut self.scratch.hb[..ffn_dim],
                        &self.scratch.hb2[..ffn_dim],
                        self.config.ffn_activation,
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
                    if is_hc {
                        unreachable!("DenseFused is not used with Hyper-Connections");
                    }
                }
                FfnWeights::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_gate_inp,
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
                        let sh_gate = if let Some(sgi) = shared_gate_inp {
                            let wsgi = self.weights.load_bytes(sgi)?;
                            let mut g_val = [0.0f32; 1];
                            mat_vec_mul(
                                sgi.ggml_type,
                                &wsgi,
                                1,
                                embd,
                                &self.scratch.xb[..embd],
                                &mut g_val,
                                threads,
                                simd,
                            )?;
                            sigmoid_f32(g_val[0])
                        } else {
                            1.0
                        };
                        for i in 0..embd {
                            self.scratch.expert_accum[i] += self.scratch.xb2[i] * sh_gate;
                        }
                    }

                    if is_hc {
                        Self::hc_combine_one(
                            &mut self.res_hc_buf,
                            &self.scratch.expert_accum,
                            &self.hc_inject_buf,
                            embd,
                            hc,
                        );
                    } else {
                        for i in 0..embd {
                            self.scratch.x[i] += self.scratch.expert_accum[i];
                        }
                    }
                }
            }
        }

        let to = if prof_on { Some(Instant::now()) } else { None };
        match &self.output_norm {
            LayerNormKind::Standard { weight, bias } => {
                let out_norm_w = &self.norm_f32_cache[&weight.index];
                let out_norm_b = bias
                    .as_ref()
                    .map(|b| self.norm_f32_cache[&b.index].as_slice());
                apply_norm(
                    &mut self.scratch.xb[..embd],
                    &self.scratch.x,
                    out_norm_w,
                    out_norm_b,
                    eps,
                )?;
            }
            LayerNormKind::HyperConn(mix) => {
                Self::hc_mix_fields(
                    &self.config,
                    &self.weights,
                    &self.norm_f32_cache,
                    self.threads,
                    self.hw.simd,
                    &self.res_hc_buf,
                    mix,
                    &mut self.scratch.xb[..embd],
                    None,
                )?;
            }
            LayerNormKind::Parallel => {
                self.scratch.xb[..embd].copy_from_slice(&self.scratch.x[..embd]);
            }
        }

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
        Self::add_bias_1d(
            &self.weights,
            self.output_bias.as_ref(),
            &mut self.scratch.logits,
        )?;
        apply_final_logit_softcap(&mut self.scratch.logits, self.config.final_logit_softcap);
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

        let is_hc = self.config.is_hc();
        let hc = self.config.hc_mult.max(1);
        let hc_dim = embd * hc;

        self.batch
            .ensure(batch, embd, hc, q_dim, kv_dim, ffn_len, vocab);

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
        if self.config.embed_scale != 1.0 {
            let s = self.config.embed_scale;
            for v in &mut self.batch.x[..batch * embd] {
                *v *= s;
            }
        }
        if is_hc {
            for b in 0..batch {
                let tok_x = &self.batch.x[b * embd..(b + 1) * embd];
                for c in 0..hc {
                    self.batch.res_hc[b * hc_dim + c * embd..b * hc_dim + (c + 1) * embd]
                        .copy_from_slice(tok_x);
                }
            }
        }

        let prof_on = profile_enabled();
        let mut prof = StepProf::default();

        for l in 0..self.config.block_count {
            if is_hc && self.layers[l].ple.is_some() {
                for b in 0..batch {
                    self.res_hc_buf
                        .copy_from_slice(&self.batch.res_hc[b * hc_dim..(b + 1) * hc_dim]);
                    self.ple_step_one(l, tokens[b], &tokens[..b])?;
                    self.batch.res_hc[b * hc_dim..(b + 1) * hc_dim]
                        .copy_from_slice(&self.res_hc_buf);
                }
            }
            let tn = if prof_on { Some(Instant::now()) } else { None };
            match &self.layers[l].attn_norm {
                LayerNormKind::Standard {
                    weight: slot,
                    bias: _,
                } => {
                    let attn_norm_w = &self.norm_f32_cache[&slot.index];
                    rmsnorm_batch(
                        &mut self.batch.xb,
                        &self.batch.x,
                        attn_norm_w,
                        embd,
                        batch,
                        eps,
                        threads,
                    )?;
                }
                LayerNormKind::HyperConn(mix) => {
                    for b in 0..batch {
                        Self::hc_mix_fields(
                            &self.config,
                            &self.weights,
                            &self.norm_f32_cache,
                            self.threads,
                            self.hw.simd,
                            &self.batch.res_hc[b * hc_dim..(b + 1) * hc_dim],
                            mix,
                            &mut self.batch.xb[b * embd..(b + 1) * embd],
                            Some(&mut self.batch.hc_inject[b * hc..(b + 1) * hc]),
                        )?;
                    }
                }
                LayerNormKind::Parallel => {
                    self.batch.xb[..batch * embd].copy_from_slice(&self.batch.x[..batch * embd]);
                }
            }
            if let Some(t) = tn {
                prof.norm_rope_us += t.elapsed().as_micros() as u64;
            }

            match &self.layers[l].attn {
                LayerAttn::Full(full) => {
                    match &full.qkv {
                        QkvWeights::Fused { qkv, bias: _ } => {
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
                                let src =
                                    &self.batch.qkv_fused[b * fused_rows..(b + 1) * fused_rows];
                                self.batch.q[b * q_dim..(b + 1) * q_dim]
                                    .copy_from_slice(&src[..q_dim]);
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
                            if full.gated_q {
                                mat_mat_mul(
                                    q.ggml_type,
                                    &wq,
                                    q.rows,
                                    q.cols,
                                    &self.batch.xb[..batch * embd],
                                    &mut self.batch.qkv_fused[..batch * q.rows],
                                    batch,
                                    threads,
                                    simd,
                                )?;
                                for b in 0..batch {
                                    split_gated_q(
                                        &self.batch.qkv_fused[b * q.rows..(b + 1) * q.rows],
                                        &mut self.batch.q[b * q_dim..(b + 1) * q_dim],
                                        &mut self.batch.q_gate[b * q_dim..(b + 1) * q_dim],
                                        self.config.head_count,
                                        self.config.head_dim,
                                    );
                                }
                            } else {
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
                            }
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
                        if let Some(qn) = &full.q_norm {
                            let qn_w = &self.norm_f32_cache[&qn.index];
                            apply_qk_norm(
                                &mut self.batch.q[b * q_dim..(b + 1) * q_dim],
                                qn_w,
                                self.config.head_count,
                                self.config.head_dim,
                                eps,
                            )?;
                        }
                        if let Some(kn) = &full.k_norm {
                            let kn_w = &self.norm_f32_cache[&kn.index];
                            apply_qk_norm(
                                &mut self.batch.k[b * kv_dim..(b + 1) * kv_dim],
                                kn_w,
                                self.config.head_count_kv,
                                self.config.head_dim,
                                eps,
                            )?;
                        }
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
                        self.kv_caches[l].push_token(
                            start_pos + b,
                            &self.batch.k[b * kv_dim..(b + 1) * kv_dim],
                            &self.batch.v[b * kv_dim..(b + 1) * kv_dim],
                        )?;
                    }
                    if let Some(t) = tr {
                        prof.norm_rope_us += t.elapsed().as_micros() as u64;
                    }

                    let ta = if prof_on { Some(Instant::now()) } else { None };
                    if let Some((_, branch_parents)) = tree_mask {
                        let steps = start_pos + batch;
                        let mut k_mat = vec![0.0f32; steps * kv_dim];
                        let mut v_mat = vec![0.0f32; steps * kv_dim];
                        self.kv_caches[l].materialize_prefix(steps, &mut k_mat, &mut v_mat);
                        attention_gqa_batch_masked(
                            &mut self.batch.att_out,
                            &self.batch.q,
                            &k_mat,
                            &v_mat,
                            start_pos,
                            branch_parents,
                            self.config.head_count,
                            self.config.head_count_kv,
                            self.config.head_dim,
                            threads,
                        )?;
                    } else {
                        attention_gqa_sealkv_batch(
                            &mut self.batch.att_out,
                            &self.batch.q,
                            &self.kv_caches[l],
                            start_pos,
                            batch,
                            self.config.head_count,
                            self.config.head_count_kv,
                            self.config.head_dim,
                            threads,
                        )?;
                    }
                    if full.gated_q {
                        for (dst, &g) in self.batch.att_out[..batch * q_dim]
                            .iter_mut()
                            .zip(self.batch.q_gate[..batch * q_dim].iter())
                        {
                            *dst *= sigmoid_f32(g);
                        }
                    }
                    if let Some(t) = ta {
                        prof.attn_us += t.elapsed().as_micros() as u64;
                    }

                    let tl = if prof_on { Some(Instant::now()) } else { None };
                    let wo_slot = &full.output;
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
                }
                LayerAttn::DeltaNet(dn) => {
                    let head_k_dim = self.config.ssm_d_state;
                    let num_k_heads = self.config.ssm_n_group;
                    let num_v_heads = self.config.ssm_dt_rank;
                    let value_dim = self.config.ssm_d_inner;
                    let head_v_dim = value_dim / num_v_heads;
                    let conv_channels = head_k_dim * num_k_heads * 2 + value_dim;

                    let mut qkv_all = vec![0.0f32; batch * conv_channels];
                    let mut z_all = vec![0.0f32; batch * value_dim];
                    match &dn.qkv {
                        DeltaNetQkv::Fused { qkv_z } => {
                            let w = self.weights.load_bytes(qkv_z)?;
                            let mut qkvz_all = vec![0.0f32; batch * qkv_z.rows];
                            mat_mat_mul(
                                qkv_z.ggml_type,
                                &w,
                                qkv_z.rows,
                                qkv_z.cols,
                                &self.batch.xb[..batch * embd],
                                &mut qkvz_all,
                                batch,
                                threads,
                                simd,
                            )?;
                            for b in 0..batch {
                                let src = &qkvz_all[b * qkv_z.rows..(b + 1) * qkv_z.rows];
                                qkv_all[b * conv_channels..(b + 1) * conv_channels]
                                    .copy_from_slice(&src[..conv_channels]);
                                z_all[b * value_dim..(b + 1) * value_dim].copy_from_slice(
                                    &src[conv_channels..conv_channels + value_dim],
                                );
                            }
                        }
                        DeltaNetQkv::Split { qkv, gate } => {
                            let w_qkv = self.weights.load_bytes(qkv)?;
                            mat_mat_mul(
                                qkv.ggml_type,
                                &w_qkv,
                                qkv.rows,
                                qkv.cols,
                                &self.batch.xb[..batch * embd],
                                &mut qkv_all,
                                batch,
                                threads,
                                simd,
                            )?;
                            let w_gate = self.weights.load_bytes(gate)?;
                            mat_mat_mul(
                                gate.ggml_type,
                                &w_gate,
                                gate.rows,
                                gate.cols,
                                &self.batch.xb[..batch * embd],
                                &mut z_all,
                                batch,
                                threads,
                                simd,
                            )?;
                        }
                    }

                    let mut beta_all = vec![0.0f32; batch * num_v_heads];
                    let mut alpha_all = vec![0.0f32; batch * num_v_heads];
                    match &dn.beta_alpha {
                        DeltaNetBetaAlpha::Fused { ba } => {
                            let w = self.weights.load_bytes(ba)?;
                            let mut ba_all = vec![0.0f32; batch * num_v_heads * 2];
                            mat_mat_mul(
                                ba.ggml_type,
                                &w,
                                ba.rows,
                                ba.cols,
                                &self.batch.xb[..batch * embd],
                                &mut ba_all,
                                batch,
                                threads,
                                simd,
                            )?;
                            for b in 0..batch {
                                let src = &ba_all[b * num_v_heads * 2..(b + 1) * num_v_heads * 2];
                                beta_all[b * num_v_heads..(b + 1) * num_v_heads]
                                    .copy_from_slice(&src[..num_v_heads]);
                                alpha_all[b * num_v_heads..(b + 1) * num_v_heads]
                                    .copy_from_slice(&src[num_v_heads..num_v_heads * 2]);
                            }
                        }
                        DeltaNetBetaAlpha::Split { beta, alpha } => {
                            let wb = self.weights.load_bytes(beta)?;
                            mat_mat_mul(
                                beta.ggml_type,
                                &wb,
                                beta.rows,
                                beta.cols,
                                &self.batch.xb[..batch * embd],
                                &mut beta_all,
                                batch,
                                threads,
                                simd,
                            )?;
                            let wa = self.weights.load_bytes(alpha)?;
                            mat_mat_mul(
                                alpha.ggml_type,
                                &wa,
                                alpha.rows,
                                alpha.cols,
                                &self.batch.xb[..batch * embd],
                                &mut alpha_all,
                                batch,
                                threads,
                                simd,
                            )?;
                        }
                    }

                    let conv_w = &self.norm_f32_cache[&dn.ssm_conv1d.index];
                    let dt_bias = &self.norm_f32_cache[&dn.ssm_dt_bias.index];
                    let ssm_a = &self.norm_f32_cache[&dn.ssm_a.index];
                    let ssm_norm = &self.norm_f32_cache[&dn.ssm_norm.index];
                    let mut conv_out = vec![0.0f32; conv_channels];
                    let mut dn_out_all = vec![0.0f32; batch * value_dim];
                    for b in 0..batch {
                        deltanet_step(
                            &qkv_all[b * conv_channels..(b + 1) * conv_channels],
                            &z_all[b * value_dim..(b + 1) * value_dim],
                            &beta_all[b * num_v_heads..(b + 1) * num_v_heads],
                            &alpha_all[b * num_v_heads..(b + 1) * num_v_heads],
                            conv_w,
                            dt_bias,
                            ssm_a,
                            ssm_norm,
                            &mut self.conv_states[l],
                            &mut self.ssm_states[l],
                            &mut conv_out,
                            &mut dn_out_all[b * value_dim..(b + 1) * value_dim],
                            self.config.ssm_d_conv,
                            head_k_dim,
                            num_k_heads,
                            head_v_dim,
                            num_v_heads,
                            eps,
                        )?;
                    }

                    let w_out = self.weights.load_bytes(&dn.ssm_out)?;
                    mat_mat_mul(
                        dn.ssm_out.ggml_type,
                        &w_out,
                        dn.ssm_out.rows,
                        dn.ssm_out.cols,
                        &dn_out_all,
                        &mut self.batch.xb2[..batch * embd],
                        batch,
                        threads,
                        simd,
                    )?;
                }
            }
            if is_hc {
                for b in 0..batch {
                    Self::hc_combine_one(
                        &mut self.batch.res_hc[b * hc_dim..(b + 1) * hc_dim],
                        &self.batch.xb2[b * embd..(b + 1) * embd],
                        &self.batch.hc_inject[b * hc..(b + 1) * hc],
                        embd,
                        hc,
                    );
                }
            } else {
                add_inplace(
                    &mut self.batch.x[..batch * embd],
                    &self.batch.xb2[..batch * embd],
                );
            }

            let tn = if prof_on { Some(Instant::now()) } else { None };
            match &self.layers[l].ffn_norm {
                LayerNormKind::Standard {
                    weight: slot,
                    bias: _,
                } => {
                    let ffn_norm_w = &self.norm_f32_cache[&slot.index];
                    rmsnorm_batch(
                        &mut self.batch.xb,
                        &self.batch.x,
                        ffn_norm_w,
                        embd,
                        batch,
                        eps,
                        threads,
                    )?;
                }
                LayerNormKind::HyperConn(mix) => {
                    for b in 0..batch {
                        Self::hc_mix_fields(
                            &self.config,
                            &self.weights,
                            &self.norm_f32_cache,
                            self.threads,
                            self.hw.simd,
                            &self.batch.res_hc[b * hc_dim..(b + 1) * hc_dim],
                            mix,
                            &mut self.batch.xb[b * embd..(b + 1) * embd],
                            Some(&mut self.batch.hc_inject[b * hc..(b + 1) * hc]),
                        )?;
                    }
                }
                LayerNormKind::Parallel => {
                    self.batch.xb[..batch * embd].copy_from_slice(&self.batch.x[..batch * embd]);
                }
            }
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
                FfnWeights::DenseNoGate { up, down } => {
                    let ffn_dim = down.cols;
                    let w_u = self.weights.load_bytes(up)?;
                    mat_mat_mul(
                        up.ggml_type,
                        &w_u,
                        up.rows,
                        up.cols,
                        &self.batch.xb[..batch * embd],
                        &mut self.batch.hb[..batch * ffn_dim],
                        batch,
                        threads,
                        simd,
                    )?;
                    for v in &mut self.batch.hb[..batch * ffn_dim] {
                        let x = *v;
                        *v = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh());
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
                    shared_gate_inp,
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

                    let mut moe_out_all = if is_hc {
                        vec![0.0f32; batch * embd]
                    } else {
                        Vec::new()
                    };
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

                        if is_hc {
                            moe_out_all[b * embd..(b + 1) * embd]
                                .copy_from_slice(&self.scratch.expert_accum);
                        } else {
                            for i in 0..embd {
                                self.batch.x[b * embd + i] += self.scratch.expert_accum[i];
                            }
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
                        let mut sh_gates = vec![1.0f32; batch];
                        if let Some(sgi) = shared_gate_inp {
                            let wsgi = self.weights.load_bytes(sgi)?;
                            mat_mat_mul(
                                sgi.ggml_type,
                                &wsgi,
                                1,
                                embd,
                                &self.batch.xb[..batch * embd],
                                &mut sh_gates,
                                batch,
                                threads,
                                simd,
                            )?;
                            for g in &mut sh_gates {
                                *g = sigmoid_f32(*g);
                            }
                        }
                        for b in 0..batch {
                            let g = sh_gates[b];
                            let dst = if is_hc {
                                &mut moe_out_all[b * embd..(b + 1) * embd]
                            } else {
                                &mut self.batch.x[b * embd..(b + 1) * embd]
                            };
                            for i in 0..embd {
                                dst[i] += self.batch.xb2[b * embd + i] * g;
                            }
                        }
                    }

                    if is_hc {
                        for b in 0..batch {
                            Self::hc_combine_one(
                                &mut self.batch.res_hc[b * hc_dim..(b + 1) * hc_dim],
                                &moe_out_all[b * embd..(b + 1) * embd],
                                &self.batch.hc_inject[b * hc..(b + 1) * hc],
                                embd,
                                hc,
                            );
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
        if last_token_logits_only {
            let last_b = batch - 1;
            match &self.output_norm {
                LayerNormKind::Standard { weight, bias } => {
                    let out_norm_w = &self.norm_f32_cache[&weight.index];
                    let out_norm_b = bias
                        .as_ref()
                        .map(|b| self.norm_f32_cache[&b.index].as_slice());
                    apply_norm(
                        &mut self.scratch.xb[..embd],
                        &self.batch.x[last_b * embd..(last_b + 1) * embd],
                        out_norm_w,
                        out_norm_b,
                        eps,
                    )?;
                }
                LayerNormKind::HyperConn(mix) => {
                    Self::hc_mix_fields(
                        &self.config,
                        &self.weights,
                        &self.norm_f32_cache,
                        self.threads,
                        self.hw.simd,
                        &self.batch.res_hc[last_b * hc_dim..(last_b + 1) * hc_dim],
                        mix,
                        &mut self.scratch.xb[..embd],
                        None,
                    )?;
                }
                LayerNormKind::Parallel => {
                    self.scratch.xb[..embd]
                        .copy_from_slice(&self.batch.x[last_b * embd..(last_b + 1) * embd]);
                }
            }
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
            Self::add_bias_1d(
                &self.weights,
                self.output_bias.as_ref(),
                &mut self.scratch.logits,
            )?;
            apply_final_logit_softcap(&mut self.scratch.logits, self.config.final_logit_softcap);
            if let Some(t) = to {
                prof.out_us += t.elapsed().as_micros() as u64;
                prof.print("prefill", batch);
            }
            return Ok(());
        }

        match &self.output_norm {
            LayerNormKind::Standard { weight, bias } => {
                let out_norm_w = &self.norm_f32_cache[&weight.index];
                let out_norm_b = bias
                    .as_ref()
                    .map(|b| self.norm_f32_cache[&b.index].as_slice());
                for b in 0..batch {
                    apply_norm(
                        &mut self.batch.xb[b * embd..(b + 1) * embd],
                        &self.batch.x[b * embd..(b + 1) * embd],
                        out_norm_w,
                        out_norm_b,
                        eps,
                    )?;
                }
            }
            LayerNormKind::HyperConn(mix) => {
                for b in 0..batch {
                    Self::hc_mix_fields(
                        &self.config,
                        &self.weights,
                        &self.norm_f32_cache,
                        self.threads,
                        self.hw.simd,
                        &self.batch.res_hc[b * hc_dim..(b + 1) * hc_dim],
                        mix,
                        &mut self.batch.xb[b * embd..(b + 1) * embd],
                        None,
                    )?;
                }
            }
            LayerNormKind::Parallel => {
                self.batch.xb[..batch * embd].copy_from_slice(&self.batch.x[..batch * embd]);
            }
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
        draft_engine: Option<&mut Engine>,
        on_chunk: F,
    ) -> Result<GenerationStats, EngineError>
    where
        F: FnMut(&str),
    {
        if let Some(d) = draft_engine {
            // Preserve caller's `&mut Engine` without moving it by running the inner loop directly.
            return self.generate_with_draft_inner(
                prompt,
                max_tokens,
                sampler_cfg,
                Some(DraftRef::Engine(d)),
                on_chunk,
            );
        }
        self.generate_with_draft_inner(prompt, max_tokens, sampler_cfg, None, on_chunk)
    }

    /// Generates up to `max_tokens` from `prompt` using a [`DraftModel`] (DFlash2 block-diffusion
    /// or autoregressive) or falling back to the built-in n-gram drafter.
    pub fn generate_with_draft_model<F>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        draft_model: Option<&mut DraftModel>,
        on_chunk: F,
    ) -> Result<GenerationStats, EngineError>
    where
        F: FnMut(&str),
    {
        self.generate_with_draft_inner(
            prompt,
            max_tokens,
            sampler_cfg,
            draft_model.map(DraftRef::Model),
            on_chunk,
        )
    }

    fn generate_with_draft_inner<F>(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampler_cfg: SamplerConfig,
        mut draft_ref: Option<DraftRef<'_>>,
        mut on_chunk: F,
    ) -> Result<GenerationStats, EngineError>
    where
        F: FnMut(&str),
    {
        let add_bos = self.kv_pos == 0 && self.tokenizer.add_bos_token;
        let prompt_tokens = self.tokenizer.encode(prompt, add_bos);
        if prompt_tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }

        let max_ctx = self.max_context_tokens();
        if self.kv_pos >= max_ctx {
            return Err(EngineError::ContextExceeded {
                used: self.kv_pos,
                limit: max_ctx,
            });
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
        if let Some(draft_r) = draft_ref.as_mut() {
            let draft = draft_r.engine_mut();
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
            let draft_tokens = if self.config.has_recurrent_layers() {
                Vec::new()
            } else if let Some(draft_r) = draft_ref.as_mut() {
                match draft_r {
                    DraftRef::Model(model) => {
                        let d_limit = if model.is_dflash2() {
                            8
                        } else {
                            MODEL_DRAFT_MAX
                        };
                        model.draft_tokens(
                            next_tok,
                            d_limit.min(remaining),
                            sampler_cfg.temperature,
                        )?
                    }
                    DraftRef::Engine(draft) => {
                        draft.draft_autoregressive(next_tok, MODEL_DRAFT_MAX.min(remaining))?
                    }
                }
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
            if let Some(draft_r) = draft_ref.as_mut() {
                let draft = draft_r.engine_mut();
                // Roll back draft KV cache to match the accepted target prefix.
                let unaccepted = draft_tokens.len().saturating_sub(accepted);
                draft.kv_pos = draft.kv_pos.saturating_sub(unaccepted);
                for kv in &mut draft.kv_caches {
                    kv.truncate(draft.kv_pos);
                }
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
    if rope_dim == 0 {
        return Ok(());
    }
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

#[inline]
fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn apply_norm(
    dst: &mut [f32],
    src: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<(), EngineError> {
    let Some(b) = bias else {
        rmsnorm(dst, src, weight, eps)?;
        return Ok(());
    };
    let n = src.len();
    let mean = src.iter().sum::<f32>() / (n.max(1) as f32);
    let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n.max(1) as f32);
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        dst[i] = ((src[i] - mean) * inv) * weight[i] + b[i];
    }
    Ok(())
}

#[allow(dead_code)]
fn apply_gated_act(gate: &mut [f32], up: &[f32], act: FfnActivation) -> Result<(), EngineError> {
    match act {
        FfnActivation::Silu => {
            swiglu_inplace(gate, up)?;
        }
        FfnActivation::Gelu => {
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                *g = gelu_f32(*g) * u;
            }
        }
    }
    Ok(())
}

fn apply_nongated_act(x: &mut [f32], act: FfnActivation) {
    match act {
        FfnActivation::Silu => {
            for v in x.iter_mut() {
                *v = silu_f32(*v);
            }
        }
        FfnActivation::Gelu => {
            for v in x.iter_mut() {
                *v = gelu_f32(*v);
            }
        }
    }
}

#[allow(dead_code)]
fn apply_final_logit_softcap(logits: &mut [f32], cap: f32) {
    if cap > 0.0 {
        for v in logits.iter_mut() {
            *v = cap * (*v / cap).tanh();
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn split_gated_q(
    q_full: &[f32],
    q_out: &mut [f32],
    gate_out: &mut [f32],
    head_count: usize,
    head_dim: usize,
) {
    for h in 0..head_count {
        let src_off = h * 2 * head_dim;
        let dst_off = h * head_dim;
        q_out[dst_off..dst_off + head_dim].copy_from_slice(&q_full[src_off..src_off + head_dim]);
        gate_out[dst_off..dst_off + head_dim]
            .copy_from_slice(&q_full[src_off + head_dim..src_off + 2 * head_dim]);
    }
}

fn apply_qk_norm(
    vec: &mut [f32],
    norm_w: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), EngineError> {
    if norm_w.len() == head_dim {
        let mut tmp = vec![0.0f32; head_dim];
        for h in 0..num_heads {
            let slice = &mut vec[h * head_dim..(h + 1) * head_dim];
            tmp.copy_from_slice(slice);
            rmsnorm(slice, &tmp, norm_w, eps)?;
        }
    } else if norm_w.len() == vec.len() {
        let tmp = vec.to_vec();
        rmsnorm(vec, &tmp, norm_w, eps)?;
    } else {
        return Err(EngineError::InvalidConfig(format!(
            "QK norm length {} does not match head_dim ({head_dim}) or total ({})",
            norm_w.len(),
            vec.len()
        )));
    }
    Ok(())
}

fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Runs one token step of Gated DeltaNet (causal conv1d -> L2 norm -> delta recurrence -> gated RMSNorm).
#[allow(clippy::too_many_arguments)]
fn deltanet_step(
    qkv_mixed: &[f32],
    z: &[f32],
    beta_raw: &[f32],
    alpha_raw: &[f32],
    conv_w: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    ssm_norm: &[f32],
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
    conv_out_buf: &mut [f32],
    out_buf: &mut [f32],
    d_conv: usize,
    head_k_dim: usize,
    num_k_heads: usize,
    head_v_dim: usize,
    num_v_heads: usize,
    eps: f32,
) -> Result<(), EngineError> {
    let key_dim = head_k_dim * num_k_heads;
    let value_dim = head_v_dim * num_v_heads;
    let conv_channels = key_dim * 2 + value_dim;
    let hist = d_conv.saturating_sub(1);

    // 1. Causal depthwise conv1d + SiLU, updating conv_state in-place.
    for c in 0..conv_channels {
        let w_c = &conv_w[c * d_conv..(c + 1) * d_conv];
        let s_c = &mut conv_state[c * hist..(c + 1) * hist];
        let mut acc = qkv_mixed[c] * w_c[hist];
        for (k, &sv) in s_c.iter().enumerate() {
            acc += sv * w_c[k];
        }
        if hist > 1 {
            s_c.copy_within(1..hist, 0);
        }
        if hist > 0 {
            s_c[hist - 1] = qkv_mixed[c];
        }
        conv_out_buf[c] = silu_f32(acc);
    }

    // 2. L2 normalize Q and K per head.
    let (qk_slice, v_conv) = conv_out_buf[..conv_channels].split_at_mut(2 * key_dim);
    let (q_conv, k_conv) = qk_slice.split_at_mut(key_dim);
    for h in 0..num_k_heads {
        l2_norm_inplace(&mut q_conv[h * head_k_dim..(h + 1) * head_k_dim], eps);
        l2_norm_inplace(&mut k_conv[h * head_k_dim..(h + 1) * head_k_dim], eps);
    }

    // 3. Gated DeltaNet recurrence + gated RMSNorm per V head.
    let scale = 1.0 / (head_v_dim as f32).sqrt();
    let mut head_raw = vec![0.0f32; head_v_dim];
    let mut head_normed = vec![0.0f32; head_v_dim];

    for hv in 0..num_v_heads {
        let hk = hv % num_k_heads;
        let q_h = &q_conv[hk * head_k_dim..(hk + 1) * head_k_dim];
        let k_h = &k_conv[hk * head_k_dim..(hk + 1) * head_k_dim];
        let v_h = &v_conv[hv * head_v_dim..(hv + 1) * head_v_dim];

        let beta = sigmoid_f32(beta_raw[hv]);
        let g = ssm_a[hv] * softplus_f32(alpha_raw[hv] + dt_bias[hv]);
        let decay = g.exp();

        let s_h = &mut ssm_state[hv * head_v_dim * head_v_dim..(hv + 1) * head_v_dim * head_v_dim];
        for j in 0..head_v_dim {
            let row = &mut s_h[j * head_v_dim..(j + 1) * head_v_dim];
            let mut dot = 0.0f32;
            for i in 0..head_v_dim {
                row[i] *= decay;
                dot += row[i] * k_h[i];
            }
            let delta = (v_h[j] - dot) * beta;
            let mut out_j = 0.0f32;
            for i in 0..head_v_dim {
                row[i] += k_h[i] * delta;
                out_j += row[i] * q_h[i];
            }
            head_raw[j] = out_j * scale;
        }

        rmsnorm(&mut head_normed, &head_raw, ssm_norm, eps)?;
        let z_h = &z[hv * head_v_dim..(hv + 1) * head_v_dim];
        let out_h = &mut out_buf[hv * head_v_dim..(hv + 1) * head_v_dim];
        for j in 0..head_v_dim {
            out_h[j] = head_normed[j] * silu_f32(z_h[j]);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_gated_q_separates_query_and_gate_per_head() {
        // 2 heads, head_dim = 2 => q_full has 8 elements [q00, q01, g00, g01, q10, q11, g10, g11]
        let q_full = [1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
        let mut q = [0.0; 4];
        let mut gate = [0.0; 4];
        split_gated_q(&q_full, &mut q, &mut gate, 2, 2);
        assert_eq!(q, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(gate, [10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn deltanet_step_updates_states_and_outputs_finite_values() {
        let d_conv = 4;
        let head_k_dim = 4;
        let num_k_heads = 1;
        let head_v_dim = 4;
        let num_v_heads = 2;
        let conv_channels = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads; // 16
        let value_dim = head_v_dim * num_v_heads; // 8

        let qkv_mixed = vec![0.5f32; conv_channels];
        let z = vec![0.25f32; value_dim];
        let beta_raw = vec![0.1f32; num_v_heads];
        let alpha_raw = vec![0.2f32; num_v_heads];
        let conv_w = vec![0.1f32; conv_channels * d_conv];
        let dt_bias = vec![0.0f32; num_v_heads];
        let ssm_a = vec![-0.5f32; num_v_heads];
        let ssm_norm = vec![1.0f32; head_v_dim];

        let mut conv_state = vec![0.0f32; (d_conv - 1) * conv_channels];
        let mut ssm_state = vec![0.0f32; num_v_heads * head_v_dim * head_v_dim];
        let mut conv_out_buf = vec![0.0f32; conv_channels];
        let mut out_buf = vec![0.0f32; value_dim];

        deltanet_step(
            &qkv_mixed,
            &z,
            &beta_raw,
            &alpha_raw,
            &conv_w,
            &dt_bias,
            &ssm_a,
            &ssm_norm,
            &mut conv_state,
            &mut ssm_state,
            &mut conv_out_buf,
            &mut out_buf,
            d_conv,
            head_k_dim,
            num_k_heads,
            head_v_dim,
            num_v_heads,
            1e-6,
        )
        .expect("deltanet_step should succeed");

        assert!(out_buf.iter().all(|v| v.is_finite() && *v != 0.0));
        assert!(conv_state.iter().any(|&v| v != 0.0));
        assert!(ssm_state.iter().any(|&v| v != 0.0));
    }
}
