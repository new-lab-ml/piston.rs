use piston_gguf::{GgufFile, MetadataValue};

use crate::error::EngineError;

/// Activation function used in feed-forward layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnActivation {
    Silu,
    Gelu,
}

/// Architecture-agnostic transformer configuration parsed from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub vocab_size: usize,
    pub context_length: usize,
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub value_dim_head: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub rope_attn_factor: f32,
    pub rope_orig_context_length: usize,
    pub rms_norm_eps: f32,
    pub neox_rope: bool,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub embed_scale: f32,
    pub attn_logit_softcap: f32,
    pub final_logit_softcap: f32,
    pub ffn_activation: FfnActivation,
    pub sliding_window: usize,
    pub ssm_d_conv: usize,
    pub ssm_d_inner: usize,
    pub ssm_d_state: usize,
    pub ssm_dt_rank: usize,
    pub ssm_n_group: usize,
    pub recurrent_layers: Vec<bool>,
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub ple_layers: Vec<bool>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_n_heads: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_head_dim: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
}

impl ModelConfig {
    /// Extracts model hyperparameters from GGUF metadata without hardcoding model names.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, EngineError> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            .ok_or_else(|| EngineError::MissingMetadata("general.architecture".into()))?
            .to_string();

        // Fail fast with an actionable message for architectures with fundamentally
        // different graph topologies not yet implemented in piston-engine.
        match arch.as_str() {
            "mamba" | "mamba2" | "rwkv6" | "rwkv6qwen2" | "rwkv7" => {
                return Err(EngineError::UnsupportedArchitecture {
                    arch,
                    reason: "pure state-space / RWKV architectures are not yet supported".into(),
                });
            }
            "bert" | "nomic-bert" | "jina-bert-v2" => {
                return Err(EngineError::UnsupportedArchitecture {
                    arch,
                    reason: "encoder-only embedding models are not supported for causal generation"
                        .into(),
                });
            }
            _ => {}
        }

        let get_u64 = |suffix: &str| -> Option<u64> {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(MetadataValue::as_u64)
        };
        let get_f32 = |suffix: &str| -> Option<f32> {
            match gguf.metadata.get(&format!("{arch}.{suffix}")) {
                Some(MetadataValue::Float32(v)) => Some(*v),
                Some(MetadataValue::Float64(v)) => Some(*v as f32),
                _ => None,
            }
        };

        let total_blocks = get_u64("block_count")
            .ok_or_else(|| EngineError::MissingMetadata(format!("{arch}.block_count")))?
            as usize;
        let nextn_layers = get_u64("nextn_predict_layers").unwrap_or(0) as usize;
        let block_count = total_blocks.saturating_sub(nextn_layers);
        let embedding_length = get_u64("embedding_length")
            .ok_or_else(|| EngineError::MissingMetadata(format!("{arch}.embedding_length")))?
            as usize;
        let head_count = get_u64("attention.head_count")
            .ok_or_else(|| EngineError::MissingMetadata(format!("{arch}.attention.head_count")))?
            as usize;
        let head_count_kv =
            get_u64("attention.head_count_kv").unwrap_or(head_count as u64) as usize;

        if block_count == 0 || embedding_length == 0 || head_count == 0 || head_count_kv == 0 {
            return Err(EngineError::InvalidConfig(format!(
                "zero dimension in model '{arch}': blocks={block_count}, embd={embedding_length}, heads={head_count}, kv_heads={head_count_kv}"
            )));
        }
        if !head_count.is_multiple_of(head_count_kv) {
            return Err(EngineError::InvalidConfig(format!(
                "head_count ({head_count}) must be divisible by head_count_kv ({head_count_kv})"
            )));
        }

        let head_dim = get_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| embedding_length / head_count);
        let value_dim_head = get_u64("attention.value_length")
            .map(|v| v as usize)
            .unwrap_or(head_dim);

        let expert_ff_len = get_u64("expert_feed_forward_length").unwrap_or(0) as usize;
        let shared_ff_len = get_u64("expert_shared_feed_forward_length").unwrap_or(0) as usize;
        let feed_forward_length = get_u64("feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                if expert_ff_len > 0 || shared_ff_len > 0 {
                    expert_ff_len.max(shared_ff_len)
                } else {
                    embedding_length * 4
                }
            });

        let context_length = get_u64("context_length").unwrap_or(4096) as usize;
        let rope_dim = get_u64("rope.dimension_count")
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let rope_freq_base = get_f32("rope.freq_base").unwrap_or(10_000.0);
        let rope_freq_scale = get_f32("rope.scaling.factor")
            .filter(|&s| s > 0.0)
            .map(|s| 1.0 / s)
            .unwrap_or(1.0);
        let rope_attn_factor = get_f32("rope.scaling.attn_factor").unwrap_or(1.0);
        let rope_orig_context_length = get_u64("rope.scaling.original_context_length")
            .map(|v| v as usize)
            .unwrap_or(context_length);
        let rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon")
            .or_else(|| get_f32("attention.layer_norm_epsilon"))
            .unwrap_or(1e-5);

        let vocab_size = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array_len)
            .or_else(|| get_u64("vocab_size").map(|v| v as usize))
            .ok_or_else(|| EngineError::MissingMetadata("tokenizer.ggml.tokens".into()))?;
        if vocab_size == 0 {
            return Err(EngineError::InvalidConfig(
                "vocab_size must be non-zero".into(),
            ));
        }

        let expert_count = get_u64("expert_count").unwrap_or(0) as usize;
        let expert_used_count = get_u64("expert_used_count").unwrap_or(0) as usize;

        // NeoX / split-half RoPE is used by Qwen/Phi/Gemma/GPT-NeoX/Falcon/StarCoder2,
        // whereas classic LLaMA/Mistral/InternLM2/Baichuan use interleaved pairs.
        let neox_rope = !matches!(
            arch.as_str(),
            "llama" | "mistral" | "internlm2" | "baichuan"
        );

        let embed_scale = if matches!(arch.as_str(), "gemma" | "gemma2" | "gemma3" | "gemma3n") {
            (embedding_length as f32).sqrt()
        } else {
            1.0
        };
        let attn_logit_softcap = get_f32("attn_logit_softcap").unwrap_or(0.0);
        let final_logit_softcap = get_f32("final_logit_softcap").unwrap_or(0.0);
        let ffn_activation = if matches!(
            arch.as_str(),
            "gemma" | "gemma2" | "gemma3" | "gemma3n" | "phi2" | "gpt2" | "falcon" | "starcoder2"
        ) {
            FfnActivation::Gelu
        } else {
            FfnActivation::Silu
        };
        let sliding_window = get_u64("attention.sliding_window").unwrap_or(0) as usize;

        let ssm_d_conv = get_u64("ssm.conv_kernel").unwrap_or(0) as usize;
        let ssm_d_inner = get_u64("ssm.inner_size").unwrap_or(0) as usize;
        let ssm_d_state = get_u64("ssm.state_size").unwrap_or(0) as usize;
        let ssm_dt_rank = get_u64("ssm.time_step_rank").unwrap_or(0) as usize;
        let ssm_n_group = get_u64("ssm.group_count").unwrap_or(0) as usize;

        let recurrent_layers = if let Some(MetadataValue::Array(arr)) = gguf
            .metadata
            .get(&format!("{arch}.attention.recurrent_layers"))
        {
            (0..block_count)
                .map(|i| match arr.get(i) {
                    Some(MetadataValue::Bool(b)) => *b,
                    Some(v) => v.as_u64().is_some_and(|n| n != 0),
                    None => false,
                })
                .collect()
        } else if ssm_d_inner > 0 {
            let interval = get_u64("full_attention_interval").unwrap_or(4).max(1) as usize;
            (0..block_count)
                .map(|i| !(i + 1).is_multiple_of(interval))
                .collect()
        } else {
            vec![false; block_count]
        };

        let hc_mult = get_u64("hyper_connection.count").unwrap_or(0) as usize;
        let hc_low_rank = get_u64("hyper_connection.low_rank").unwrap_or(0) as usize;

        let get_u64_arr = |suffix: &str| -> Vec<u64> {
            match gguf.metadata.get(&format!("{arch}.{suffix}")) {
                Some(MetadataValue::Array(items)) => {
                    items.iter().filter_map(MetadataValue::as_u64).collect()
                }
                _ => Vec::new(),
            }
        };
        let mut ple_layers = vec![false; block_count];
        for idx in get_u64_arr("ple.layers") {
            let i = idx as usize;
            if i < block_count {
                ple_layers[i] = true;
            }
        }
        let ple_ngram_size = get_u64("ple.ngram_size").unwrap_or(0) as usize;
        let ple_heads_per_ngram = get_u64("ple.heads_per_ngram").unwrap_or(0) as usize;
        let ple_n_heads = ple_ngram_size.saturating_sub(1) * ple_heads_per_ngram;
        let ple_conv_kernel = get_u64("ple.conv_kernel").unwrap_or(0) as usize;
        let ple_eos_token_id = get_u64("ple.eos_token_id").unwrap_or(0) as u32;
        let ple_head_dim = get_u64("embedding_length_per_layer_input").unwrap_or(0) as usize;
        let ple_layer_multipliers = get_u64_arr("ple.layer_multipliers");
        let ple_head_offsets = get_u64_arr("ple.head_offsets");
        let ple_head_vocab_sizes = get_u64_arr("ple.head_vocab_sizes");

        Ok(Self {
            architecture: arch,
            vocab_size,
            context_length,
            block_count,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim,
            value_dim_head,
            rope_dim,
            rope_freq_base,
            rope_freq_scale,
            rope_attn_factor,
            rope_orig_context_length,
            rms_norm_eps,
            neox_rope,
            expert_count,
            expert_used_count,
            embed_scale,
            attn_logit_softcap,
            final_logit_softcap,
            ffn_activation,
            sliding_window,
            ssm_d_conv,
            ssm_d_inner,
            ssm_d_state,
            ssm_dt_rank,
            ssm_n_group,
            recurrent_layers,
            hc_mult,
            hc_low_rank,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_head_dim,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        })
    }

    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }

    pub fn is_recurrent_layer(&self, layer: usize) -> bool {
        self.recurrent_layers.get(layer).copied().unwrap_or(false)
    }

    pub fn has_recurrent_layers(&self) -> bool {
        self.recurrent_layers.iter().any(|&r| r)
    }

    pub fn is_hc(&self) -> bool {
        self.hc_mult > 1
    }

    pub fn is_ple_layer(&self, layer: usize) -> bool {
        self.ple_layers.get(layer).copied().unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn make_synthetic_gguf(arch: &str, extra: impl FnOnce(&mut Vec<u8>, u64) -> u64) -> GgufFile {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        let kv_count_pos = buf.len();
        buf.extend_from_slice(&0u64.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", arch);
        push_kv_u32(&mut buf, &format!("{arch}.block_count"), 8);
        push_kv_u32(&mut buf, &format!("{arch}.embedding_length"), 512);
        push_kv_u32(&mut buf, &format!("{arch}.attention.head_count"), 8);
        push_kv_u32(&mut buf, &format!("{arch}.attention.head_count_kv"), 2);
        push_kv_u32(&mut buf, &format!("{arch}.vocab_size"), 1024);

        let kv_count = extra(&mut buf, 6);
        buf[kv_count_pos..kv_count_pos + 8].copy_from_slice(&kv_count.to_le_bytes());
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        GgufFile::from_bytes(buf).expect("valid synthetic GGUF")
    }

    #[test]
    fn parses_qwen35_hybrid_recurrent_layers() {
        let gguf = make_synthetic_gguf("qwen35", |buf, mut count| {
            push_kv_u32(buf, "qwen35.ssm.conv_kernel", 4);
            push_kv_u32(buf, "qwen35.ssm.inner_size", 512);
            push_kv_u32(buf, "qwen35.ssm.state_size", 64);
            push_kv_u32(buf, "qwen35.ssm.time_step_rank", 8);
            push_kv_u32(buf, "qwen35.ssm.group_count", 4);
            push_kv_u32(buf, "qwen35.full_attention_interval", 4);
            count += 6;
            count
        });

        let cfg = ModelConfig::from_gguf(&gguf).expect("should parse qwen35 config");
        assert!(cfg.has_recurrent_layers());
        assert_eq!(
            cfg.recurrent_layers,
            vec![true, true, true, false, true, true, true, false]
        );
    }

    #[test]
    fn rejects_unsupported_architecture_with_clear_error() {
        let gguf = make_synthetic_gguf("mamba", |_, count| count);
        let err = ModelConfig::from_gguf(&gguf).unwrap_err();
        assert!(matches!(
            err,
            EngineError::UnsupportedArchitecture { ref arch, .. } if arch == "mamba"
        ));
    }

    #[test]
    fn rejects_non_divisible_kv_heads() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());
        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "llama.block_count", 2);
        push_kv_u32(&mut buf, "llama.embedding_length", 256);
        push_kv_u32(&mut buf, "llama.attention.head_count", 8);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", 3);
        push_kv_u32(&mut buf, "llama.vocab_size", 100);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let gguf = GgufFile::from_bytes(buf).expect("valid synthetic GGUF");
        let err = ModelConfig::from_gguf(&gguf).unwrap_err();
        assert!(matches!(err, EngineError::InvalidConfig(_)));
    }
}
