use piston_gguf::{GgufFile, MetadataValue};

use crate::error::EngineError;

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
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub rope_attn_factor: f32,
    pub rope_orig_context_length: usize,
    pub rms_norm_eps: f32,
    pub neox_rope: bool,
    pub expert_count: usize,
    pub expert_used_count: usize,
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

        let block_count = get_u64("block_count")
            .ok_or_else(|| EngineError::MissingMetadata(format!("{arch}.block_count")))?
            as usize;
        let embedding_length = get_u64("embedding_length")
            .ok_or_else(|| EngineError::MissingMetadata(format!("{arch}.embedding_length")))?
            as usize;
        let head_count = get_u64("attention.head_count")
            .ok_or_else(|| EngineError::MissingMetadata(format!("{arch}.attention.head_count")))?
            as usize;
        let head_count_kv =
            get_u64("attention.head_count_kv").unwrap_or(head_count as u64) as usize;

        let head_dim = get_u64("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| embedding_length / head_count.max(1));

        let feed_forward_length = get_u64("feed_forward_length")
            .map(|v| v as usize)
            .unwrap_or(embedding_length * 4);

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
        let rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);

        let vocab_size = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array_len)
            .or_else(|| get_u64("vocab_size").map(|v| v as usize))
            .ok_or_else(|| EngineError::MissingMetadata("tokenizer.ggml.tokens".into()))?;

        let expert_count = get_u64("expert_count").unwrap_or(0) as usize;
        let expert_used_count = get_u64("expert_used_count").unwrap_or(0) as usize;

        // NeoX / split-half RoPE is used by Qwen/Phi/Gemma/GPT-NeoX families,
        // whereas classic LLaMA uses interleaved pairs.
        let neox_rope = !matches!(arch.as_str(), "llama" | "mistral");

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
            rope_dim,
            rope_freq_base,
            rope_freq_scale,
            rope_attn_factor,
            rope_orig_context_length,
            rms_norm_eps,
            neox_rope,
            expert_count,
            expert_used_count,
        })
    }

    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }
}
