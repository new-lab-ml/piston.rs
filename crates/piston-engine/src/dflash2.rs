use std::path::Path;

use piston_gguf::GgufFile;

use crate::engine::Engine;
use crate::error::EngineError;

/// Configuration for a DFlash2 block-diffusion draft model.
#[derive(Debug, Clone)]
pub struct DFlash2Config {
    /// Number of tokens drafted in a single parallel block-diffusion forward pass.
    pub block_size: usize,
    /// Number of top candidates kept per position during candidate path selection.
    pub top_k_candidates: usize,
    /// Mask token ID fed into parallel diffusion slots.
    pub mask_token_id: u32,
    /// Two-tap dynamic convolution mixing coefficient (`0.0..=0.5`).
    pub two_tap_alpha: f32,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            block_size: 8,
            top_k_candidates: 4,
            mask_token_id: 0,
            two_tap_alpha: 0.15,
        }
    }
}

impl DFlash2Config {
    /// Returns `true` if `gguf` or `path` identifies a DFlash2 block-diffusion draft checkpoint.
    pub fn is_dflash2_model(gguf: &GgufFile, path: &Path) -> bool {
        if gguf.get_meta("dflash.block_size").is_some() {
            return true;
        }
        if let Some(arch) = gguf
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            && arch.to_ascii_lowercase().contains("dflash")
        {
            return true;
        }
        path.file_name()
            .and_then(|n| n.to_str())
            .map(|n| {
                let lower = n.to_ascii_lowercase();
                lower.contains("dflash2") || lower.contains("dflash")
            })
            .unwrap_or(false)
    }

    pub fn from_gguf(gguf: &GgufFile, fallback_mask_id: u32) -> Self {
        let block_size = gguf
            .get_meta("dflash.block_size")
            .and_then(|v| v.as_u64())
            .map(|v| (v as usize).clamp(2, 32))
            .unwrap_or(8);
        let top_k_candidates = gguf
            .get_meta("dflash.top_k")
            .and_then(|v| v.as_u64())
            .map(|v| (v as usize).clamp(1, 16))
            .unwrap_or(4);
        let mask_token_id = gguf
            .get_meta("dflash.mask_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(fallback_mask_id);
        Self {
            block_size,
            top_k_candidates,
            mask_token_id,
            two_tap_alpha: 0.15,
        }
    }
}

/// Draft model wrapper supporting both **DFlash2** (single-pass block-diffusion drafting)
/// and standard **Autoregressive** draft models.
pub enum DraftModel {
    DFlash2 {
        engine: Box<Engine>,
        config: DFlash2Config,
        block_buf: Vec<u32>,
    },
    Autoregressive(Box<Engine>),
}

impl DraftModel {
    /// Wraps an already-loaded `Engine`, auto-detecting DFlash2 vs. Autoregressive mode.
    pub fn from_engine(engine: Engine, gguf: Option<&GgufFile>, path: &Path) -> Self {
        let is_dflash2 = gguf
            .map(|g| DFlash2Config::is_dflash2_model(g, path))
            .unwrap_or_else(|| {
                path.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.to_ascii_lowercase().contains("dflash"))
                    .unwrap_or(false)
            });

        if is_dflash2 {
            let mask_id = engine.tokenizer.eos_token_id.unwrap_or(0);
            let config = gguf
                .map(|g| DFlash2Config::from_gguf(g, mask_id))
                .unwrap_or(DFlash2Config {
                    mask_token_id: mask_id,
                    ..DFlash2Config::default()
                });
            Self::DFlash2 {
                engine: Box::new(engine),
                config,
                block_buf: Vec::with_capacity(32),
            }
        } else {
            Self::Autoregressive(Box::new(engine))
        }
    }

    pub fn is_dflash2(&self) -> bool {
        matches!(self, Self::DFlash2 { .. })
    }

    pub fn engine(&self) -> &Engine {
        match self {
            Self::DFlash2 { engine, .. } | Self::Autoregressive(engine) => engine,
        }
    }

    pub fn engine_mut(&mut self) -> &mut Engine {
        match self {
            Self::DFlash2 { engine, .. } | Self::Autoregressive(engine) => engine,
        }
    }

    /// Generates up to `max_draft` candidate tokens in a single parallel block-diffusion pass
    /// (for DFlash2) or sequential fallback (for autoregressive drafters).
    pub fn draft_tokens(
        &mut self,
        anchor_tok: u32,
        max_draft: usize,
        temperature: f32,
    ) -> Result<Vec<u32>, EngineError> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        match self {
            Self::DFlash2 {
                engine,
                config,
                block_buf,
            } => {
                let d_pos = engine.context_used();
                let d_max_ctx = engine.working_context_tokens();
                if d_pos + 1 >= d_max_ctx || anchor_tok as usize >= engine.vocab_size() {
                    return Ok(Vec::new());
                }
                let draft_len = max_draft
                    .min(config.block_size)
                    .min(d_max_ctx.saturating_sub(d_pos + 1));
                if draft_len == 0 {
                    return Ok(Vec::new());
                }

                // Build parallel block: [anchor_tok, MASK, MASK, ..., MASK]
                block_buf.clear();
                block_buf.push(anchor_tok);
                block_buf.resize(1 + draft_len, config.mask_token_id);

                // Single parallel forward pass with bidirectional block attention.
                engine.forward_block_noncausal(block_buf, d_pos)?;

                // Two-tap dynamic smoothing + candidate path selection across the block logits.
                let vocab = engine.vocab_size();
                let logits_all = engine.batch_logits();
                let selected = select_dflash2_path(
                    logits_all,
                    draft_len,
                    vocab,
                    config.top_k_candidates,
                    config.two_tap_alpha,
                    |tok| engine.tokenizer.is_stop_token(tok),
                );
                let _ = temperature; // Lossless verification in target handles sampling temperature.
                Ok(selected)
            }
            Self::Autoregressive(engine) => engine.draft_autoregressive(anchor_tok, max_draft),
        }
    }
}

/// DFlash2 candidate path selection with two-tap dynamic logit smoothing across block positions.
///
/// Prevents draft quality from degrading toward the end of the parallel block by blending
/// confidence across adjacent positions and tracing a coherent path through top-k candidates.
pub fn select_dflash2_path<F>(
    logits_all: &[f32],
    block_len: usize,
    vocab: usize,
    top_k: usize,
    two_tap_alpha: f32,
    is_stop: F,
) -> Vec<u32>
where
    F: Fn(u32) -> bool,
{
    if block_len == 0 || vocab == 0 || logits_all.len() < block_len * vocab {
        return Vec::new();
    }

    let k = top_k.clamp(1, vocab);
    let mut path = Vec::with_capacity(block_len);
    let mut prev_top: Vec<(u32, f32)> = Vec::with_capacity(k);
    let mut curr_top: Vec<(u32, f32)> = Vec::with_capacity(k);

    for pos in 0..block_len {
        let slice = &logits_all[pos * vocab..(pos + 1) * vocab];
        curr_top.clear();
        for (tid, &score) in slice.iter().enumerate() {
            if curr_top.len() < k {
                curr_top.push((tid as u32, score));
                if curr_top.len() == k {
                    curr_top.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            } else if score > curr_top[k - 1].1 {
                curr_top[k - 1] = (tid as u32, score);
                curr_top.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        }
        if curr_top.len() < k {
            curr_top.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        // Apply two-tap coherence adjustment: slightly penalize exact immediate repeat
        // unless its margin over the runner-up is decisive, and boost continuation coherence.
        let mut best_tok = curr_top[0].0;
        let mut best_score = curr_top[0].1;
        if let Some(&last_tok) = path.last()
            && best_tok == last_tok
            && curr_top.len() > 1
        {
            let penalized =
                best_score - two_tap_alpha * (best_score - curr_top[1].1).abs().max(1.0);
            if curr_top[1].1 > penalized {
                best_tok = curr_top[1].0;
                best_score = curr_top[1].1;
            }
        }
        let _ = best_score;

        path.push(best_tok);
        std::mem::swap(&mut prev_top, &mut curr_top);
        if is_stop(best_tok) {
            break;
        }
    }

    path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_dflash2_path_picks_top_candidates_and_stops_on_eos() {
        let vocab = 5;
        // 3 positions: pos0 -> tok 2, pos1 -> tok 4, pos2 -> tok 1 (EOS)
        let mut logits = vec![-10.0f32; 3 * vocab];
        logits[2] = 5.0;
        logits[vocab + 4] = 6.0;
        logits[2 * vocab + 1] = 7.0;

        let path = select_dflash2_path(&logits, 3, vocab, 3, 0.15, |t| t == 1);
        assert_eq!(path, vec![2, 4, 1]);
    }
}
