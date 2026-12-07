use std::collections::HashMap;

use crate::sampler::{Sampler, SamplerConfig};

/// Zero-model lossless drafter using prompt/history n-gram suffix matching
/// and a confidence-filtered online n-gram transition cache (Prompt Lookup Decoding).
#[derive(Debug, Default)]
pub struct NgramDrafter {
    /// Maps `(t_{i-2}, t_{i-1})` to `(predicted_next, repeated_confidence_count)`.
    bigram_next: HashMap<u64, (u32, u16)>,
    /// Maps 3-token hash `(t_{i-3}, t_{i-2}, t_{i-1})` to `(predicted_next, confidence)`.
    trigram_next: HashMap<u64, (u32, u16)>,
    indexed_len: usize,
}

impl NgramDrafter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Indexes any newly added tokens from `history` into the n-gram transition tables.
    pub fn observe(&mut self, history: &[u32]) {
        if history.len() <= self.indexed_len {
            return;
        }
        let start = self.indexed_len.saturating_sub(3);
        for i in start..history.len() {
            if i >= 2 {
                let k2 = pack2(history[i - 2], history[i - 1]);
                self.bigram_next
                    .entry(k2)
                    .and_modify(|(tok, cnt)| {
                        if *tok == history[i] {
                            *cnt = cnt.saturating_add(1);
                        } else {
                            *tok = history[i];
                            *cnt = 1;
                        }
                    })
                    .or_insert((history[i], 1));
            }
            if i >= 3 {
                let k3 = hash3(history[i - 3], history[i - 2], history[i - 1]);
                self.trigram_next
                    .entry(k3)
                    .and_modify(|(tok, cnt)| {
                        if *tok == history[i] {
                            *cnt = cnt.saturating_add(1);
                        } else {
                            *tok = history[i];
                            *cnt = 1;
                        }
                    })
                    .or_insert((history[i], 1));
            }
        }
        self.indexed_len = history.len();
    }

    /// Proposes up to `max_draft` candidate continuation tokens based on `history`.
    ///
    /// Uses exact 4-gram / 3-gram suffix matching first, then high-confidence
    /// (repeated >= 2x) online trigram/bigram transitions.
    pub fn draft(&mut self, history: &[u32], max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || history.len() < 4 {
            return Vec::new();
        }
        self.observe(history);

        // 1. Direct suffix search in recent history (longest n-gram match: 4, 3).
        for ngram in [4usize, 3] {
            if history.len() <= ngram {
                continue;
            }
            let needle = &history[history.len() - ngram..];
            let search_end = history.len() - ngram;
            if let Some(pos) = history[..search_end]
                .windows(ngram)
                .rposition(|w| w == needle)
            {
                let start = pos + ngram;
                let end = (start + max_draft).min(history.len() - 1);
                if start < end {
                    return history[start..end].to_vec();
                }
            }
        }

        // 2. Confidence-filtered online trigram / bigram transitions (only when seen >= 2x).
        let mut out = Vec::with_capacity(max_draft.min(4));
        let mut ctx = [
            history[history.len() - 3],
            history[history.len() - 2],
            history[history.len() - 1],
        ];
        for _ in 0..max_draft.min(4) {
            let k3 = hash3(ctx[0], ctx[1], ctx[2]);
            let next = self
                .trigram_next
                .get(&k3)
                .filter(|(_, c)| *c >= 2)
                .map(|(t, _)| *t)
                .or_else(|| {
                    let k2 = pack2(ctx[1], ctx[2]);
                    self.bigram_next
                        .get(&k2)
                        .filter(|(_, c)| *c >= 2)
                        .map(|(t, _)| *t)
                });
            match next {
                Some(tok) => {
                    out.push(tok);
                    ctx = [ctx[1], ctx[2], tok];
                }
                None => break,
            }
        }
        out
    }

    pub fn reset(&mut self) {
        self.bigram_next.clear();
        self.trigram_next.clear();
        self.indexed_len = 0;
    }
}

/// Verifies a single deterministic draft token `draft_tok` against target `logits`
/// while preserving the exact target distribution (lossless speculative sampling).
///
/// Returns `true` if `draft_tok` is accepted. If rejected, `logits` is adjusted
/// in-place (for `temperature > 0`) so sampling from `logits` yields the exact
/// residual distribution `(p_target - p_draft)+`.
pub fn verify_deterministic_draft(
    logits: &mut [f32],
    draft_tok: u32,
    sampler_cfg: SamplerConfig,
    sampler: &mut Sampler,
    recent_tokens: &[u32],
) -> bool {
    let tid = draft_tok as usize;
    if tid >= logits.len() {
        return false;
    }

    // Apply repeat penalty identically to `Sampler::sample` so verification matches.
    if (sampler_cfg.repeat_penalty - 1.0).abs() > f32::EPSILON {
        let window = recent_tokens.len().min(64);
        for &tok in &recent_tokens[recent_tokens.len() - window..] {
            if let Some(l) = logits.get_mut(tok as usize) {
                if *l > 0.0 {
                    *l /= sampler_cfg.repeat_penalty;
                } else {
                    *l *= sampler_cfg.repeat_penalty;
                }
            }
        }
    }

    if sampler_cfg.temperature <= 0.0 {
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        return best == tid;
    }

    // Compute exact target probability p(draft_tok) under temperature scaling.
    let inv_temp = 1.0 / sampler_cfg.temperature;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f32;
    for &l in logits.iter() {
        sum_exp += ((l - max_l) * inv_temp).exp();
    }
    let p_draft = ((logits[tid] - max_l) * inv_temp).exp() / sum_exp.max(1e-12);
    let r = sampler.next_f32_unit();
    if r < p_draft {
        return true;
    }
    // Rejected: since deterministic draft had p_draft_model(draft_tok) = 1.0,
    // (p_target - p_draft_model)+ zeroes out `draft_tok`.
    logits[tid] = f32::NEG_INFINITY;
    false
}

#[inline]
fn pack2(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | (b as u64)
}

#[inline]
fn hash3(a: u32, b: u32, c: u32) -> u64 {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = h.rotate_left(27) ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_drafter_matches_longest_suffix_and_continues() {
        let mut drafter = NgramDrafter::new();
        let history = vec![10, 20, 30, 40, 50, 60, 99, 10, 20, 30];
        let draft = drafter.draft(&history, 4);
        assert_eq!(draft, vec![40, 50, 60, 99]);
    }

    #[test]
    fn verify_deterministic_draft_greedy_is_exact() {
        let mut logits = vec![0.1, 2.5, 0.3, -1.0];
        let cfg = SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..SamplerConfig::default()
        };
        let mut sampler = Sampler::new(cfg);
        assert!(verify_deterministic_draft(
            &mut logits.clone(),
            1,
            cfg,
            &mut sampler,
            &[]
        ));
        assert!(!verify_deterministic_draft(
            &mut logits,
            2,
            cfg,
            &mut sampler,
            &[]
        ));
    }
}
