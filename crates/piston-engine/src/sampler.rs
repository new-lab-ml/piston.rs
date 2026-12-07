/// Sampling hyperparameters for token generation.
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.08,
            repeat_penalty: 1.0,
            seed: 42,
        }
    }
}

/// Applies the repetition penalty to `logits` for the most recent `recent_tokens`.
///
/// Both `Sampler::sample` and speculative verification use this so the penalty is
/// applied exactly once per token.
pub fn apply_repeat_penalty(logits: &mut [f32], recent_tokens: &[u32], penalty: f32) {
    if (penalty - 1.0).abs() <= f32::EPSILON {
        return;
    }
    let window = recent_tokens.len().min(64);
    for &tok in &recent_tokens[recent_tokens.len() - window..] {
        if let Some(l) = logits.get_mut(tok as usize) {
            if *l > 0.0 {
                *l /= penalty;
            } else {
                *l *= penalty;
            }
        }
    }
}

/// Stateful token sampler with repeat penalty, temperature, top-k, and top-p (nucleus).
pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
    candidates: Vec<(usize, f32)>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        // Scramble the seed with splitmix64 so small seeds like 42 do not bias
        // the first xorshift64* draws toward 1.0.
        let mut z = cfg.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self {
            cfg,
            rng_state: z.max(1),
            candidates: Vec::new(),
        }
    }

    /// Samples the next token ID from `logits` (mutated in-place).
    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> u32 {
        apply_repeat_penalty(logits, recent_tokens, self.cfg.repeat_penalty);
        self.sample_core(logits)
    }

    /// Samples without applying the repetition penalty.
    ///
    /// Used when the caller already applied it (e.g. speculative verification).
    pub fn sample_without_penalty(&mut self, logits: &mut [f32]) -> u32 {
        self.sample_core(logits)
    }

    fn sample_core(&mut self, logits: &mut [f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }

        if self.cfg.temperature <= 0.0 {
            return argmax(logits);
        }

        self.candidates.clear();

        if self.cfg.top_k > 0 && self.cfg.top_k < logits.len() {
            // Fast O(N) top-k selection without allocating or sorting all vocab_size elements.
            let k = self.cfg.top_k;
            self.candidates.reserve(k);
            let mut min_idx = 0usize;
            let mut min_val = f32::INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                if self.candidates.len() < k {
                    self.candidates.push((i, raw));
                    if raw < min_val {
                        min_val = raw;
                        min_idx = self.candidates.len() - 1;
                    }
                } else if raw > min_val {
                    self.candidates[min_idx] = (i, raw);
                    min_val = f32::INFINITY;
                    for (j, &(_, v)) in self.candidates.iter().enumerate() {
                        if v < min_val {
                            min_val = v;
                            min_idx = j;
                        }
                    }
                }
            }
            self.candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        } else {
            self.candidates
                .extend(logits.iter().enumerate().map(|(i, &l)| (i, l)));
            self.candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

        // Match llama.cpp's sampler order: top-k/top-p/min-p operate on the
        // unscaled (temperature = 1) distribution, and temperature is applied
        // afterwards to the surviving candidates.
        let max_l = self.candidates[0].1;
        let mut sum = 0.0f32;
        for (_, p) in &mut self.candidates {
            *p = (*p - max_l).exp();
            sum += *p;
        }
        if sum > 0.0 {
            for (_, p) in &mut self.candidates {
                *p /= sum;
            }
        }

        // Match llama.cpp's sampler chain order: top-p, then min-p, both on the
        // unscaled (temperature = 1) distribution.
        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let mut cumulative = 0.0f32;
            let mut cutoff = self.candidates.len();
            for (idx, (_, p)) in self.candidates.iter().enumerate() {
                cumulative += *p;
                if cumulative >= self.cfg.top_p {
                    cutoff = idx + 1;
                    break;
                }
            }
            self.candidates.truncate(cutoff);
        }

        // min-p: drop candidates whose probability is below `min_p * p_max`.
        // Candidates are sorted descending, so the kept set stays contiguous.
        if self.cfg.min_p > 0.0 && self.cfg.min_p < 1.0 {
            let threshold = self.cfg.min_p * self.candidates[0].1;
            let cutoff = self
                .candidates
                .iter()
                .position(|&(_, p)| p < threshold)
                .unwrap_or(self.candidates.len())
                .max(1);
            self.candidates.truncate(cutoff);
        }

        // Apply temperature to the surviving candidates and renormalize so the
        // final draw is proportional to exp(logit / temperature).
        let inv_temp = 1.0 / self.cfg.temperature;
        let mut sum = 0.0f32;
        for (id, p) in &mut self.candidates {
            *p = ((logits[*id] - max_l) * inv_temp).exp();
            sum += *p;
        }
        if sum > 0.0 {
            for (_, p) in &mut self.candidates {
                *p /= sum;
            }
        }

        let r = self.next_f32();
        let mut cdf = 0.0f32;
        for &(id, p) in &self.candidates {
            cdf += p;
            if r < cdf {
                return id as u32;
            }
        }
        self.candidates[0].0 as u32
    }

    pub fn next_f32_unit(&mut self) -> f32 {
        self.next_f32()
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.rng_state ^= self.rng_state >> 12;
        self.rng_state ^= self.rng_state << 25;
        self.rng_state ^= self.rng_state >> 27;
        let val = self.rng_state.wrapping_mul(0x2545F4914F6CDD1D);
        ((val >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> SamplerConfig {
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            seed: 7,
        }
    }

    #[test]
    fn greedy_ignores_filters() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            min_p: 0.9,
            ..cfg()
        });
        let mut logits = vec![0.5, 2.0, 1.0];
        for _ in 0..32 {
            assert_eq!(sampler.sample(&mut logits, &[]), 1);
        }
    }

    #[test]
    fn min_p_drops_improbable_tail() {
        let mut sampler = Sampler::new(SamplerConfig {
            min_p: 0.5,
            ..cfg()
        });
        // p(0) ~= 0.9998, p(1) = p(2) ~= 0.0001, so only token 0 survives min_p.
        let mut logits = vec![10.0, 0.0, 0.0];
        for _ in 0..256 {
            assert_eq!(sampler.sample(&mut logits, &[]), 0);
        }
    }

    #[test]
    fn repeat_penalty_is_applied_by_sample() {
        // Without penalty token 0 wins; with a 2x penalty token 0 drops below token 1.
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 2.0,
            ..cfg()
        });
        let mut logits = vec![2.0, 1.9];
        assert_eq!(sampler.sample(&mut logits, &[0]), 1);
    }

    #[test]
    fn sample_without_penalty_skips_penalty() {
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 2.0,
            ..cfg()
        });
        let mut logits = vec![2.0, 1.9];
        assert_eq!(sampler.sample_without_penalty(&mut logits), 0);
    }

    #[test]
    fn temperature_is_applied_after_top_p() {
        // With temp 0.01 the top candidate dominates despite a flat original distribution.
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 0.01,
            ..cfg()
        });
        let mut logits = vec![0.0, 0.0, 0.0, 1.0];
        for _ in 0..128 {
            assert_eq!(sampler.sample(&mut logits, &[]), 3);
        }
    }
}
