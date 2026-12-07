/// Sampling hyperparameters for token generation.
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            seed: 42,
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
        Self {
            cfg,
            rng_state: cfg.seed.max(1),
            candidates: Vec::new(),
        }
    }

    /// Samples the next token ID from `logits` (mutated in-place).
    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }

        if (self.cfg.repeat_penalty - 1.0).abs() > f32::EPSILON {
            let window = recent_tokens.len().min(64);
            for &tok in &recent_tokens[recent_tokens.len() - window..] {
                if let Some(l) = logits.get_mut(tok as usize) {
                    if *l > 0.0 {
                        *l /= self.cfg.repeat_penalty;
                    } else {
                        *l *= self.cfg.repeat_penalty;
                    }
                }
            }
        }

        if self.cfg.temperature <= 0.0 {
            return argmax(logits);
        }

        let inv_temp = 1.0 / self.cfg.temperature;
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
            for (_, l) in &mut self.candidates {
                *l *= inv_temp;
            }
        } else {
            self.candidates
                .extend(logits.iter().enumerate().map(|(i, &l)| (i, l * inv_temp)));
            self.candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        }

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
            let new_sum: f32 = self.candidates.iter().map(|(_, p)| *p).sum();
            if new_sum > 0.0 {
                for (_, p) in &mut self.candidates {
                    *p /= new_sum;
                }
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
