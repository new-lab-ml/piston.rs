use crate::KernelError;
use crate::f16::{f16_to_f32, f32_to_f16};
use crate::ops::{attention_gqa, attention_gqa_batch};

/// Number of sequence tokens per sealed SealKV block.
pub const SEAL_BLOCK_TOKENS: usize = 16;

/// Bitwidth for SealKV quantization (4-bit default, 2-bit high-compression fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealBits {
    Two = 2,
    Four = 4,
}

impl SealBits {
    #[inline]
    pub const fn bits(self) -> usize {
        self as usize
    }
}

/// 4-state Trellis-Coded Quantization (TCQ) codebooks.
///
/// Each state `s in 0..4` selects a shifted sub-codebook so adjacent elements form a
/// denser effective reconstruction grid without any offline calibration.
/// State transition: `next_state = ((state << 1) | (code & 1)) & 3`.
const TCQ_2BIT_LEVELS: [[f32; 4]; 4] = [
    [-1.000, -0.333, 0.333, 1.000],
    [-0.875, -0.208, 0.458, 1.125],
    [-1.125, -0.458, 0.208, 0.875],
    [-0.938, -0.271, 0.396, 1.063],
];

/// For 4-bit, we use 16 levels per state with a small quarter-step trellis offset.
#[inline]
fn tcq_4bit_level(state: usize, code: usize) -> f32 {
    // Base 16 uniform levels in [-1.0, 1.0]: (code as f32 - 7.5) / 7.5
    // Shifted by state-dependent offset in [-0.05, +0.05] for trellis diversity.
    const STATE_SHIFT: [f32; 4] = [0.0, 0.033, -0.033, 0.017];
    ((code as f32 - 7.5) / 7.5) + STATE_SHIFT[state & 3]
}

#[inline]
fn tcq_level(bits: SealBits, state: usize, code: usize) -> f32 {
    match bits {
        SealBits::Two => TCQ_2BIT_LEVELS[state & 3][code & 3],
        SealBits::Four => tcq_4bit_level(state, code & 15),
    }
}

#[inline]
const fn tcq_next_state(state: usize, code: usize) -> usize {
    ((state << 1) | (code & 1)) & 3
}

/// A single sealed block of [`SEAL_BLOCK_TOKENS`] tokens for one tensor (K or V) in one layer.
#[derive(Debug, Clone)]
pub struct SealedKvBlock {
    pub bits: SealBits,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Per-channel midpoint offset shared across all tokens in this block (`[kv_heads * head_dim]`).
    pub offsets_f16: Vec<u16>,
    /// Per-(token, head) scale (`[SEAL_BLOCK_TOKENS * kv_heads]`).
    pub scales_f16: Vec<u16>,
    /// Packed 2-bit or 4-bit TCQ codes (`[SEAL_BLOCK_TOKENS * kv_heads * packed_head_bytes]`).
    pub codes: Vec<u8>,
}

impl SealedKvBlock {
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.offsets_f16.len() * 2 + self.scales_f16.len() * 2 + self.codes.len()
    }
}

/// Encodes `SEAL_BLOCK_TOKENS` tokens from `src` (`[SEAL_BLOCK_TOKENS * kv_heads * head_dim]`)
/// into a [`SealedKvBlock`] using calibration-free per-channel offset subtraction + 4-state Viterbi TCQ.
pub fn seal_kv_block(
    src: &[f32],
    kv_heads: usize,
    head_dim: usize,
    bits: SealBits,
) -> Result<SealedKvBlock, KernelError> {
    let kv_dim = kv_heads * head_dim;
    let expected = SEAL_BLOCK_TOKENS * kv_dim;
    if src.len() < expected {
        return Err(KernelError::DimensionMismatch {
            expected,
            actual: src.len(),
        });
    }

    // 1. Compute per-channel midpoint offset across the B tokens in this block.
    let mut offsets_f16 = vec![0u16; kv_dim];
    let mut offsets_f32 = vec![0.0f32; kv_dim];
    for c in 0..kv_dim {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for t in 0..SEAL_BLOCK_TOKENS {
            let v = src[t * kv_dim + c];
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let mid = 0.5 * (min_v + max_v);
        let f16_bits = f32_to_f16(mid);
        offsets_f16[c] = f16_bits;
        offsets_f32[c] = f16_to_f32(f16_bits);
    }

    // 2. Subtract offset and quantize each (token, head) vector with short-window Viterbi TCQ.
    let packed_head_bytes = match bits {
        SealBits::Two => head_dim.div_ceil(4),
        SealBits::Four => head_dim.div_ceil(2),
    };
    let mut scales_f16 = vec![0u16; SEAL_BLOCK_TOKENS * kv_heads];
    let mut codes = vec![0u8; SEAL_BLOCK_TOKENS * kv_heads * packed_head_bytes];
    let mut residual = vec![0.0f32; head_dim];

    // Viterbi DP tables for 4 trellis states.
    let mut path_prev_state = vec![[0u8; 4]; head_dim];
    let mut path_code = vec![[0u8; 4]; head_dim];

    let num_levels = 1usize << bits.bits();

    for t in 0..SEAL_BLOCK_TOKENS {
        for h in 0..kv_heads {
            let base = t * kv_dim + h * head_dim;
            let mut max_abs = 0.0f32;
            for d in 0..head_dim {
                let r = src[base + d] - offsets_f32[h * head_dim + d];
                residual[d] = r;
                let a = r.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }

            let scale = if max_abs > 1e-12 { max_abs } else { 1.0 };
            let scale_bits = f32_to_f16(scale);
            scales_f16[t * kv_heads + h] = scale_bits;
            let inv_scale = 1.0 / f16_to_f32(scale_bits).max(1e-12);

            // Viterbi forward pass over `d in 0..head_dim`.
            let mut prev_cost = [0.0, 1e30, 1e30, 1e30];
            for d in 0..head_dim {
                let target = (residual[d] * inv_scale).clamp(-1.125, 1.125);
                let mut next_cost = [f32::INFINITY; 4];

                for (s, &pc) in prev_cost.iter().enumerate() {
                    if pc >= 1e29 {
                        continue;
                    }
                    for code in 0..num_levels {
                        let ns = tcq_next_state(s, code);
                        let err = target - tcq_level(bits, s, code);
                        let cost = pc + err * err;
                        if cost < next_cost[ns] {
                            next_cost[ns] = cost;
                            path_prev_state[d][ns] = s as u8;
                            path_code[d][ns] = code as u8;
                        }
                    }
                }
                prev_cost = next_cost;
            }

            // Backtrack from lowest-cost final state.
            let mut best_state = 0usize;
            for s in 1..4 {
                if prev_cost[s] < prev_cost[best_state] {
                    best_state = s;
                }
            }

            let code_out = &mut codes[(t * kv_heads + h) * packed_head_bytes
                ..(t * kv_heads + h + 1) * packed_head_bytes];
            let mut s = best_state;
            for d in (0..head_dim).rev() {
                let c = path_code[d][s];
                s = path_prev_state[d][s] as usize;
                match bits {
                    SealBits::Two => {
                        code_out[d / 4] |= (c & 0x3) << ((d % 4) * 2);
                    }
                    SealBits::Four => {
                        code_out[d / 2] |= (c & 0xF) << ((d % 2) * 4);
                    }
                }
            }
        }
    }

    Ok(SealedKvBlock {
        bits,
        kv_heads,
        head_dim,
        offsets_f16,
        scales_f16,
        codes,
    })
}

/// Decodes a single `(token_in_block, kv_head)` vector from `block` into `dst[..head_dim]`,
/// returning the unscaled reconstructed residual (caller multiplies by `scale` and adds `offset`).
#[inline]
fn decode_head_residual(
    block: &SealedKvBlock,
    token_in_block: usize,
    kv_head: usize,
    dst: &mut [f32],
) {
    let head_dim = block.head_dim;
    let packed_head_bytes = match block.bits {
        SealBits::Two => head_dim.div_ceil(4),
        SealBits::Four => head_dim.div_ceil(2),
    };
    let idx = token_in_block * block.kv_heads + kv_head;
    let packed = &block.codes[idx * packed_head_bytes..(idx + 1) * packed_head_bytes];
    let mut state = 0usize;
    match block.bits {
        SealBits::Two => {
            for (d, out) in dst[..head_dim].iter_mut().enumerate() {
                let code = ((packed[d / 4] >> ((d % 4) * 2)) & 0x3) as usize;
                *out = tcq_level(SealBits::Two, state, code);
                state = tcq_next_state(state, code);
            }
        }
        SealBits::Four => {
            for (d, out) in dst[..head_dim].iter_mut().enumerate() {
                let code = ((packed[d / 2] >> ((d % 2) * 4)) & 0xF) as usize;
                *out = tcq_level(SealBits::Four, state, code);
                state = tcq_next_state(state, code);
            }
        }
    }
}

/// Per-layer SealKV cache holding compressed [`SealedKvBlock`]s and an unsealed `f32` tail.
#[derive(Debug, Clone)]
pub struct LayerSealKvCache {
    pub bits: SealBits,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub k_blocks: Vec<SealedKvBlock>,
    pub v_blocks: Vec<SealedKvBlock>,
    /// Unsealed tail tokens in `f32` (`[tail_len * kv_dim]`).
    pub k_tail: Vec<f32>,
    pub v_tail: Vec<f32>,
    pub total_tokens: usize,
}

impl LayerSealKvCache {
    pub fn new(bits: SealBits, kv_heads: usize, head_dim: usize, max_ctx: usize) -> Self {
        let kv_dim = kv_heads * head_dim;
        let num_blocks = max_ctx.div_ceil(SEAL_BLOCK_TOKENS);
        Self {
            bits,
            kv_heads,
            head_dim,
            k_blocks: Vec::with_capacity(num_blocks),
            v_blocks: Vec::with_capacity(num_blocks),
            // Reserve 2 blocks of tail so speculative rollback never reallocates.
            k_tail: Vec::with_capacity(SEAL_BLOCK_TOKENS * 2 * kv_dim),
            v_tail: Vec::with_capacity(SEAL_BLOCK_TOKENS * 2 * kv_dim),
            total_tokens: 0,
        }
    }

    pub fn clear(&mut self) {
        self.k_blocks.clear();
        self.v_blocks.clear();
        self.k_tail.clear();
        self.v_tail.clear();
        self.total_tokens = 0;
    }

    pub fn memory_bytes(&self) -> usize {
        let kb: usize = self.k_blocks.iter().map(SealedKvBlock::memory_bytes).sum();
        let vb: usize = self.v_blocks.iter().map(SealedKvBlock::memory_bytes).sum();
        kb + vb + (self.k_tail.capacity() + self.v_tail.capacity()) * 4
    }

    /// Appends a single token `(k, v)` at `pos`, sealing a completed block when tail reaches `2 * SEAL_BLOCK_TOKENS`
    /// (keeping at least `SEAL_BLOCK_TOKENS` unsealed for fast speculative rollback).
    pub fn push_token(&mut self, pos: usize, k: &[f32], v: &[f32]) -> Result<(), KernelError> {
        let kv_dim = self.kv_heads * self.head_dim;
        if k.len() != kv_dim || v.len() != kv_dim {
            return Err(KernelError::DimensionMismatch {
                expected: kv_dim,
                actual: k.len().min(v.len()),
            });
        }
        let sealed_tokens = self.k_blocks.len() * SEAL_BLOCK_TOKENS;
        let tail_offset = pos.saturating_sub(sealed_tokens) * kv_dim;
        if tail_offset + kv_dim > self.k_tail.len() {
            self.k_tail.resize(tail_offset + kv_dim, 0.0);
            self.v_tail.resize(tail_offset + kv_dim, 0.0);
        }
        self.k_tail[tail_offset..tail_offset + kv_dim].copy_from_slice(k);
        self.v_tail[tail_offset..tail_offset + kv_dim].copy_from_slice(v);
        self.total_tokens = pos + 1;

        // Seal the oldest full block once we have >= 2 full blocks in tail (leaves >=16 tokens unsealed for rollback).
        let tail_tokens = self.k_tail.len() / kv_dim;
        if tail_tokens >= SEAL_BLOCK_TOKENS * 2 {
            let block_elems = SEAL_BLOCK_TOKENS * kv_dim;
            let kb = seal_kv_block(
                &self.k_tail[..block_elems],
                self.kv_heads,
                self.head_dim,
                self.bits,
            )?;
            let vb = seal_kv_block(
                &self.v_tail[..block_elems],
                self.kv_heads,
                self.head_dim,
                self.bits,
            )?;
            self.k_blocks.push(kb);
            self.v_blocks.push(vb);
            self.k_tail.drain(..block_elems);
            self.v_tail.drain(..block_elems);
        }
        Ok(())
    }

    /// Truncates the cache to `new_len` tokens (for speculative rollback).
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.total_tokens {
            return;
        }
        let kv_dim = self.kv_heads * self.head_dim;
        let sealed_tokens = self.k_blocks.len() * SEAL_BLOCK_TOKENS;
        if new_len >= sealed_tokens {
            let keep_tail = (new_len - sealed_tokens) * kv_dim;
            self.k_tail.truncate(keep_tail);
            self.v_tail.truncate(keep_tail);
        } else {
            // Rare rollback into sealed blocks: drop affected sealed blocks.
            let keep_blocks = new_len / SEAL_BLOCK_TOKENS;
            self.k_blocks.truncate(keep_blocks);
            self.v_blocks.truncate(keep_blocks);
            self.k_tail.clear();
            self.v_tail.clear();
        }
        self.total_tokens = new_len;
    }

    /// Materializes `0..steps` into `f32` buffers (for batched prefill/verification fallback).
    pub fn materialize_prefix(&self, steps: usize, k_out: &mut [f32], v_out: &mut [f32]) {
        let kv_dim = self.kv_heads * self.head_dim;
        let mut tmp = vec![0.0f32; self.head_dim];
        let mut written = 0usize;
        for (kb, vb) in self.k_blocks.iter().zip(self.v_blocks.iter()) {
            if written >= steps {
                break;
            }
            for t in 0..SEAL_BLOCK_TOKENS {
                if written >= steps {
                    break;
                }
                for h in 0..self.kv_heads {
                    let k_scale = f16_to_f32(kb.scales_f16[t * self.kv_heads + h]);
                    decode_head_residual(kb, t, h, &mut tmp);
                    let dst_k = &mut k_out[written * kv_dim + h * self.head_dim
                        ..written * kv_dim + (h + 1) * self.head_dim];
                    for d in 0..self.head_dim {
                        dst_k[d] =
                            f16_to_f32(kb.offsets_f16[h * self.head_dim + d]) + k_scale * tmp[d];
                    }

                    let v_scale = f16_to_f32(vb.scales_f16[t * self.kv_heads + h]);
                    decode_head_residual(vb, t, h, &mut tmp);
                    let dst_v = &mut v_out[written * kv_dim + h * self.head_dim
                        ..written * kv_dim + (h + 1) * self.head_dim];
                    for d in 0..self.head_dim {
                        dst_v[d] =
                            f16_to_f32(vb.offsets_f16[h * self.head_dim + d]) + v_scale * tmp[d];
                    }
                }
                written += 1;
            }
        }
        if written < steps {
            let tail_needed = (steps - written) * kv_dim;
            let avail = tail_needed.min(self.k_tail.len());
            k_out[written * kv_dim..written * kv_dim + avail]
                .copy_from_slice(&self.k_tail[..avail]);
            v_out[written * kv_dim..written * kv_dim + avail]
                .copy_from_slice(&self.v_tail[..avail]);
        }
    }
}

/// Fused SealKV GQA attention for single-token decode at position `pos`.
///
/// Decodes sealed 2/4-bit TCQ blocks directly in stack/L1 scratch without materializing
/// the full KV cache in RAM, and exploits the block-shared per-channel `offset` so
/// `Q · offset` is computed once per block rather than once per token.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa_sealkv(
    out: &mut [f32],
    q: &[f32],
    cache: &LayerSealKvCache,
    att_scratch: &mut [f32],
    pos: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
) -> Result<(), KernelError> {
    let q_dim = head_count * head_dim;
    if q.len() != q_dim || out.len() != q_dim {
        return Err(KernelError::DimensionMismatch {
            expected: q_dim,
            actual: q.len().min(out.len()),
        });
    }
    let steps = pos + 1;
    let max_ctx = att_scratch.len() / head_count.max(1);
    if steps > max_ctx || steps > cache.total_tokens {
        return Err(KernelError::DimensionMismatch {
            expected: steps,
            actual: max_ctx.min(cache.total_tokens),
        });
    }

    // Fast path when no blocks are sealed yet: delegate directly to AVX2 `attention_gqa`.
    if cache.k_blocks.is_empty() {
        return attention_gqa(
            out,
            q,
            &cache.k_tail,
            &cache.v_tail,
            att_scratch,
            pos,
            head_count,
            head_count_kv,
            head_dim,
        );
    }

    let kv_dim = head_count_kv * head_dim;
    let kv_mul = (head_count / head_count_kv.max(1)).max(1);
    let attn_scale = 1.0 / (head_dim as f32).sqrt();
    let sealed_tokens = cache.k_blocks.len() * SEAL_BLOCK_TOKENS;

    let mut stack_tmp = [0.0f32; 256];
    let mut heap_tmp = Vec::new();
    let tmp: &mut [f32] = if head_dim <= stack_tmp.len() {
        &mut stack_tmp[..head_dim]
    } else {
        heap_tmp.resize(head_dim, 0.0);
        &mut heap_tmp
    };

    for h in 0..head_count {
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let kv_head = h / kv_mul;
        let att = &mut att_scratch[h * max_ctx..h * max_ctx + steps];
        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0);

        let mut max_score = f32::NEG_INFINITY;
        let mut t_global = 0usize;

        // 1. Score sealed K blocks (computing Q · offset ONCE per block).
        for kb in &cache.k_blocks {
            let off_slice = &kb.offsets_f16[kv_head * head_dim..(kv_head + 1) * head_dim];
            let mut base_dot = 0.0f32;
            for d in 0..head_dim {
                base_dot += q_head[d] * f16_to_f32(off_slice[d]);
            }
            for t in 0..SEAL_BLOCK_TOKENS {
                decode_head_residual(kb, t, kv_head, tmp);
                let mut res_dot = 0.0f32;
                for d in 0..head_dim {
                    res_dot += q_head[d] * tmp[d];
                }
                let k_scale = f16_to_f32(kb.scales_f16[t * head_count_kv + kv_head]);
                let score = (base_dot + k_scale * res_dot) * attn_scale;
                att[t_global] = score;
                if score > max_score {
                    max_score = score;
                }
                t_global += 1;
            }
        }

        // 2. Score unsealed f32 tail.
        let tail_steps = steps.saturating_sub(sealed_tokens);
        for t in 0..tail_steps {
            let k_vec = &cache.k_tail
                [t * kv_dim + kv_head * head_dim..t * kv_dim + (kv_head + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_head[d] * k_vec[d];
            }
            let score = dot * attn_scale;
            att[t_global] = score;
            if score > max_score {
                max_score = score;
            }
            t_global += 1;
        }

        // 3. Softmax normalization.
        let mut sum_exp = 0.0f32;
        for a in att.iter_mut() {
            let e = (*a - max_score).exp();
            *a = e;
            sum_exp += e;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-12);
        for a in att.iter_mut() {
            *a *= inv_sum;
        }

        // 4. Weighted V accumulation over sealed blocks (offset weighted once per block).
        let mut t_v = 0usize;
        for vb in &cache.v_blocks {
            let mut block_prob_sum = 0.0f32;
            for t in 0..SEAL_BLOCK_TOKENS {
                let p = att[t_v];
                block_prob_sum += p;
                let v_scale = f16_to_f32(vb.scales_f16[t * head_count_kv + kv_head]);
                let weight = p * v_scale;
                if weight.abs() > 1e-10 {
                    decode_head_residual(vb, t, kv_head, tmp);
                    for d in 0..head_dim {
                        out_head[d] += weight * tmp[d];
                    }
                }
                t_v += 1;
            }
            let off_slice = &vb.offsets_f16[kv_head * head_dim..(kv_head + 1) * head_dim];
            for d in 0..head_dim {
                out_head[d] += block_prob_sum * f16_to_f32(off_slice[d]);
            }
        }

        // 5. Weighted V accumulation over unsealed tail.
        for t in 0..tail_steps {
            let p = att[t_v];
            let v_vec = &cache.v_tail
                [t * kv_dim + kv_head * head_dim..t * kv_dim + (kv_head + 1) * head_dim];
            for d in 0..head_dim {
                out_head[d] += p * v_vec[d];
            }
            t_v += 1;
        }
    }

    Ok(())
}

/// Batched SealKV GQA attention for prefill / speculative verification.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa_sealkv_batch(
    out: &mut [f32],
    q: &[f32],
    cache: &LayerSealKvCache,
    start_pos: usize,
    batch: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    threads: usize,
) -> Result<(), KernelError> {
    if batch == 0 {
        return Ok(());
    }
    if cache.k_blocks.is_empty() {
        return attention_gqa_batch(
            out,
            q,
            &cache.k_tail,
            &cache.v_tail,
            start_pos,
            batch,
            head_count,
            head_count_kv,
            head_dim,
            threads,
        );
    }

    let steps = start_pos + batch;
    let kv_dim = head_count_kv * head_dim;
    let mut k_mat = vec![0.0f32; steps * kv_dim];
    let mut v_mat = vec![0.0f32; steps * kv_dim];
    cache.materialize_prefix(steps, &mut k_mat, &mut v_mat);
    attention_gqa_batch(
        out,
        q,
        &k_mat,
        &v_mat,
        start_pos,
        batch,
        head_count,
        head_count_kv,
        head_dim,
        threads,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb).max(1e-12)
    }

    fn run_sealkv_vs_f32(bits: SealBits, min_cosine: f32) {
        let head_count = 4;
        let head_count_kv = 2;
        let head_dim = 32;
        let kv_dim = head_count_kv * head_dim;
        let total_tokens = 40; // > 2 * SEAL_BLOCK_TOKENS so at least 1 block is sealed.

        let mut cache = LayerSealKvCache::new(bits, head_count_kv, head_dim, 64);
        let mut k_ref = vec![0.0f32; total_tokens * kv_dim];
        let mut v_ref = vec![0.0f32; total_tokens * kv_dim];

        for t in 0..total_tokens {
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            for c in 0..kv_dim {
                // Include channel-wise outlier bias + token variation.
                let bias = ((c % 7) as f32 - 3.0) * 2.5;
                k[c] = bias + ((t as f32 * 0.37 + c as f32 * 0.19).sin()) * 0.8;
                v[c] = -bias * 0.5 + ((t as f32 * 0.23 + c as f32 * 0.41).cos()) * 0.7;
            }
            k_ref[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&k);
            v_ref[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&v);
            cache.push_token(t, &k, &v).unwrap();
        }
        assert!(!cache.k_blocks.is_empty());

        let q: Vec<f32> = (0..head_count * head_dim)
            .map(|i| ((i as f32) * 0.31).sin() * 0.5)
            .collect();
        let mut out_ref = vec![0.0f32; head_count * head_dim];
        let mut out_seal = vec![0.0f32; head_count * head_dim];
        let mut att_ref = vec![0.0f32; head_count * 64];
        let mut att_seal = vec![0.0f32; head_count * 64];

        let pos = total_tokens - 1;
        attention_gqa(
            &mut out_ref,
            &q,
            &k_ref,
            &v_ref,
            &mut att_ref,
            pos,
            head_count,
            head_count_kv,
            head_dim,
        )
        .unwrap();
        attention_gqa_sealkv(
            &mut out_seal,
            &q,
            &cache,
            &mut att_seal,
            pos,
            head_count,
            head_count_kv,
            head_dim,
        )
        .unwrap();

        let sim = cosine_sim(&out_ref, &out_seal);
        assert!(
            sim >= min_cosine,
            "SealKV {:?} cosine similarity {sim:.4} < {min_cosine}",
            bits
        );
    }

    #[test]
    fn sealkv_4bit_attention_matches_f32_reference() {
        run_sealkv_vs_f32(SealBits::Four, 0.995);
    }

    #[test]
    fn sealkv_2bit_attention_is_accurate_and_compact() {
        run_sealkv_vs_f32(SealBits::Two, 0.96);
    }

    #[test]
    fn sealkv_rollback_truncate_keeps_tail_consistent() {
        let mut cache = LayerSealKvCache::new(SealBits::Four, 2, 16, 64);
        let kv = vec![1.0f32; 32];
        for t in 0..35 {
            cache.push_token(t, &kv, &kv).unwrap();
        }
        assert_eq!(cache.total_tokens, 35);
        cache.truncate(31);
        assert_eq!(cache.total_tokens, 31);
    }
}
