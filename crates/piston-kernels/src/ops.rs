use crate::error::KernelError;

/// Computes RMS normalization: `out[i] = (x[i] / rms) * weight[i]`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) -> Result<(), KernelError> {
    if out.len() != x.len() || weight.len() != x.len() {
        return Err(KernelError::DimensionMismatch {
            expected: x.len(),
            actual: out.len().min(weight.len()),
        });
    }
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime CPUID check guarantees AVX2 and FMA.
        unsafe { rmsnorm_avx2(out, x, weight, eps) };
        return Ok(());
    }
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = weight[i] * (inv_rms * x[i]);
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_avx2(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let chunks = x.len() / 8;
    for i in 0..chunks {
        // SAFETY: `i * 8 + 8 <= x.len()`.
        unsafe {
            let xv = _mm256_loadu_ps(x.as_ptr().add(i * 8));
            acc = _mm256_fmadd_ps(xv, xv, acc);
        }
    }
    let mut buf = [0.0f32; 8];
    // SAFETY: `buf` is 8 f32 elements on the stack.
    unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), acc) };
    let mut ss: f32 = buf.iter().sum();
    for &v in &x[chunks * 8..] {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    let v_inv = _mm256_set1_ps(inv_rms);
    for i in 0..chunks {
        // SAFETY: `i * 8 + 8 <= out.len() == x.len() == weight.len()`.
        unsafe {
            let xv = _mm256_loadu_ps(x.as_ptr().add(i * 8));
            let wv = _mm256_loadu_ps(weight.as_ptr().add(i * 8));
            let res = _mm256_mul_ps(wv, _mm256_mul_ps(v_inv, xv));
            _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), res);
        }
    }
    for i in (chunks * 8)..x.len() {
        out[i] = weight[i] * (inv_rms * x[i]);
    }
}

/// Applies Rotary Position Embedding (RoPE) in-place across `num_heads` heads of `head_dim`.
///
/// Supports both interleaved (`neox_style == false`, standard LLaMA) and split-half
/// (`neox_style == true`, Qwen/Phi/NeoX) layouts.
pub fn rope_inplace(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_freq_base: f32,
    rope_freq_scale: f32,
    neox_style: bool,
) -> Result<(), KernelError> {
    let expected = num_heads * head_dim;
    if vec.len() != expected || !head_dim.is_multiple_of(2) {
        return Err(KernelError::DimensionMismatch {
            expected,
            actual: vec.len(),
        });
    }
    let half = head_dim / 2;
    let pos_f = (pos as f32) * rope_freq_scale;
    let freq_step = rope_freq_base.powf(-2.0 / head_dim as f32);

    if neox_style {
        let mut freq = 1.0f32;
        for i in 0..half {
            let (sin, cos) = (pos_f * freq).sin_cos();
            freq *= freq_step;
            for h in 0..num_heads {
                let base = h * head_dim;
                let x0 = vec[base + i];
                let x1 = vec[base + i + half];
                vec[base + i] = x0 * cos - x1 * sin;
                vec[base + i + half] = x0 * sin + x1 * cos;
            }
        }
    } else {
        let mut freq = 1.0f32;
        for i in (0..head_dim).step_by(2) {
            let (sin, cos) = (pos_f * freq).sin_cos();
            freq *= freq_step;
            for h in 0..num_heads {
                let base = h * head_dim;
                let x0 = vec[base + i];
                let x1 = vec[base + i + 1];
                vec[base + i] = x0 * cos - x1 * sin;
                vec[base + i + 1] = x0 * sin + x1 * cos;
            }
        }
    }
    Ok(())
}

/// Numerically stable in-place softmax.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    for v in logits.iter_mut() {
        *v *= inv_sum;
    }
}

/// SwiGLU activation in-place: `gate[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_inplace(gate: &mut [f32], up: &[f32]) -> Result<(), KernelError> {
    if gate.len() != up.len() {
        return Err(KernelError::DimensionMismatch {
            expected: gate.len(),
            actual: up.len(),
        });
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let sig = 1.0 / (1.0 + (-*g).exp());
        *g = (*g * sig) * u;
    }
    Ok(())
}

/// Grouped-Query Attention (GQA / MQA / MHA) for a single query position `pos`.
///
/// `k_cache` and `v_cache` store `seq_len` steps of `[kv_heads * head_dim]` floats.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    att_scratch: &mut [f32],
    pos: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
) -> Result<(), KernelError> {
    let kv_dim = head_count_kv * head_dim;
    let q_dim = head_count * head_dim;
    if q.len() != q_dim || out.len() != q_dim {
        return Err(KernelError::DimensionMismatch {
            expected: q_dim,
            actual: q.len().min(out.len()),
        });
    }
    let steps = pos + 1;
    let max_ctx = att_scratch.len() / head_count.max(1);
    if steps > max_ctx || k_cache.len() < steps * kv_dim || v_cache.len() < steps * kv_dim {
        return Err(KernelError::DimensionMismatch {
            expected: steps * kv_dim,
            actual: k_cache.len().min(v_cache.len()),
        });
    }

    let kv_mul = (head_count / head_count_kv.max(1)).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = head_dim >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");

    for h in 0..head_count {
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let kv_head = h / kv_mul;
        let att = &mut att_scratch[h * max_ctx..h * max_ctx + steps];

        for (t, score_slot) in att.iter_mut().enumerate() {
            let k_off = t * kv_dim + kv_head * head_dim;
            let k_head = &k_cache[k_off..k_off + head_dim];
            #[cfg(target_arch = "x86_64")]
            let dot = if use_avx2 {
                // SAFETY: Runtime CPUID check guarantees AVX2 and FMA.
                unsafe { dot_f32_avx2(q_head, k_head) }
            } else {
                dot_f32_scalar(q_head, k_head)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let dot = dot_f32_scalar(q_head, k_head);
            *score_slot = dot * scale;
        }

        softmax_inplace(att);

        let out_head = &mut out[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0);
        for (t, &weight) in att.iter().enumerate() {
            let v_off = t * kv_dim + kv_head * head_dim;
            let v_head = &v_cache[v_off..v_off + head_dim];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: Runtime CPUID check guarantees AVX2 and FMA.
                unsafe { axpy_f32_avx2(out_head, v_head, weight) };
                continue;
            }
            for i in 0..head_dim {
                out_head[i] += weight * v_head[i];
            }
        }
    }

    Ok(())
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
    }
    dot
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let chunks = a.len() / 8;
    for i in 0..chunks {
        // SAFETY: `i * 8 + 8 <= a.len() == b.len()`.
        unsafe {
            let av = _mm256_loadu_ps(a.as_ptr().add(i * 8));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i * 8));
            acc = _mm256_fmadd_ps(av, bv, acc);
        }
    }
    let mut buf = [0.0f32; 8];
    // SAFETY: `buf` is 8 f32 elements on the stack.
    unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), acc) };
    let mut sum: f32 = buf.iter().sum();
    for i in (chunks * 8)..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(out: &mut [f32], v: &[f32], weight: f32) {
    use std::arch::x86_64::*;
    let w = _mm256_set1_ps(weight);
    let chunks = out.len() / 8;
    for i in 0..chunks {
        // SAFETY: `i * 8 + 8 <= out.len() == v.len()`.
        unsafe {
            let ov = _mm256_loadu_ps(out.as_ptr().add(i * 8));
            let vv = _mm256_loadu_ps(v.as_ptr().add(i * 8));
            _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), _mm256_fmadd_ps(vv, w, ov));
        }
    }
    for i in (chunks * 8)..out.len() {
        out[i] += weight * v[i];
    }
}

/// Computes softmax over router logits and returns the top-`k` `(expert_idx, normalized_weight)` pairs.
pub fn top_k_softmax_routing(router_logits: &mut [f32], top_k: usize) -> Vec<(usize, f32)> {
    if router_logits.is_empty() || top_k == 0 {
        return Vec::new();
    }
    softmax_inplace(router_logits);
    let mut indexed: Vec<(usize, f32)> = router_logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(top_k.min(indexed.len()));
    let norm: f32 = indexed.iter().map(|(_, w)| *w).sum();
    if norm > 0.0 {
        for (_, w) in &mut indexed {
            *w /= norm;
        }
    }
    indexed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_normalizes_and_scales() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        rmsnorm(&mut out, &x, &w, 1e-5).unwrap();
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-4);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut logits = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut logits);
        let sum: f32 = logits.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(logits[2] > logits[1] && logits[1] > logits[0]);
    }

    #[test]
    fn top_k_routing_selects_highest_experts_and_renormalizes() {
        let mut logits = [0.1, 3.0, 1.0, 2.0];
        let selected = top_k_softmax_routing(&mut logits, 2);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].0, 1);
        assert_eq!(selected[1].0, 3);
        let sum: f32 = selected.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }
}
