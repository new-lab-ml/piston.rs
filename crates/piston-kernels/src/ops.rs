use crate::error::KernelError;
use crate::pool::get_spin_pool;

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

/// Element-wise `dst[i] += src[i]`.
pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: Runtime CPUID check guarantees AVX2 and `n <= dst.len().min(src.len())`.
        unsafe { add_inplace_avx2(dst.as_mut_ptr(), src.as_ptr(), n) };
        return;
    }
    for (d, &s) in dst[..n].iter_mut().zip(src[..n].iter()) {
        *d += s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_inplace_avx2(dst: *mut f32, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let chunks = n / 8;
    for i in 0..chunks {
        // SAFETY: `i * 8 + 8 <= n`.
        unsafe {
            let dv = _mm256_loadu_ps(dst.add(i * 8));
            let sv = _mm256_loadu_ps(src.add(i * 8));
            _mm256_storeu_ps(dst.add(i * 8), _mm256_add_ps(dv, sv));
        }
    }
    for i in (chunks * 8)..n {
        // SAFETY: `i < n`.
        unsafe {
            *dst.add(i) += *src.add(i);
        }
    }
}

/// Batched RMS normalization across `batch` contiguous vectors of length `dim`.
pub fn rmsnorm_batch(
    out: &mut [f32],
    x: &[f32],
    weight: &[f32],
    dim: usize,
    batch: usize,
    eps: f32,
    threads: usize,
) -> Result<(), KernelError> {
    if batch == 0 || dim == 0 {
        return Ok(());
    }
    let expected = batch * dim;
    if out.len() < expected || x.len() < expected || weight.len() != dim {
        return Err(KernelError::DimensionMismatch {
            expected,
            actual: out.len().min(x.len()),
        });
    }
    let workers = threads.max(1).min(batch);
    if workers == 1 || batch < 4 {
        for b in 0..batch {
            rmsnorm(
                &mut out[b * dim..(b + 1) * dim],
                &x[b * dim..(b + 1) * dim],
                weight,
                eps,
            )?;
        }
        return Ok(());
    }
    let out_ptr = out.as_mut_ptr() as usize;
    get_spin_pool(workers).execute(|worker_id, n_workers| {
        let chunk = batch.div_ceil(n_workers);
        let b0 = worker_id * chunk;
        let b1 = (b0 + chunk).min(batch);
        for b in b0..b1 {
            // SAFETY: `b0..b1` is disjoint across workers and `< batch`.
            let out_row =
                unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(b * dim), dim) };
            let _ = rmsnorm(out_row, &x[b * dim..(b + 1) * dim], weight, eps);
        }
    });
    Ok(())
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
    rope_inplace_ext(
        vec,
        num_heads,
        head_dim,
        pos,
        rope_freq_base,
        rope_freq_scale,
        1.0,
        None,
        neox_style,
    )
}

/// Extended RoPE supporting LongRoPE per-dimension frequency `factors` and `attn_factor` magnitude scaling.
#[allow(clippy::too_many_arguments)]
pub fn rope_inplace_ext(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_freq_base: f32,
    rope_freq_scale: f32,
    attn_factor: f32,
    factors: Option<&[f32]>,
    neox_style: bool,
) -> Result<(), KernelError> {
    let expected = num_heads * head_dim;
    let half = head_dim / 2;
    if vec.len() != expected
        || !head_dim.is_multiple_of(2)
        || factors.is_some_and(|f| f.len() < half)
    {
        return Err(KernelError::DimensionMismatch {
            expected,
            actual: vec.len(),
        });
    }
    let pos_f = (pos as f32) * rope_freq_scale;
    let freq_step = rope_freq_base.powf(-2.0 / head_dim as f32);

    if neox_style {
        let mut freq = 1.0f32;
        for i in 0..half {
            let ff = factors.map_or(1.0, |f| f[i]);
            let (sin_raw, cos_raw) = ((pos_f * freq) / ff).sin_cos();
            let sin = sin_raw * attn_factor;
            let cos = cos_raw * attn_factor;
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
        for (pair_idx, i) in (0..head_dim).step_by(2).enumerate() {
            let ff = factors.map_or(1.0, |f| f[pair_idx]);
            let (sin_raw, cos_raw) = ((pos_f * freq) / ff).sin_cos();
            let sin = sin_raw * attn_factor;
            let cos = cos_raw * attn_factor;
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
    let n = gate.len();
    #[cfg(target_arch = "x86_64")]
    if n >= 16
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: Runtime CPUID check guarantees AVX2 and FMA; `n == gate.len() == up.len()`.
        unsafe { swiglu_ptrs_avx2(gate.as_mut_ptr(), gate.as_ptr(), up.as_ptr(), n) };
        return Ok(());
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let sig = 1.0 / (1.0 + (-*g).exp());
        *g = (*g * sig) * u;
    }
    Ok(())
}

/// Computes SwiGLU directly from packed `[gate, up]` rows of length `2 * ffn_dim`
/// into `out[b * ffn_dim .. (b + 1) * ffn_dim]`, parallelized across `batch`.
pub fn swiglu_batch_fused(
    out: &mut [f32],
    fused_gate_up: &[f32],
    ffn_dim: usize,
    batch: usize,
    threads: usize,
) -> Result<(), KernelError> {
    if batch == 0 || ffn_dim == 0 {
        return Ok(());
    }
    if out.len() < batch * ffn_dim || fused_gate_up.len() < batch * 2 * ffn_dim {
        return Err(KernelError::DimensionMismatch {
            expected: batch * ffn_dim,
            actual: out.len().min(fused_gate_up.len() / 2),
        });
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = ffn_dim >= 16
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");
    let eval_row = |b: usize, dst: &mut [f32]| {
        let src = &fused_gate_up[b * 2 * ffn_dim..(b + 1) * 2 * ffn_dim];
        let gate = &src[..ffn_dim];
        let up = &src[ffn_dim..2 * ffn_dim];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: Runtime CPUID check guarantees AVX2 and FMA; all slices have `ffn_dim` len.
            unsafe { swiglu_ptrs_avx2(dst.as_mut_ptr(), gate.as_ptr(), up.as_ptr(), ffn_dim) };
            return;
        }
        for ((d, &g), &u) in dst.iter_mut().zip(gate.iter()).zip(up.iter()) {
            let sig = 1.0 / (1.0 + (-g).exp());
            *d = (g * sig) * u;
        }
    };

    let workers = threads.max(1).min(batch);
    if workers == 1 || batch < 4 {
        for b in 0..batch {
            eval_row(b, &mut out[b * ffn_dim..(b + 1) * ffn_dim]);
        }
        return Ok(());
    }
    let out_ptr = out.as_mut_ptr() as usize;
    get_spin_pool(workers).execute(|worker_id, n_workers| {
        let chunk = batch.div_ceil(n_workers);
        let b0 = worker_id * chunk;
        let b1 = (b0 + chunk).min(batch);
        for b in b0..b1 {
            // SAFETY: `b0..b1` is disjoint across workers and `< batch`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(b * ffn_dim), ffn_dim)
            };
            eval_row(b, dst);
        }
    });
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_exp_neg_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // Computes exp(-x) via range reduction: -x = n * ln(2) + r, |r| <= ln(2)/2.
    let neg_x = _mm256_max_ps(
        _mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), _mm256_set1_ps(88.0)),
        _mm256_set1_ps(-88.0),
    );
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);

    let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        neg_x, log2e,
    ));
    let r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, neg_x));

    // Degree-5 Taylor polynomial for exp(r) on [-0.3466, 0.3466]
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    // Multiply by 2^n via IEEE-754 exponent shift
    let n = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        n,
        _mm256_set1_epi32(127),
    )));
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn swiglu_ptrs_avx2(dst: *mut f32, gate: *const f32, up: *const f32, len: usize) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let chunks = len / 8;
    for i in 0..chunks {
        // SAFETY: `i * 8 + 8 <= len` for `dst`, `gate`, and `up`.
        unsafe {
            let g = _mm256_loadu_ps(gate.add(i * 8));
            let u = _mm256_loadu_ps(up.add(i * 8));
            let e = fast_exp_neg_avx2(g);
            let sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
            let res = _mm256_mul_ps(_mm256_mul_ps(g, sig), u);
            _mm256_storeu_ps(dst.add(i * 8), res);
        }
    }
    for i in (chunks * 8)..len {
        // SAFETY: `i < len`.
        unsafe {
            let g = *gate.add(i);
            let sig = 1.0 / (1.0 + (-g).exp());
            *dst.add(i) = (g * sig) * *up.add(i);
        }
    }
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
        attention_single_head(
            &mut out[h * head_dim..(h + 1) * head_dim],
            q_head,
            k_cache,
            v_cache,
            att,
            kv_head,
            kv_dim,
            head_dim,
            scale,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
    }

    Ok(())
}

/// Batched causal GQA attention across `batch` consecutive positions `start_pos .. start_pos + batch`,
/// parallelized across workers.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa_batch(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    start_pos: usize,
    batch: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    threads: usize,
) -> Result<(), KernelError> {
    if batch == 0 || head_count == 0 {
        return Ok(());
    }
    let kv_dim = head_count_kv * head_dim;
    let q_dim = head_count * head_dim;
    let last_steps = start_pos + batch;
    if q.len() < batch * q_dim
        || out.len() < batch * q_dim
        || k_cache.len() < last_steps * kv_dim
        || v_cache.len() < last_steps * kv_dim
    {
        return Err(KernelError::DimensionMismatch {
            expected: batch * q_dim,
            actual: q.len().min(out.len()),
        });
    }

    let kv_mul = (head_count / head_count_kv.max(1)).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = head_dim >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");

    let eval_item = |b: usize, out_b: &mut [f32]| {
        let steps = start_pos + b + 1;
        let mut att_stack = [0.0f32; 512];
        let mut att_heap = Vec::new();
        let att: &mut [f32] = if steps <= att_stack.len() {
            &mut att_stack[..steps]
        } else {
            att_heap.resize(steps, 0.0);
            &mut att_heap
        };
        let q_b = &q[b * q_dim..(b + 1) * q_dim];
        for h in 0..head_count {
            let kv_head = h / kv_mul;
            attention_single_head(
                &mut out_b[h * head_dim..(h + 1) * head_dim],
                &q_b[h * head_dim..(h + 1) * head_dim],
                k_cache,
                v_cache,
                att,
                kv_head,
                kv_dim,
                head_dim,
                scale,
                #[cfg(target_arch = "x86_64")]
                use_avx2,
            );
        }
    };

    let workers = threads.max(1).min(batch);
    if workers == 1 || batch < 4 {
        for b in 0..batch {
            eval_item(b, &mut out[b * q_dim..(b + 1) * q_dim]);
        }
        return Ok(());
    }
    let out_ptr = out.as_mut_ptr() as usize;
    get_spin_pool(workers).execute(|worker_id, n_workers| {
        let chunk = batch.div_ceil(n_workers);
        let b0 = worker_id * chunk;
        let b1 = (b0 + chunk).min(batch);
        for b in b0..b1 {
            // SAFETY: `b0..b1` is disjoint across workers and `< batch`.
            let out_b = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(b * q_dim), q_dim)
            };
            eval_item(b, out_b);
        }
    });
    Ok(())
}

/// Batched GQA attention with custom per-item ancestor lists `branch_parents[b]`
/// (for Lookahead / Tree Speculative Decoding) attending over `k_cache[0..start_pos]`
/// plus `k_cache[start_pos + p]` for each `p` in `branch_parents[b]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_gqa_batch_masked(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    start_pos: usize,
    branch_parents: &[&[usize]],
    head_count: usize,
    head_count_kv: usize,
    head_dim: usize,
    threads: usize,
) -> Result<(), KernelError> {
    let batch = branch_parents.len();
    if batch == 0 || head_count == 0 {
        return Ok(());
    }
    let kv_dim = head_count_kv * head_dim;
    let q_dim = head_count * head_dim;
    if q.len() < batch * q_dim || out.len() < batch * q_dim {
        return Err(KernelError::DimensionMismatch {
            expected: batch * q_dim,
            actual: q.len().min(out.len()),
        });
    }

    let kv_mul = (head_count / head_count_kv.max(1)).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = head_dim >= 8
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");

    let eval_item = |b: usize, out_b: &mut [f32]| {
        let parents = branch_parents[b];
        let steps = start_pos + parents.len();
        let mut att_stack = [0.0f32; 512];
        let mut att_heap = Vec::new();
        let att: &mut [f32] = if steps <= att_stack.len() {
            &mut att_stack[..steps]
        } else {
            att_heap.resize(steps, 0.0);
            &mut att_heap
        };
        let q_b = &q[b * q_dim..(b + 1) * q_dim];
        for h in 0..head_count {
            let q_head = &q_b[h * head_dim..(h + 1) * head_dim];
            let kv_head = h / kv_mul;
            for (t, score_slot) in att[..start_pos].iter_mut().enumerate() {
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
            for (idx, &p_idx) in parents.iter().enumerate() {
                let t = start_pos + p_idx;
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
                att[start_pos + idx] = dot * scale;
            }

            softmax_inplace(att);

            let out_head = &mut out_b[h * head_dim..(h + 1) * head_dim];
            out_head.fill(0.0);
            for (t, &weight) in att[..start_pos].iter().enumerate() {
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
            for (idx, &p_idx) in parents.iter().enumerate() {
                let weight = att[start_pos + idx];
                let t = start_pos + p_idx;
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
    };

    let workers = threads.max(1).min(batch);
    if workers == 1 || batch < 4 {
        for b in 0..batch {
            eval_item(b, &mut out[b * q_dim..(b + 1) * q_dim]);
        }
        return Ok(());
    }
    let out_ptr = out.as_mut_ptr() as usize;
    get_spin_pool(workers).execute(|worker_id, n_workers| {
        let chunk = batch.div_ceil(n_workers);
        let b0 = worker_id * chunk;
        let b1 = (b0 + chunk).min(batch);
        for b in b0..b1 {
            // SAFETY: `b0..b1` is disjoint across workers and `< batch`.
            let out_b = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(b * q_dim), q_dim)
            };
            eval_item(b, out_b);
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention_single_head(
    out_head: &mut [f32],
    q_head: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    att: &mut [f32],
    kv_head: usize,
    kv_dim: usize,
    head_dim: usize,
    scale: f32,
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) {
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
    fn swiglu_avx2_matches_scalar_reference() {
        let orig: Vec<f32> = (-32..32).map(|i| i as f32 * 0.25).collect();
        let up: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let mut gate = orig.clone();
        swiglu_inplace(&mut gate, &up).unwrap();
        for i in 0..64 {
            let expected = (orig[i] / (1.0 + (-orig[i]).exp())) * up[i];
            assert!(
                (gate[i] - expected).abs() < 1e-5,
                "idx {i}: got {}, expected {expected}",
                gate[i]
            );
        }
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
