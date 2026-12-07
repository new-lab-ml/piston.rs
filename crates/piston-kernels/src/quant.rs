use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use piston_gguf::GgmlType;
use piston_hw::SimdCaps;
use rayon::prelude::*;

use crate::error::KernelError;
use crate::f16::read_f16_le;
use crate::pool::get_spin_pool;
use crate::simd_x86::{
    BlockQ8K, quantize_row_q8_k, vec_dot_f16_simd, vec_dot_iq4_xs_q8_k, vec_dot_q4_k_q8_k,
    vec_dot_q4_k_q8_k_x4, vec_dot_q5_k_q8_k, vec_dot_q5_k_q8_k_x4, vec_dot_q6_k_q8_k,
    vec_dot_q6_k_q8_k_x4, vec_dot_q8_0_q8_k,
};

pub(crate) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
pub(crate) fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Dequantizes a single row of `dst.len()` elements from GGML `ty` into `dst`.
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), KernelError> {
    let expected_bytes = ty
        .byte_size(dst.len() as u64)
        .ok_or(KernelError::UnsupportedQuantType(ty))? as usize;
    if src.len() < expected_bytes {
        return Err(KernelError::TruncatedBuffer {
            ty,
            expected: expected_bytes,
            actual: src.len(),
        });
    }

    match ty {
        GgmlType::F32 => {
            for (i, chunk) in src[..dst.len() * 4].as_chunks::<4>().0.iter().enumerate() {
                dst[i] = f32::from_le_bytes(*chunk);
            }
        }
        GgmlType::F16 => {
            for (i, chunk) in src[..dst.len() * 2].as_chunks::<2>().0.iter().enumerate() {
                dst[i] = read_f16_le(chunk);
            }
        }
        GgmlType::Q8_0 => {
            if !dst.len().is_multiple_of(32) {
                return Err(KernelError::DimensionMismatch {
                    expected: dst.len().next_multiple_of(32),
                    actual: dst.len(),
                });
            }
            for (block, out) in src[..expected_bytes]
                .as_chunks::<34>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = read_f16_le(&block[0..2]);
                for i in 0..32 {
                    out[i] = d * (block[2 + i] as i8 as f32);
                }
            }
        }
        GgmlType::Q4K => dequantize_q4_k(&src[..expected_bytes], dst)?,
        GgmlType::Q5K => dequantize_q5_k(&src[..expected_bytes], dst)?,
        GgmlType::Q6K => dequantize_q6_k(&src[..expected_bytes], dst)?,
        GgmlType::Iq4Xs => dequantize_iq4_xs(&src[..expected_bytes], dst)?,
        other => return Err(KernelError::UnsupportedQuantType(other)),
    }

    Ok(())
}

fn dequantize_q4_k(src: &[u8], dst: &mut [f32]) -> Result<(), KernelError> {
    if !dst.len().is_multiple_of(256) {
        return Err(KernelError::DimensionMismatch {
            expected: dst.len().next_multiple_of(256),
            actual: dst.len(),
        });
    }
    for (block, out) in src
        .as_chunks::<144>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0.iter_mut())
    {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        for j in (0..8).step_by(2) {
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q = &qs[(j / 2) * 32..(j / 2 + 1) * 32];
            let out_base = (j / 2) * 64;
            for l in 0..32 {
                out[out_base + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                out[out_base + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
            }
        }
    }
    Ok(())
}

fn dequantize_q5_k(src: &[u8], dst: &mut [f32]) -> Result<(), KernelError> {
    if !dst.len().is_multiple_of(256) {
        return Err(KernelError::DimensionMismatch {
            expected: dst.len().next_multiple_of(256),
            actual: dst.len(),
        });
    }
    for (block, out) in src
        .as_chunks::<176>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0.iter_mut())
    {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        for j in (0..8).step_by(2) {
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let u1 = 1u8 << j;
            let u2 = 2u8 << j;
            let ql = &qs[(j / 2) * 32..(j / 2 + 1) * 32];
            let out_base = (j / 2) * 64;
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16.0 } else { 0.0 };
                let hi2 = if (qh[l] & u2) != 0 { 16.0 } else { 0.0 };
                out[out_base + l] = d1 * ((ql[l] & 0x0F) as f32 + hi1) - min1;
                out[out_base + 32 + l] = d2 * ((ql[l] >> 4) as f32 + hi2) - min2;
            }
        }
    }
    Ok(())
}

fn dequantize_q6_k(src: &[u8], dst: &mut [f32]) -> Result<(), KernelError> {
    if !dst.len().is_multiple_of(256) {
        return Err(KernelError::DimensionMismatch {
            expected: dst.len().next_multiple_of(256),
            actual: dst.len(),
        });
    }
    for (block, out) in src
        .as_chunks::<210>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0.iter_mut())
    {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = read_f16_le(&block[208..210]);

        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let y = &mut out[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;

                y[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                y[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                y[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                y[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
    Ok(())
}

fn dequantize_iq4_xs(src: &[u8], dst: &mut [f32]) -> Result<(), KernelError> {
    if !dst.len().is_multiple_of(256) {
        return Err(KernelError::DimensionMismatch {
            expected: dst.len().next_multiple_of(256),
            actual: dst.len(),
        });
    }
    for (block, out) in src
        .as_chunks::<136>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0.iter_mut())
    {
        let d = read_f16_le(&block[0..2]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let y = &mut out[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                y[j] = dl * KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32;
                y[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
    Ok(())
}

/// Computes the dot product `weights · x` for a single quantized row without heap allocations.
pub fn vec_dot(
    ty: GgmlType,
    weights: &[u8],
    x: &[f32],
    simd: SimdCaps,
) -> Result<f32, KernelError> {
    let expected_bytes = ty
        .byte_size(x.len() as u64)
        .ok_or(KernelError::UnsupportedQuantType(ty))? as usize;
    if weights.len() < expected_bytes {
        return Err(KernelError::TruncatedBuffer {
            ty,
            expected: expected_bytes,
            actual: weights.len(),
        });
    }

    match ty {
        GgmlType::F32 => Ok(vec_dot_f32(&weights[..expected_bytes], x, simd)),
        GgmlType::F16 => Ok(vec_dot_f16_simd(&weights[..expected_bytes], x, simd)),
        GgmlType::Q8_0 => Ok(vec_dot_q8_0(&weights[..expected_bytes], x)),
        GgmlType::Q4K => Ok(vec_dot_q4_k(&weights[..expected_bytes], x)),
        GgmlType::Q5K => Ok(vec_dot_q5_k(&weights[..expected_bytes], x)),
        GgmlType::Q6K => Ok(vec_dot_q6_k(&weights[..expected_bytes], x)),
        GgmlType::Iq4Xs => Ok(vec_dot_iq4_xs(&weights[..expected_bytes], x)),
        other => Err(KernelError::UnsupportedQuantType(other)),
    }
}

fn vec_dot_f32(weights: &[u8], x: &[f32], simd: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma && x.len() >= 16 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2 and FMA support.
        return unsafe { vec_dot_f32_avx2(weights, x) };
    }
    let _ = simd;
    weights
        .as_chunks::<4>()
        .0
        .iter()
        .zip(x.iter())
        .map(|(c, &xv)| f32::from_le_bytes(*c) * xv)
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_f32_avx2(weights: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_ps();
    let chunks = x.len() / 8;
    for i in 0..chunks {
        let w_ptr = weights[i * 32..].as_ptr() as *const f32;
        let x_ptr = x[i * 8..].as_ptr();
        // SAFETY: `i * 32 + 32 <= weights.len()` and `i * 8 + 8 <= x.len()` by `chunks = x.len() / 8`.
        // `_mm256_loadu_ps` does not require alignment.
        unsafe {
            let wv = _mm256_loadu_ps(w_ptr);
            let xv = _mm256_loadu_ps(x_ptr);
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
    }

    let mut buf = [0.0f32; 8];
    // SAFETY: `buf` is 8 f32 elements on the stack and `_mm256_storeu_ps` allows unaligned stores.
    unsafe {
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
    }
    let mut sum: f32 = buf.iter().sum();

    for i in (chunks * 8)..x.len() {
        let c = &weights[i * 4..i * 4 + 4];
        sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[i];
    }
    sum
}

fn vec_dot_q8_0(weights: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xv) in weights
        .as_chunks::<34>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let mut s = 0.0f32;
        for i in 0..32 {
            s += (block[2 + i] as i8 as f32) * xv[i];
        }
        sum += d * s;
    }
    sum
}

fn vec_dot_q4_k(weights: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xv) in weights
        .as_chunks::<144>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        for j in (0..8).step_by(2) {
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let q = &qs[(j / 2) * 32..(j / 2 + 1) * 32];
            let xb = &xv[(j / 2) * 64..(j / 2 + 1) * 64];

            let mut s1 = 0.0f32;
            let mut sum_x1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sum_x2 = 0.0f32;
            for l in 0..32 {
                let x1 = xb[l];
                let x2 = xb[32 + l];
                s1 += (q[l] & 0x0F) as f32 * x1;
                sum_x1 += x1;
                s2 += (q[l] >> 4) as f32 * x2;
                sum_x2 += x2;
            }
            sum += d * (sc1 as f32 * s1 + sc2 as f32 * s2)
                - dmin * (m1 as f32 * sum_x1 + m2 as f32 * sum_x2);
        }
    }
    sum
}

fn vec_dot_q5_k(weights: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xv) in weights
        .as_chunks::<176>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        for j in (0..8).step_by(2) {
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let u1 = 1u8 << j;
            let u2 = 2u8 << j;
            let ql = &qs[(j / 2) * 32..(j / 2 + 1) * 32];
            let xb = &xv[(j / 2) * 64..(j / 2 + 1) * 64];

            let mut s1 = 0.0f32;
            let mut sum_x1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sum_x2 = 0.0f32;
            for l in 0..32 {
                let x1 = xb[l];
                let x2 = xb[32 + l];
                let q1 = (ql[l] & 0x0F) as f32 + if (qh[l] & u1) != 0 { 16.0 } else { 0.0 };
                let q2 = (ql[l] >> 4) as f32 + if (qh[l] & u2) != 0 { 16.0 } else { 0.0 };
                s1 += q1 * x1;
                sum_x1 += x1;
                s2 += q2 * x2;
                sum_x2 += x2;
            }
            sum += d * (sc1 as f32 * s1 + sc2 as f32 * s2)
                - dmin * (m1 as f32 * sum_x1 + m2 as f32 * sum_x2);
        }
    }
    sum
}

fn vec_dot_q6_k(weights: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xv) in weights
        .as_chunks::<210>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = read_f16_le(&block[208..210]);

        let mut block_sum = 0.0f32;
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let xb = &xv[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;

                block_sum += (sc[is] as i8 as f32) * (q1 as f32) * xb[l]
                    + (sc[is + 2] as i8 as f32) * (q2 as f32) * xb[l + 32]
                    + (sc[is + 4] as i8 as f32) * (q3 as f32) * xb[l + 64]
                    + (sc[is + 6] as i8 as f32) * (q4 as f32) * xb[l + 96];
            }
        }
        sum += d * block_sum;
    }
    sum
}

fn vec_dot_iq4_xs(weights: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xv) in weights
        .as_chunks::<136>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let d = read_f16_le(&block[0..2]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let xb = &xv[ib * 32..(ib + 1) * 32];
            let mut sub_sum = 0.0f32;
            for j in 0..16 {
                sub_sum += (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32) * xb[j]
                    + (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32) * xb[j + 16];
            }
            sum += dl * sub_sum;
        }
    }
    sum
}

/// Multi-threaded quantized matrix-vector multiplication: `out = W * x`,
/// where `W` has `rows` rows of `cols` elements stored in GGML format `ty`.
#[allow(clippy::too_many_arguments)]
pub fn mat_vec_mul(
    ty: GgmlType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    threads: usize,
    simd: SimdCaps,
) -> Result<(), KernelError> {
    if x.len() != cols {
        return Err(KernelError::DimensionMismatch {
            expected: cols,
            actual: x.len(),
        });
    }
    if out.len() != rows {
        return Err(KernelError::DimensionMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let row_bytes = ty
        .byte_size(cols as u64)
        .ok_or(KernelError::UnsupportedQuantType(ty))? as usize;
    let total_expected = row_bytes.saturating_mul(rows);
    if weights.len() < total_expected {
        return Err(KernelError::TruncatedBuffer {
            ty,
            expected: total_expected,
            actual: weights.len(),
        });
    }

    let use_q8k = cols.is_multiple_of(256)
        && rows >= 8
        && matches!(
            ty,
            GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs
        );

    if use_q8k {
        return mat_vec_mul_q8k(ty, weights, rows, cols, row_bytes, x, out, threads, simd);
    }

    let workers = threads.max(1).min(rows.max(1));
    if workers == 1 || rows < 32 {
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &weights[r * row_bytes..(r + 1) * row_bytes];
            *slot = vec_dot(ty, row, x, simd)?;
        }
        return Ok(());
    }

    let chunk_rows = rows.div_ceil(workers);
    let pool = get_pool(workers)?;
    pool.install(|| {
        out.par_chunks_mut(chunk_rows).enumerate().try_for_each(
            |(chunk_idx, out_chunk)| -> Result<(), KernelError> {
                let start_row = chunk_idx * chunk_rows;
                let end_row = start_row + out_chunk.len();
                let w_chunk = &weights[start_row * row_bytes..end_row * row_bytes];
                for (local_r, slot) in out_chunk.iter_mut().enumerate() {
                    let row = &w_chunk[local_r * row_bytes..(local_r + 1) * row_bytes];
                    *slot = vec_dot(ty, row, x, simd)?;
                }
                Ok(())
            },
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn mat_vec_mul_q8k(
    ty: GgmlType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
    threads: usize,
    simd: SimdCaps,
) -> Result<(), KernelError> {
    thread_local! {
        static Q8K_BUF: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
    }
    let blocks_len = cols / 256;
    Q8K_BUF.with(|cell| -> Result<(), KernelError> {
        let mut buf = cell.borrow_mut();
        if buf.len() < blocks_len {
            buf.resize(blocks_len, BlockQ8K::default());
        }
        let x_q8 = &mut buf[..blocks_len];
        quantize_row_q8_k(x, x_q8, simd);

        let workers = threads.max(1).min(rows.max(1));
        if workers == 1 || rows < 32 {
            for (r, slot) in out.iter_mut().enumerate() {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                *slot = vec_dot_q8k(ty, row, x_q8, simd);
            }
            return Ok(());
        }

        let pool = get_spin_pool(workers);
        let x_q8_ref: &[BlockQ8K] = x_q8;
        let out_ptr = SyncMutPtr(out.as_mut_ptr());
        let chunk_rows = 32usize.min(rows.div_ceil(workers).max(1));
        let next_row = AtomicUsize::new(0);
        pool.execute(|_worker_id, _num_workers| {
            loop {
                let start_row = next_row.fetch_add(chunk_rows, Ordering::Relaxed);
                if start_row >= rows {
                    break;
                }
                let end_row = (start_row + chunk_rows).min(rows);
                for r in start_row..end_row {
                    #[cfg(target_arch = "x86_64")]
                    if r + 1 < end_row {
                        let next_ptr = weights[(r + 1) * row_bytes..].as_ptr() as *const i8;
                        // SAFETY: `r + 1 < end_row <= rows` guarantees `next_ptr` is within `weights`.
                        unsafe {
                            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                next_ptr,
                            );
                        }
                    }
                    let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                    let val = vec_dot_q8k(ty, row, x_q8_ref, simd);
                    // SAFETY: `[start_row..end_row)` is uniquely claimed via `fetch_add`.
                    unsafe {
                        out_ptr.write_at(r, val);
                    }
                }
            }
        });
        Ok(())
    })
}

#[inline]
fn vec_dot_q8k(ty: GgmlType, row: &[u8], x_q8: &[BlockQ8K], simd: SimdCaps) -> f32 {
    match ty {
        GgmlType::Q4K => vec_dot_q4_k_q8_k(row, x_q8, simd),
        GgmlType::Q5K => vec_dot_q5_k_q8_k(row, x_q8, simd),
        GgmlType::Q6K => vec_dot_q6_k_q8_k(row, x_q8, simd),
        GgmlType::Iq4Xs => vec_dot_iq4_xs_q8_k(row, x_q8, simd),
        GgmlType::Q8_0 => vec_dot_q8_0_q8_k(row, x_q8, simd),
        _ => 0.0,
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);

impl SyncMutPtr {
    #[inline]
    unsafe fn write_at(self, idx: usize, val: f32) {
        // SAFETY: Caller guarantees `idx` is in-bounds and disjoint across threads.
        unsafe {
            *self.0.add(idx) = val;
        }
    }
}

// SAFETY: Callers partition output rows into disjoint ranges across rayon workers,
// so each worker writes to distinct `b * rows + r` slots without data races.
unsafe impl Send for SyncMutPtr {}
// SAFETY: Same disjoint-row guarantee as `Send` above.
unsafe impl Sync for SyncMutPtr {}

/// Multi-threaded quantized matrix-matrix multiplication: `outs[b, :] = W * xs[b, :]`
/// for `b in 0..batch`.
///
/// Reads each weight row once across the batch, amortizing memory bandwidth across
/// all `batch` tokens (used for prompt prefill and speculative verification).
#[allow(clippy::too_many_arguments)]
pub fn mat_mat_mul(
    ty: GgmlType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    xs: &[f32],
    outs: &mut [f32],
    batch: usize,
    threads: usize,
    simd: SimdCaps,
) -> Result<(), KernelError> {
    if batch == 0 {
        return Ok(());
    }
    if batch == 1 {
        return mat_vec_mul(
            ty,
            weights,
            rows,
            cols,
            &xs[..cols],
            &mut outs[..rows],
            threads,
            simd,
        );
    }
    if xs.len() < batch * cols {
        return Err(KernelError::DimensionMismatch {
            expected: batch * cols,
            actual: xs.len(),
        });
    }
    if outs.len() < batch * rows {
        return Err(KernelError::DimensionMismatch {
            expected: batch * rows,
            actual: outs.len(),
        });
    }
    let row_bytes = ty
        .byte_size(cols as u64)
        .ok_or(KernelError::UnsupportedQuantType(ty))? as usize;
    let total_expected = row_bytes.saturating_mul(rows);
    if weights.len() < total_expected {
        return Err(KernelError::TruncatedBuffer {
            ty,
            expected: total_expected,
            actual: weights.len(),
        });
    }

    let use_q8k = cols.is_multiple_of(256)
        && rows >= 8
        && matches!(
            ty,
            GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs
        );

    if use_q8k {
        return mat_mat_mul_q8k(
            ty, weights, rows, cols, row_bytes, xs, outs, batch, threads, simd,
        );
    }

    let workers = threads.max(1).min(rows.max(1));
    let out_ptr = SyncMutPtr(outs.as_mut_ptr());
    if workers == 1 || rows < 16 {
        for r in 0..rows {
            let row = &weights[r * row_bytes..(r + 1) * row_bytes];
            for b in 0..batch {
                let x = &xs[b * cols..(b + 1) * cols];
                let val = vec_dot(ty, row, x, simd)?;
                // SAFETY: `b < batch` and `r < rows`, so `b * rows + r < outs.len()`.
                unsafe {
                    *out_ptr.0.add(b * rows + r) = val;
                }
            }
        }
        return Ok(());
    }

    let chunk_rows = (rows / (workers * 4)).max(8).min(rows);
    let num_chunks = rows.div_ceil(chunk_rows);
    let pool = get_pool(workers)?;
    pool.install(|| {
        (0..num_chunks)
            .into_par_iter()
            .try_for_each(|chunk_idx| -> Result<(), KernelError> {
                let start_row = chunk_idx * chunk_rows;
                let end_row = (start_row + chunk_rows).min(rows);
                for r in start_row..end_row {
                    let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                    for b in 0..batch {
                        let x = &xs[b * cols..(b + 1) * cols];
                        let val = vec_dot(ty, row, x, simd)?;
                        // SAFETY: `r in start_row..end_row` is unique to this task.
                        unsafe {
                            out_ptr.write_at(b * rows + r, val);
                        }
                    }
                }
                Ok(())
            })
    })
}

#[allow(clippy::too_many_arguments)]
fn mat_mat_mul_q8k(
    ty: GgmlType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
    xs: &[f32],
    outs: &mut [f32],
    batch: usize,
    threads: usize,
    simd: SimdCaps,
) -> Result<(), KernelError> {
    thread_local! {
        static Q8K_BATCH_BUF: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
    }
    let blocks_len = cols / 256;
    let total_blocks = batch * blocks_len;
    Q8K_BATCH_BUF.with(|cell| -> Result<(), KernelError> {
        let mut buf = cell.borrow_mut();
        if buf.len() < total_blocks {
            buf.resize(total_blocks, BlockQ8K::default());
        }
        let x_q8_all = &mut buf[..total_blocks];
        for b in 0..batch {
            quantize_row_q8_k(
                &xs[b * cols..(b + 1) * cols],
                &mut x_q8_all[b * blocks_len..(b + 1) * blocks_len],
                simd,
            );
        }

        let workers = threads.max(1).min(rows.max(1));
        let out_ptr = SyncMutPtr(outs.as_mut_ptr());
        let x_q8_ref: &[BlockQ8K] = x_q8_all;

        if workers == 1 || rows < 16 {
            for r in 0..rows {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                for b in 0..batch {
                    let x_q8 = &x_q8_ref[b * blocks_len..(b + 1) * blocks_len];
                    let val = vec_dot_q8k(ty, row, x_q8, simd);
                    // SAFETY: `b < batch` and `r < rows`, so `b * rows + r < outs.len()`.
                    unsafe {
                        *out_ptr.0.add(b * rows + r) = val;
                    }
                }
            }
            return Ok(());
        }

        let pool = get_spin_pool(workers);
        let chunk_rows = 16usize.min(rows.div_ceil(workers).max(1));
        let next_row = AtomicUsize::new(0);
        pool.execute(|_worker_id, _num_workers| {
            loop {
                let start_row = next_row.fetch_add(chunk_rows, Ordering::Relaxed);
                if start_row >= rows {
                    break;
                }
                let end_row = (start_row + chunk_rows).min(rows);
                for r in start_row..end_row {
                    let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                    // Process 4 batch items at once for Q4K/Q5K/Q6K so weights are decoded once.
                    let mut b = 0usize;
                    if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) {
                        while b + 4 <= batch {
                            let xs4 = [
                                &x_q8_ref[b * blocks_len..(b + 1) * blocks_len],
                                &x_q8_ref[(b + 1) * blocks_len..(b + 2) * blocks_len],
                                &x_q8_ref[(b + 2) * blocks_len..(b + 3) * blocks_len],
                                &x_q8_ref[(b + 3) * blocks_len..(b + 4) * blocks_len],
                            ];
                            let vals = match ty {
                                GgmlType::Q4K => vec_dot_q4_k_q8_k_x4(row, xs4, simd),
                                GgmlType::Q5K => vec_dot_q5_k_q8_k_x4(row, xs4, simd),
                                GgmlType::Q6K => vec_dot_q6_k_q8_k_x4(row, xs4, simd),
                                _ => unreachable!(),
                            };
                            for (k, &v) in vals.iter().enumerate() {
                                // SAFETY: `[start_row..end_row)` is uniquely claimed via `fetch_add`.
                                unsafe {
                                    out_ptr.write_at((b + k) * rows + r, v);
                                }
                            }
                            b += 4;
                        }
                    }
                    while b < batch {
                        let x_q8 = &x_q8_ref[b * blocks_len..(b + 1) * blocks_len];
                        let val = vec_dot_q8k(ty, row, x_q8, simd);
                        // SAFETY: `[start_row..end_row)` is uniquely claimed via `fetch_add`.
                        unsafe {
                            out_ptr.write_at(b * rows + r, val);
                        }
                        b += 1;
                    }
                }
            }
        });
        Ok(())
    })
}

fn get_pool(threads: usize) -> Result<&'static rayon::ThreadPool, KernelError> {
    if (1..=64).contains(&threads) {
        #[allow(clippy::declare_interior_mutable_const)]
        const EMPTY: OnceLock<&'static rayon::ThreadPool> = OnceLock::new();
        static FAST_POOLS: [OnceLock<&'static rayon::ThreadPool>; 64] = [EMPTY; 64];
        let cell = &FAST_POOLS[threads - 1];
        if let Some(&pool) = cell.get() {
            return Ok(pool);
        }
        let built = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|idx| format!("piston-worker-{idx}"))
            .build()
            .map_err(|_| KernelError::DimensionMismatch {
                expected: threads,
                actual: 0,
            })?;
        let leaked: &'static rayon::ThreadPool = Box::leak(Box::new(built));
        let _ = cell.set(leaked);
        return Ok(cell.get().copied().unwrap_or(leaked));
    }

    static POOLS: OnceLock<Mutex<HashMap<usize, &'static rayon::ThreadPool>>> = OnceLock::new();
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().map_err(|_| KernelError::DimensionMismatch {
        expected: threads,
        actual: 0,
    })?;
    if let Some(&pool) = guard.get(&threads) {
        return Ok(pool);
    }
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|idx| format!("piston-worker-{idx}"))
        .build()
        .map_err(|_| KernelError::DimensionMismatch {
            expected: threads,
            actual: 0,
        })?;
    let leaked: &'static rayon::ThreadPool = Box::leak(Box::new(built));
    guard.insert(threads, leaked);
    Ok(leaked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_dot_matches_dequantize_for_all_supported_quant_types() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.01).collect();
        let simd = SimdCaps::detect();

        for (ty, bytes_len) in [
            (GgmlType::F32, 256 * 4),
            (GgmlType::F16, 256 * 2),
            (GgmlType::Q8_0, 8 * 34),
            (GgmlType::Q4K, 144),
            (GgmlType::Q5K, 176),
            (GgmlType::Q6K, 210),
            (GgmlType::Iq4Xs, 136),
        ] {
            let mut raw = vec![0u8; bytes_len];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = ((i * 37 + 13) % 256) as u8;
            }
            // Set valid F16 scale(s) = 1.0 (0x3C00) so there are no NaNs/Infs.
            match ty {
                GgmlType::F32 => {
                    for c in raw.as_chunks_mut::<4>().0.iter_mut() {
                        c.copy_from_slice(&0.5f32.to_le_bytes());
                    }
                }
                GgmlType::F16 => {
                    for c in raw.as_chunks_mut::<2>().0.iter_mut() {
                        c.copy_from_slice(&0x3C00u16.to_le_bytes());
                    }
                }
                GgmlType::Q8_0 => {
                    for c in raw.as_chunks_mut::<34>().0.iter_mut() {
                        c[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
                    }
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    raw[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
                    raw[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
                }
                GgmlType::Q6K => {
                    raw[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
                }
                GgmlType::Iq4Xs => {
                    raw[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
                }
                _ => {}
            }

            let mut dequant = vec![0.0f32; 256];
            dequantize_row(ty, &raw, &mut dequant).unwrap();
            let ref_dot: f32 = dequant.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let fast_dot = vec_dot(ty, &raw, &x, simd).unwrap();

            assert!(
                (ref_dot - fast_dot).abs() < 1e-2,
                "mismatch for {ty}: ref={ref_dot}, fast={fast_dot}"
            );
        }
    }

    #[test]
    fn mat_vec_mul_multithreaded_matches_single_threaded() {
        let rows = 64;
        let cols = 256;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.005).collect();
        let mut w = vec![0u8; rows * 144];
        for (r, block) in w.as_chunks_mut::<144>().0.iter_mut().enumerate() {
            block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
            block[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
            block[4] = (r % 32) as u8;
            block[16] = (r % 255) as u8;
        }
        let simd = SimdCaps::detect();
        let mut out_1 = vec![0.0f32; rows];
        let mut out_4 = vec![0.0f32; rows];

        mat_vec_mul(GgmlType::Q4K, &w, rows, cols, &x, &mut out_1, 1, simd).unwrap();
        mat_vec_mul(GgmlType::Q4K, &w, rows, cols, &x, &mut out_4, 4, simd).unwrap();

        for i in 0..rows {
            assert!((out_1[i] - out_4[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn mat_mat_mul_matches_mat_vec_mul_for_batch() {
        let rows = 32;
        let cols = 256;
        let batch = 5;
        let mut xs = vec![0.0f32; batch * cols];
        for b in 0..batch {
            for c in 0..cols {
                xs[b * cols + c] = ((c as f32) - 128.0) * 0.004 * ((b + 1) as f32);
            }
        }
        let simd = SimdCaps::detect();

        for (ty, blk_bytes) in [
            (GgmlType::Q4K, 144usize),
            (GgmlType::Q5K, 176usize),
            (GgmlType::Q6K, 210usize),
        ] {
            let mut w = vec![0u8; rows * blk_bytes];
            for (r, block) in w.chunks_exact_mut(blk_bytes).enumerate() {
                for (i, byte) in block.iter_mut().enumerate() {
                    *byte = ((r * 17 + i * 31) % 256) as u8;
                }
                match ty {
                    GgmlType::Q4K | GgmlType::Q5K => {
                        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
                        block[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
                    }
                    GgmlType::Q6K => {
                        block[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
                    }
                    _ => {}
                }
            }
            let mut out_batch = vec![0.0f32; batch * rows];
            mat_mat_mul(ty, &w, rows, cols, &xs, &mut out_batch, batch, 4, simd).unwrap();

            let mut out_single = vec![0.0f32; rows];
            for b in 0..batch {
                mat_vec_mul(
                    ty,
                    &w,
                    rows,
                    cols,
                    &xs[b * cols..(b + 1) * cols],
                    &mut out_single,
                    4,
                    simd,
                )
                .unwrap();
                for r in 0..rows {
                    assert!(
                        (out_batch[b * rows + r] - out_single[r]).abs() < 1e-4,
                        "{ty} batch {b} row {r} mismatch: batch={} single={}",
                        out_batch[b * rows + r],
                        out_single[r]
                    );
                }
            }
        }
    }
}
