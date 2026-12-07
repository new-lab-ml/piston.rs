#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use piston_hw::SimdCaps;

use crate::f16::read_f16_le;
use crate::quant::{KVALUES_IQ4NL, get_scale_min_k4};

/// Quantized `Q8_K` super-block for 256 `f32` activations.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }
    }
}

/// Quantizes `x` (whose length must be a multiple of 256) into `Q8_K` blocks.
pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K], simd: SimdCaps) {
    debug_assert_eq!(x.len(), out.len() * 256);
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2 and FMA.
        unsafe {
            quantize_row_q8_k_avx2(x, out);
        }
        return;
    }
    let _ = simd;
    quantize_row_q8_k_scalar(x, out);
}

fn quantize_row_q8_k_scalar(x: &[f32], out: &mut [BlockQ8K]) {
    for (xb, blk) in x.as_chunks::<256>().0.iter().zip(out.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in xb {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            *blk = BlockQ8K::default();
            continue;
        }
        let d = amax / 127.0;
        let inv_d = 127.0 / amax;
        blk.d = d;
        for (k, (sub_x, sub_q)) in xb
            .as_chunks::<16>()
            .0
            .iter()
            .zip(blk.qs.as_chunks_mut::<16>().0.iter_mut())
            .enumerate()
        {
            let mut sum = 0i16;
            for i in 0..16 {
                let q = (sub_x[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                sub_q[i] = q;
                sum += q as i16;
            }
            blk.bsums[k] = sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_k_avx2(x: &[f32], out: &mut [BlockQ8K]) {
    let sign_mask = _mm256_set1_ps(-0.0);
    for (xb, blk) in x.as_chunks::<256>().0.iter().zip(out.iter_mut()) {
        let mut vmax = _mm256_setzero_ps();
        for i in (0..256).step_by(8) {
            // SAFETY: `xb` has 256 elements and `i + 8 <= 256`.
            let v = unsafe { _mm256_loadu_ps(xb.as_ptr().add(i)) };
            let av = _mm256_andnot_ps(sign_mask, v);
            vmax = _mm256_max_ps(vmax, av);
        }
        let mut max_buf = [0.0f32; 8];
        // SAFETY: `max_buf` is 8 f32 elements on the stack.
        unsafe { _mm256_storeu_ps(max_buf.as_mut_ptr(), vmax) };
        let amax = max_buf.into_iter().fold(0.0f32, f32::max);

        if amax == 0.0 {
            *blk = BlockQ8K::default();
            continue;
        }

        let d = amax / 127.0;
        let inv_d = _mm256_set1_ps(127.0 / amax);
        let vmin = _mm256_set1_ps(-127.0);
        let vmax_c = _mm256_set1_ps(127.0);
        blk.d = d;

        let ones_16 = _mm256_set1_epi16(1);
        for (k, sub_x) in xb.as_chunks::<16>().0.iter().enumerate() {
            // SAFETY: `sub_x` has 16 f32s; `blk.qs` has 256 i8s and `k * 16 + 16 <= 256`.
            unsafe {
                let v0 = _mm256_loadu_ps(sub_x.as_ptr());
                let v1 = _mm256_loadu_ps(sub_x.as_ptr().add(8));
                let s0 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                            _mm256_mul_ps(v0, inv_d),
                        ),
                        vmin,
                    ),
                    vmax_c,
                );
                let s1 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                            _mm256_mul_ps(v1, inv_d),
                        ),
                        vmin,
                    ),
                    vmax_c,
                );
                let i0 = _mm256_cvtps_epi32(s0);
                let i1 = _mm256_cvtps_epi32(s1);
                // Pack 16 i32s -> 16 i16s (cross-lane, then permute)
                let p16 = _mm256_packs_epi32(i0, i1);
                let p16 = _mm256_permute4x64_epi64::<0b11_01_10_00>(p16);
                let p8 = _mm256_packs_epi16(p16, p16);
                let lo128 = _mm256_castsi256_si128(p8);
                let hi64 = _mm_unpackhi_epi64(lo128, lo128);
                // Actually p8 has [a0..a3, a0..a3, b0..b3, b0..b3] in lanes; easier:
                // Use 128-bit pack on lo128/hi128 of p16!
                let p16_lo = _mm256_castsi256_si128(p16);
                let p16_hi = _mm256_extracti128_si256::<1>(p16);
                let packed8 = _mm_packs_epi16(p16_lo, p16_hi);
                _mm_storeu_si128(blk.qs.as_mut_ptr().add(k * 16) as *mut __m128i, packed8);

                // Compute sum of the 16 i8s via p16 horizontal sum
                let _ = hi64;
                let sum32 = _mm256_madd_epi16(p16, ones_16);
                let sum128 = _mm_add_epi32(
                    _mm256_castsi256_si128(sum32),
                    _mm256_extracti128_si256::<1>(sum32),
                );
                let sum64 = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
                let sum32_s = _mm_add_epi32(sum64, _mm_srli_si128::<4>(sum64));
                blk.bsums[k] = _mm_cvtsi128_si32(sum32_s) as i16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_256(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let sum64 = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
    let sum32 = _mm_add_epi32(sum64, _mm_srli_si128::<4>(sum64));
    _mm_cvtsi128_si32(sum32)
}

/// Computes `Q4_K · Q8_K` dot product using the best available SIMD path.
pub fn vec_dot_q4_k_q8_k(weights: &[u8], x_q8: &[BlockQ8K], simd: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_q4_k_q8_k_vnni(weights, x_q8) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2.
        return unsafe { vec_dot_q4_k_q8_k_avx2(weights, x_q8) };
    }
    let _ = simd;
    vec_dot_q4_k_q8_k_scalar(weights, x_q8)
}

fn vec_dot_q4_k_q8_k_scalar(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xb) in weights.as_chunks::<144>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut sumi = 0i32;
        let mut sum_m = 0i32;
        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let q = &qs[c * 32..(c + 1) * 32];
            let xq = &xb.qs[c * 64..(c + 1) * 64];

            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                s1 += (q[l] & 0x0F) as i32 * xq[l] as i32;
                s2 += (q[l] >> 4) as i32 * xq[32 + l] as i32;
            }
            sumi += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
        }
        sum += xb.d * (d * (sumi as f32) - dmin * (sum_m as f32));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q4_k_q8_k_avx2(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut sum = 0.0f32;

    for (block, xb) in weights.as_chunks::<144>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut acc = _mm256_setzero_si256();
        let mut sum_m = 0i32;
        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);

            // SAFETY: `qs` is 128 bytes (`c < 4`, `c*32 + 32 <= 128`); `xb.qs` is 256 i8s (`c*64 + 64 <= 256`).
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

                let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);

                let d_lo = _mm256_madd_epi16(p_lo, ones_16);
                let d_hi = _mm256_madd_epi16(p_hi, ones_16);

                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_lo, _mm256_set1_epi32(sc1 as i32)));
                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_hi, _mm256_set1_epi32(sc2 as i32)));
            }

            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
        }
        // SAFETY: `acc` is a valid `__m256i` register.
        let sumi = unsafe { hsum_i32_256(acc) };
        sum += xb.d * (d * (sumi as f32) - dmin * (sum_m as f32));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_vnni(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sum = 0.0f32;

    for (block, xb) in weights.as_chunks::<144>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut acc = _mm256_setzero_si256();
        let mut sum_m = 0i32;
        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);

            // SAFETY: `qs` is 128 bytes (`c < 4`, `c*32 + 32 <= 128`); `xb.qs` is 256 i8s (`c*64 + 64 <= 256`).
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

                let d_lo = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_lo, x_lo);
                let d_hi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_hi, x_hi);

                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_lo, _mm256_set1_epi32(sc1 as i32)));
                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_hi, _mm256_set1_epi32(sc2 as i32)));
            }

            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
        }
        // SAFETY: `acc` is a valid `__m256i` register.
        let sumi = unsafe { hsum_i32_256(acc) };
        sum += xb.d * (d * (sumi as f32) - dmin * (sum_m as f32));
    }
    sum
}

/// Computes `Q5_K · Q8_K` dot product using the best available SIMD path.
pub fn vec_dot_q5_k_q8_k(weights: &[u8], x_q8: &[BlockQ8K], simd: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_q5_k_q8_k_vnni(weights, x_q8) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2.
        return unsafe { vec_dot_q5_k_q8_k_avx2(weights, x_q8) };
    }
    let _ = simd;
    vec_dot_q5_k_q8_k_scalar(weights, x_q8)
}

fn vec_dot_q5_k_q8_k_scalar(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xb) in weights.as_chunks::<176>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        let mut sumi = 0i32;
        let mut sum_m = 0i32;
        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let u1 = 1u8 << j;
            let u2 = 2u8 << j;
            let ql = &qs[c * 32..(c + 1) * 32];
            let xq = &xb.qs[c * 64..(c + 1) * 64];

            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q1 = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q2 = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += q1 as i32 * xq[l] as i32;
                s2 += q2 as i32 * xq[32 + l] as i32;
            }
            sumi += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
        }
        sum += xb.d * (d * (sumi as f32) - dmin * (sum_m as f32));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q5_k_q8_k_avx2(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let ones_16 = _mm256_set1_epi16(1);
    let mut sum = 0.0f32;

    for (block, xb) in weights.as_chunks::<176>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        // SAFETY: `qh` is 32 bytes.
        let qh_v = unsafe { _mm256_loadu_si256(qh.as_ptr() as *const __m256i) };

        let mut acc = _mm256_setzero_si256();
        let mut sum_m = 0i32;
        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let u1 = _mm256_set1_epi8((1u8 << j) as i8);
            let u2 = _mm256_set1_epi8((2u8 << j) as i8);

            // SAFETY: `qs` is 128 bytes (`c*32 + 32 <= 128`); `xb.qs` is 256 i8s (`c*64 + 64 <= 256`).
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u1), u1), bit16);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u2), u2), bit16);

                let q_lo = _mm256_add_epi8(_mm256_and_si256(q_raw, mask_0f), h1);
                let q_hi =
                    _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f), h2);

                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

                let d_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_16);
                let d_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_16);

                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_lo, _mm256_set1_epi32(sc1 as i32)));
                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_hi, _mm256_set1_epi32(sc2 as i32)));
            }

            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
        }
        // SAFETY: `acc` is a valid `__m256i` register.
        let sumi = unsafe { hsum_i32_256(acc) };
        sum += xb.d * (d * (sumi as f32) - dmin * (sum_m as f32));
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q5_k_q8_k_vnni(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let mut sum = 0.0f32;

    for (block, xb) in weights.as_chunks::<176>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        // SAFETY: `qh` is 32 bytes.
        let qh_v = unsafe { _mm256_loadu_si256(qh.as_ptr() as *const __m256i) };

        let mut acc = _mm256_setzero_si256();
        let mut sum_m = 0i32;
        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let u1 = _mm256_set1_epi8((1u8 << j) as i8);
            let u2 = _mm256_set1_epi8((2u8 << j) as i8);

            // SAFETY: `qs` is 128 bytes; `xb.qs` is 256 i8s.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u1), u1), bit16);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u2), u2), bit16);

                let q_lo = _mm256_add_epi8(_mm256_and_si256(q_raw, mask_0f), h1);
                let q_hi =
                    _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f), h2);

                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

                let d_lo = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_lo, x_lo);
                let d_hi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_hi, x_hi);

                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_lo, _mm256_set1_epi32(sc1 as i32)));
                acc =
                    _mm256_add_epi32(acc, _mm256_mullo_epi32(d_hi, _mm256_set1_epi32(sc2 as i32)));
            }

            sum_m += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
        }
        // SAFETY: `acc` is a valid `__m256i` register.
        let sumi = unsafe { hsum_i32_256(acc) };
        sum += xb.d * (d * (sumi as f32) - dmin * (sum_m as f32));
    }
    sum
}

/// Computes `Q6_K · Q8_K` dot product using the best available SIMD path.
pub fn vec_dot_q6_k_q8_k(weights: &[u8], x_q8: &[BlockQ8K], simd: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_q6_k_q8_k_vnni(weights, x_q8) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2.
        return unsafe { vec_dot_q6_k_q8_k_avx2(weights, x_q8) };
    }
    let _ = simd;
    vec_dot_q6_k_q8_k_scalar(weights, x_q8)
}

fn vec_dot_q6_k_q8_k_scalar(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xb) in weights.as_chunks::<210>().0.iter().zip(x_q8.iter()) {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = read_f16_le(&block[208..210]);

        let mut block_sumi = 0i32;
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let xq = &xb.qs[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;

                block_sumi += (sc[is] as i8 as i32) * q1 * (xq[l] as i32)
                    + (sc[is + 2] as i8 as i32) * q2 * (xq[l + 32] as i32)
                    + (sc[is + 4] as i8 as i32) * q3 * (xq[l + 64] as i32)
                    + (sc[is + 6] as i8 as i32) * q4 * (xq[l + 96] as i32);
            }
        }
        sum += d * xb.d * (block_sumi as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q6_k_q8_k_avx2(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut sum = 0.0f32;

    for (block, xb) in weights.as_chunks::<210>().0.iter().zip(x_q8.iter()) {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = read_f16_le(&block[208..210]);

        // SAFETY: `sc_all` is 16 bytes; `xb.bsums` is 16 i16s (32 bytes).
        let sum_b = unsafe {
            let scales_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_all.as_ptr() as *const __m128i));
            let bsums_v = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            hsum_i32_256(_mm256_madd_epi16(bsums_v, scales_i16))
        };

        let mut acc = _mm256_setzero_si256();
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let xq = &xb.qs[half * 128..(half + 1) * 128];

            // SAFETY: `ql` is 64 bytes, `qh` is 32 bytes, `xq` is 128 bytes.
            unsafe {
                let ql0 = _mm256_loadu_si256(ql.as_ptr() as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql.as_ptr().add(32) as *const __m256i);
                let qh_v = _mm256_loadu_si256(qh.as_ptr() as *const __m256i);

                let q1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh_v, mask_03), 4),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 2), mask_03), 4),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 4), mask_03), 4),
                );
                let q4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 6), mask_03), 4),
                );

                let qs_arr = [q1, q2, q3, q4];
                for (k, &qv) in qs_arr.iter().enumerate() {
                    let xv = _mm256_loadu_si256(xq.as_ptr().add(k * 32) as *const __m256i);
                    let prod16 = _mm256_maddubs_epi16(qv, xv);
                    let sc0 = sc[k * 2] as i8 as i16;
                    let sc1 = sc[k * 2 + 1] as i8 as i16;
                    let sc_v = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, sc_v));
                }
            }
        }
        // SAFETY: `acc` is a valid `__m256i` register.
        let block_sumi = unsafe { hsum_i32_256(acc) } - 32 * sum_b;
        sum += d * xb.d * (block_sumi as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q6_k_q8_k_vnni(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    // SAFETY: Runtime CPUID check guarantees AVX2/FMA/VNNI; `vpmaddwd` is faster than `vpmulld` here.
    unsafe { vec_dot_q6_k_q8_k_avx2(weights, x_q8) }
}

/// Computes `IQ4_XS · Q8_K` dot product using the best available SIMD path.
pub fn vec_dot_iq4_xs_q8_k(weights: &[u8], x_q8: &[BlockQ8K], simd: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_iq4_xs_q8_k_vnni(weights, x_q8) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2.
        return unsafe { vec_dot_iq4_xs_q8_k_avx2(weights, x_q8) };
    }
    let _ = simd;
    vec_dot_iq4_xs_q8_k_scalar(weights, x_q8)
}

fn vec_dot_iq4_xs_q8_k_scalar(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xb) in weights.as_chunks::<136>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        let mut block_sumi = 0i32;
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = ls as i32 - 32;
            let q = &qs[ib * 16..(ib + 1) * 16];
            let xq = &xb.qs[ib * 32..(ib + 1) * 32];
            let mut sub = 0i32;
            for j in 0..16 {
                sub += (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as i32) * (xq[j] as i32)
                    + (KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32) * (xq[j + 16] as i32);
            }
            block_sumi += dl * sub;
        }
        sum += d * xb.d * (block_sumi as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_iq4_xs_q8_k_avx2(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    // SAFETY: `KVALUES_IQ4NL` is 16 bytes.
    let lut128 = unsafe { _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i) };
    let lut256 = _mm256_set_m128i(lut128, lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut sum = 0.0f32;

    for (block, xb) in weights.as_chunks::<136>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        let mut block_sumi = 0i32;
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = ls as i32 - 32;

            // SAFETY: `qs` is 128 bytes (`ib*16 + 16 <= 128`), `xb.qs` is 256 i8s (`ib*32 + 32 <= 256`).
            unsafe {
                let q_raw = _mm_loadu_si128(qs.as_ptr().add(ib * 16) as *const __m128i);
                let q_lo = _mm_and_si128(q_raw, mask_0f);
                let q_hi = _mm_and_si128(_mm_srli_epi16(q_raw, 4), mask_0f);
                let nibbles = _mm256_set_m128i(q_hi, q_lo);
                let w_i8 = _mm256_shuffle_epi8(lut256, nibbles);

                let w_lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w_i8));
                let w_hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w_i8));

                let x_lo16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    xb.qs.as_ptr().add(ib * 32) as *const __m128i
                ));
                let x_hi16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    xb.qs.as_ptr().add(ib * 32 + 16) as *const __m128i,
                ));

                let prod = _mm256_add_epi32(
                    _mm256_madd_epi16(w_lo16, x_lo16),
                    _mm256_madd_epi16(w_hi16, x_hi16),
                );
                block_sumi += dl * hsum_i32_256(prod);
            }
        }
        sum += d * xb.d * (block_sumi as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_iq4_xs_q8_k_vnni(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    // Bias KVALUES_IQ4NL by +128 so they are unsigned u8 in [1..241] for `_mm256_dpbusd_epi32`.
    let lut_u8_arr: [u8; 16] = KVALUES_IQ4NL.map(|v| (v as i16 + 128) as u8);
    // SAFETY: `lut_u8_arr` is 16 bytes on the stack.
    let lut128 = unsafe { _mm_loadu_si128(lut_u8_arr.as_ptr() as *const __m128i) };
    let lut256 = _mm256_set_m128i(lut128, lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut sum = 0.0f32;

    for (block, xb) in weights.as_chunks::<136>().0.iter().zip(x_q8.iter()) {
        let d = read_f16_le(&block[0..2]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        let mut block_sumi = 0i32;
        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u16
                | (((scales_h >> (2 * ib)) & 3) << 4);
            let dl = ls as i32 - 32;

            // SAFETY: `qs` is 128 bytes, `xb.qs` is 256 i8s.
            unsafe {
                let q_raw = _mm_loadu_si128(qs.as_ptr().add(ib * 16) as *const __m128i);
                let q_lo = _mm_and_si128(q_raw, mask_0f);
                let q_hi = _mm_and_si128(_mm_srli_epi16(q_raw, 4), mask_0f);
                let nibbles = _mm256_set_m128i(q_hi, q_lo);
                let w_u8 = _mm256_shuffle_epi8(lut256, nibbles);

                let x_i8 = _mm256_loadu_si256(xb.qs.as_ptr().add(ib * 32) as *const __m256i);
                let dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_u8, x_i8);
                let bsum = xb.bsums[ib * 2] as i32 + xb.bsums[ib * 2 + 1] as i32;
                block_sumi += dl * (hsum_i32_256(dot32) - 128 * bsum);
            }
        }
        sum += d * xb.d * (block_sumi as f32);
    }
    sum
}

/// Computes `Q8_0 · Q8_K` dot product using the best available SIMD path.
pub fn vec_dot_q8_0_q8_k(weights: &[u8], x_q8: &[BlockQ8K], simd: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_q8_0_q8_k_vnni(weights, x_q8) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2.
        return unsafe { vec_dot_q8_0_q8_k_avx2(weights, x_q8) };
    }
    let _ = simd;
    vec_dot_q8_0_q8_k_scalar(weights, x_q8)
}

fn vec_dot_q8_0_q8_k_scalar(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (super_w, xb) in weights.as_chunks::<272>().0.iter().zip(x_q8.iter()) {
        let mut s_blk = 0.0f32;
        for (b, block) in super_w.as_chunks::<34>().0.iter().enumerate() {
            let dw = read_f16_le(&block[0..2]);
            let xq = &xb.qs[b * 32..(b + 1) * 32];
            let mut dot = 0i32;
            for i in 0..32 {
                dot += (block[2 + i] as i8 as i32) * (xq[i] as i32);
            }
            s_blk += dw * (dot as f32);
        }
        sum += xb.d * s_blk;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q8_0_q8_k_avx2(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (super_w, xb) in weights.as_chunks::<272>().0.iter().zip(x_q8.iter()) {
        let mut s_blk = 0.0f32;
        for (b, block) in super_w.as_chunks::<34>().0.iter().enumerate() {
            let dw = read_f16_le(&block[0..2]);
            // SAFETY: `block[2..34]` is 32 bytes; `xb.qs[b*32..b*32+32]` is 32 bytes.
            unsafe {
                let w_lo =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(block.as_ptr().add(2) as *const __m128i));
                let w_hi =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(block.as_ptr().add(18) as *const __m128i));
                let x_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    xb.qs.as_ptr().add(b * 32) as *const __m128i
                ));
                let x_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    xb.qs.as_ptr().add(b * 32 + 16) as *const __m128i
                ));
                let prod =
                    _mm256_add_epi32(_mm256_madd_epi16(w_lo, x_lo), _mm256_madd_epi16(w_hi, x_hi));
                s_blk += dw * (hsum_i32_256(prod) as f32);
            }
        }
        sum += xb.d * s_blk;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q8_0_q8_k_vnni(weights: &[u8], x_q8: &[BlockQ8K]) -> f32 {
    let bias = _mm256_set1_epi8(-128i8);
    let mut sum = 0.0f32;
    for (super_w, xb) in weights.as_chunks::<272>().0.iter().zip(x_q8.iter()) {
        let mut s_blk = 0.0f32;
        for (b, block) in super_w.as_chunks::<34>().0.iter().enumerate() {
            let dw = read_f16_le(&block[0..2]);
            // SAFETY: `block[2..34]` is 32 bytes; `xb.qs[b*32..b*32+32]` is 32 bytes.
            unsafe {
                let w_i8 = _mm256_loadu_si256(block.as_ptr().add(2) as *const __m256i);
                let w_u8 = _mm256_xor_si256(w_i8, bias);
                let x_i8 = _mm256_loadu_si256(xb.qs.as_ptr().add(b * 32) as *const __m256i);
                let dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_u8, x_i8);
                let bsum = xb.bsums[b * 2] as i32 + xb.bsums[b * 2 + 1] as i32;
                s_blk += dw * ((hsum_i32_256(dot32) - 128 * bsum) as f32);
            }
        }
        sum += xb.d * s_blk;
    }
    sum
}

/// Direct SIMD `F16 · F32` dot product using F16C + AVX2 + FMA when available.
pub fn vec_dot_f16_simd(weights: &[u8], x: &[f32], simd: SimdCaps) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd.f16c && simd.avx2 && simd.fma && x.len() >= 16 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees F16C, AVX2, and FMA.
        return unsafe { vec_dot_f16_avx2(weights, x) };
    }
    let _ = simd;
    weights
        .as_chunks::<2>()
        .0
        .iter()
        .zip(x.iter())
        .map(|(c, &xv)| read_f16_le(c) * xv)
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c,avx2,fma")]
unsafe fn vec_dot_f16_avx2(weights: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let chunks = x.len() / 8;
    for i in 0..chunks {
        // SAFETY: `i * 16 + 16 <= weights.len()` and `i * 8 + 8 <= x.len()`.
        unsafe {
            let h = _mm_loadu_si128(weights.as_ptr().add(i * 16) as *const __m128i);
            let wv = _mm256_cvtph_ps(h);
            let xv = _mm256_loadu_ps(x.as_ptr().add(i * 8));
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
    }
    let mut buf = [0.0f32; 8];
    // SAFETY: `buf` is 8 f32 elements on the stack.
    unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), acc) };
    let mut sum: f32 = buf.iter().sum();
    for i in (chunks * 8)..x.len() {
        sum += read_f16_le(&weights[i * 2..i * 2 + 2]) * x[i];
    }
    sum
}

/// Computes `Q4_K · Q8_K` for 4 `Q8_K` vectors simultaneously, decoding each weight block once.
pub fn vec_dot_q4_k_q8_k_x4(weights: &[u8], xs: [&[BlockQ8K]; 4], simd: SimdCaps) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_q4_k_q8_k_x4_vnni(weights, xs) };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2.
        return unsafe { vec_dot_q4_k_q8_k_x4_avx2(weights, xs) };
    }
    [
        vec_dot_q4_k_q8_k(weights, xs[0], simd),
        vec_dot_q4_k_q8_k(weights, xs[1], simd),
        vec_dot_q4_k_q8_k(weights, xs[2], simd),
        vec_dot_q4_k_q8_k(weights, xs[3], simd),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q4_k_q8_k_x4_vnni(weights: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sums = [0.0f32; 4];

    for (blk_idx, block) in weights.as_chunks::<144>().0.iter().enumerate() {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let xb0 = &xs[0][blk_idx];
        let xb1 = &xs[1][blk_idx];
        let xb2 = &xs[2][blk_idx];
        let xb3 = &xs[3][blk_idx];

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let mut sm = [0i32; 4];

        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let vsc1 = _mm256_set1_epi32(sc1 as i32);
            let vsc2 = _mm256_set1_epi32(sc2 as i32);

            // SAFETY: `qs` is 128 bytes (`c*32 + 32 <= 128`), each `xb.qs` is 256 i8s.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                macro_rules! step_x {
                    ($xb:expr, $acc:expr, $sm_idx:expr) => {
                        let x_lo =
                            _mm256_loadu_si256($xb.qs.as_ptr().add(c * 64) as *const __m256i);
                        let x_hi =
                            _mm256_loadu_si256($xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
                        let d_lo = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_lo, x_lo);
                        let d_hi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_hi, x_hi);
                        $acc = _mm256_add_epi32($acc, _mm256_mullo_epi32(d_lo, vsc1));
                        $acc = _mm256_add_epi32($acc, _mm256_mullo_epi32(d_hi, vsc2));
                        sm[$sm_idx] += (m1 as i32)
                            * ($xb.bsums[c * 4] as i32 + $xb.bsums[c * 4 + 1] as i32)
                            + (m2 as i32)
                                * ($xb.bsums[c * 4 + 2] as i32 + $xb.bsums[c * 4 + 3] as i32);
                    };
                }
                step_x!(xb0, acc0, 0);
                step_x!(xb1, acc1, 1);
                step_x!(xb2, acc2, 2);
                step_x!(xb3, acc3, 3);
            }
        }
        // SAFETY: `acc0..acc3` are valid `__m256i` registers.
        unsafe {
            sums[0] += xb0.d * (d * (hsum_i32_256(acc0) as f32) - dmin * (sm[0] as f32));
            sums[1] += xb1.d * (d * (hsum_i32_256(acc1) as f32) - dmin * (sm[1] as f32));
            sums[2] += xb2.d * (d * (hsum_i32_256(acc2) as f32) - dmin * (sm[2] as f32));
            sums[3] += xb3.d * (d * (hsum_i32_256(acc3) as f32) - dmin * (sm[3] as f32));
        }
    }
    sums
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q4_k_q8_k_x4_avx2(weights: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut sums = [0.0f32; 4];

    for (blk_idx, block) in weights.as_chunks::<144>().0.iter().enumerate() {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let xb0 = &xs[0][blk_idx];
        let xb1 = &xs[1][blk_idx];
        let xb2 = &xs[2][blk_idx];
        let xb3 = &xs[3][blk_idx];

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let mut sm = [0i32; 4];

        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let vsc1 = _mm256_set1_epi32(sc1 as i32);
            let vsc2 = _mm256_set1_epi32(sc2 as i32);

            // SAFETY: `qs` is 128 bytes, each `xb.qs` is 256 i8s.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                macro_rules! step_x {
                    ($xb:expr, $acc:expr, $sm_idx:expr) => {
                        let x_lo =
                            _mm256_loadu_si256($xb.qs.as_ptr().add(c * 64) as *const __m256i);
                        let x_hi =
                            _mm256_loadu_si256($xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
                        let d_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_16);
                        let d_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_16);
                        $acc = _mm256_add_epi32($acc, _mm256_mullo_epi32(d_lo, vsc1));
                        $acc = _mm256_add_epi32($acc, _mm256_mullo_epi32(d_hi, vsc2));
                        sm[$sm_idx] += (m1 as i32)
                            * ($xb.bsums[c * 4] as i32 + $xb.bsums[c * 4 + 1] as i32)
                            + (m2 as i32)
                                * ($xb.bsums[c * 4 + 2] as i32 + $xb.bsums[c * 4 + 3] as i32);
                    };
                }
                step_x!(xb0, acc0, 0);
                step_x!(xb1, acc1, 1);
                step_x!(xb2, acc2, 2);
                step_x!(xb3, acc3, 3);
            }
        }
        // SAFETY: `acc0..acc3` are valid `__m256i` registers.
        unsafe {
            sums[0] += xb0.d * (d * (hsum_i32_256(acc0) as f32) - dmin * (sm[0] as f32));
            sums[1] += xb1.d * (d * (hsum_i32_256(acc1) as f32) - dmin * (sm[1] as f32));
            sums[2] += xb2.d * (d * (hsum_i32_256(acc2) as f32) - dmin * (sm[2] as f32));
            sums[3] += xb3.d * (d * (hsum_i32_256(acc3) as f32) - dmin * (sm[3] as f32));
        }
    }
    sums
}

/// Computes `Q5_K · Q8_K` for 4 `Q8_K` vectors simultaneously, decoding each weight block once.
pub fn vec_dot_q5_k_q8_k_x4(weights: &[u8], xs: [&[BlockQ8K]; 4], simd: SimdCaps) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_q5_k_q8_k_x4_vnni(weights, xs) };
    }
    [
        vec_dot_q5_k_q8_k(weights, xs[0], simd),
        vec_dot_q5_k_q8_k(weights, xs[1], simd),
        vec_dot_q5_k_q8_k(weights, xs[2], simd),
        vec_dot_q5_k_q8_k(weights, xs[3], simd),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q5_k_q8_k_x4_vnni(weights: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let mut sums = [0.0f32; 4];

    for (blk_idx, block) in weights.as_chunks::<176>().0.iter().enumerate() {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qh = &block[16..48];
        let qs = &block[48..176];

        // SAFETY: `qh` is 32 bytes.
        let qh_v = unsafe { _mm256_loadu_si256(qh.as_ptr() as *const __m256i) };

        let xb0 = &xs[0][blk_idx];
        let xb1 = &xs[1][blk_idx];
        let xb2 = &xs[2][blk_idx];
        let xb3 = &xs[3][blk_idx];

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let mut sm = [0i32; 4];

        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let u1 = _mm256_set1_epi8((1u8 << j) as i8);
            let u2 = _mm256_set1_epi8((2u8 << j) as i8);
            let vsc1 = _mm256_set1_epi32(sc1 as i32);
            let vsc2 = _mm256_set1_epi32(sc2 as i32);

            // SAFETY: `qs` is 128 bytes (`c*32 + 32 <= 128`), each `xb.qs` is 256 i8s.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u1), u1), bit16);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u2), u2), bit16);

                let q_lo = _mm256_add_epi8(_mm256_and_si256(q_raw, mask_0f), h1);
                let q_hi =
                    _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f), h2);

                macro_rules! step_x5 {
                    ($xb:expr, $acc:expr, $sm_idx:expr) => {
                        let x_lo =
                            _mm256_loadu_si256($xb.qs.as_ptr().add(c * 64) as *const __m256i);
                        let x_hi =
                            _mm256_loadu_si256($xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
                        let d_lo = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_lo, x_lo);
                        let d_hi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_hi, x_hi);
                        $acc = _mm256_add_epi32($acc, _mm256_mullo_epi32(d_lo, vsc1));
                        $acc = _mm256_add_epi32($acc, _mm256_mullo_epi32(d_hi, vsc2));
                        sm[$sm_idx] += (m1 as i32)
                            * ($xb.bsums[c * 4] as i32 + $xb.bsums[c * 4 + 1] as i32)
                            + (m2 as i32)
                                * ($xb.bsums[c * 4 + 2] as i32 + $xb.bsums[c * 4 + 3] as i32);
                    };
                }
                step_x5!(xb0, acc0, 0);
                step_x5!(xb1, acc1, 1);
                step_x5!(xb2, acc2, 2);
                step_x5!(xb3, acc3, 3);
            }
        }
        // SAFETY: `acc0..acc3` are valid `__m256i` registers.
        unsafe {
            sums[0] += xb0.d * (d * (hsum_i32_256(acc0) as f32) - dmin * (sm[0] as f32));
            sums[1] += xb1.d * (d * (hsum_i32_256(acc1) as f32) - dmin * (sm[1] as f32));
            sums[2] += xb2.d * (d * (hsum_i32_256(acc2) as f32) - dmin * (sm[2] as f32));
            sums[3] += xb3.d * (d * (hsum_i32_256(acc3) as f32) - dmin * (sm[3] as f32));
        }
    }
    sums
}

/// Computes `Q6_K · Q8_K` for 4 `Q8_K` vectors simultaneously, decoding each weight block once.
pub fn vec_dot_q6_k_q8_k_x4(weights: &[u8], xs: [&[BlockQ8K]; 4], simd: SimdCaps) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512vnni && simd.avx512bw && simd.avx512vl {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX-512 VNNI/BW/VL.
        return unsafe { vec_dot_q6_k_q8_k_x4_vnni(weights, xs) };
    }
    [
        vec_dot_q6_k_q8_k(weights, xs[0], simd),
        vec_dot_q6_k_q8_k(weights, xs[1], simd),
        vec_dot_q6_k_q8_k(weights, xs[2], simd),
        vec_dot_q6_k_q8_k(weights, xs[3], simd),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn vec_dot_q6_k_q8_k_x4_vnni(weights: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut sums = [0.0f32; 4];

    for (blk_idx, block) in weights.as_chunks::<210>().0.iter().enumerate() {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = read_f16_le(&block[208..210]);

        let xb0 = &xs[0][blk_idx];
        let xb1 = &xs[1][blk_idx];
        let xb2 = &xs[2][blk_idx];
        let xb3 = &xs[3][blk_idx];

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();
        let mut sb = [0i32; 4];

        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];

            // SAFETY: `ql` is 64 bytes, `qh` is 32 bytes, each `xb.qs` is 256 i8s.
            unsafe {
                let ql0 = _mm256_loadu_si256(ql.as_ptr() as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql.as_ptr().add(32) as *const __m256i);
                let qh_v = _mm256_loadu_si256(qh.as_ptr() as *const __m256i);

                let q1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh_v, mask_03), 4),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 2), mask_03), 4),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 4), mask_03), 4),
                );
                let q4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 6), mask_03), 4),
                );

                let qs_arr = [q1, q2, q3, q4];
                for (k, &qv) in qs_arr.iter().enumerate() {
                    let sc0 = sc[k * 2] as i8 as i32;
                    let sc1 = sc[k * 2 + 1] as i8 as i32;
                    let sc_v = _mm256_set_m128i(_mm_set1_epi32(sc1), _mm_set1_epi32(sc0));
                    let x_off = half * 128 + k * 32;
                    let b_off = half * 8 + k * 2;

                    macro_rules! step_x6 {
                        ($xb:expr, $acc:expr, $sb_idx:expr) => {
                            let xv =
                                _mm256_loadu_si256($xb.qs.as_ptr().add(x_off) as *const __m256i);
                            let dot32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), qv, xv);
                            $acc = _mm256_add_epi32($acc, _mm256_mullo_epi32(dot32, sc_v));
                            sb[$sb_idx] += sc0 * ($xb.bsums[b_off] as i32)
                                + sc1 * ($xb.bsums[b_off + 1] as i32);
                        };
                    }
                    step_x6!(xb0, acc0, 0);
                    step_x6!(xb1, acc1, 1);
                    step_x6!(xb2, acc2, 2);
                    step_x6!(xb3, acc3, 3);
                }
            }
        }
        // SAFETY: `acc0..acc3` are valid `__m256i` registers.
        unsafe {
            sums[0] += d * xb0.d * ((hsum_i32_256(acc0) - 32 * sb[0]) as f32);
            sums[1] += d * xb1.d * ((hsum_i32_256(acc1) - 32 * sb[1]) as f32);
            sums[2] += d * xb2.d * ((hsum_i32_256(acc2) - 32 * sb[2]) as f32);
            sums[3] += d * xb3.d * ((hsum_i32_256(acc3) - 32 * sb[3]) as f32);
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequantize_row;
    use piston_gguf::GgmlType;

    fn make_test_block(ty: GgmlType, bytes_len: usize) -> Vec<u8> {
        let mut raw = vec![0u8; bytes_len];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 37 + 13) % 256) as u8;
        }
        match ty {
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
        raw
    }

    #[test]
    fn q8_k_kernels_match_dequantize_reference() {
        let x: Vec<f32> = (0..512).map(|i| ((i as f32) - 256.0) * 0.01).collect();
        let simd = SimdCaps::detect();
        let mut x_q8_scalar = [BlockQ8K::default(); 2];
        quantize_row_q8_k_scalar(&x, &mut x_q8_scalar);

        let mut x_q8_simd = [BlockQ8K::default(); 2];
        quantize_row_q8_k(&x, &mut x_q8_simd, simd);
        for (a, b) in x_q8_scalar.iter().zip(x_q8_simd.iter()) {
            assert!((a.d - b.d).abs() < 1e-6);
            assert_eq!(a.bsums, b.bsums);
        }

        for (ty, blk_bytes) in [
            (GgmlType::Q8_0, 8 * 34),
            (GgmlType::Q4K, 144),
            (GgmlType::Q5K, 176),
            (GgmlType::Q6K, 210),
            (GgmlType::Iq4Xs, 136),
        ] {
            let mut raw = make_test_block(ty, blk_bytes);
            raw.extend_from_slice(&make_test_block(ty, blk_bytes));
            let mut dequant = vec![0.0f32; 512];
            dequantize_row(ty, &raw, &mut dequant).unwrap();
            let ref_dot: f32 = dequant.iter().zip(x.iter()).map(|(a, b)| a * b).sum();

            let q8_dot = match ty {
                GgmlType::Q8_0 => vec_dot_q8_0_q8_k(&raw, &x_q8_simd, simd),
                GgmlType::Q4K => vec_dot_q4_k_q8_k(&raw, &x_q8_simd, simd),
                GgmlType::Q5K => vec_dot_q5_k_q8_k(&raw, &x_q8_simd, simd),
                GgmlType::Q6K => vec_dot_q6_k_q8_k(&raw, &x_q8_simd, simd),
                GgmlType::Iq4Xs => vec_dot_iq4_xs_q8_k(&raw, &x_q8_simd, simd),
                _ => unreachable!(),
            };
            let rel_err = (ref_dot - q8_dot).abs() / ref_dot.abs().max(1.0);
            assert!(
                rel_err < 0.02,
                "Q8_K mismatch for {ty}: ref={ref_dot}, q8_dot={q8_dot}, rel_err={rel_err}"
            );

            // Also verify scalar Q8_K matches SIMD Q8_K closely.
            let scalar_q8_dot = match ty {
                GgmlType::Q8_0 => vec_dot_q8_0_q8_k_scalar(&raw, &x_q8_simd),
                GgmlType::Q4K => vec_dot_q4_k_q8_k_scalar(&raw, &x_q8_simd),
                GgmlType::Q5K => vec_dot_q5_k_q8_k_scalar(&raw, &x_q8_simd),
                GgmlType::Q6K => vec_dot_q6_k_q8_k_scalar(&raw, &x_q8_simd),
                GgmlType::Iq4Xs => vec_dot_iq4_xs_q8_k_scalar(&raw, &x_q8_simd),
                _ => unreachable!(),
            };
            assert!(
                (scalar_q8_dot - q8_dot).abs() < 1e-2,
                "SIMD vs scalar Q8_K mismatch for {ty}: scalar={scalar_q8_dot}, simd={q8_dot}"
            );
        }
    }
}
