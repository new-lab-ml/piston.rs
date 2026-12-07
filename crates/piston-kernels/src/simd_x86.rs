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
unsafe fn hsum4_i32_to_ps(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128 {
    let t0 = _mm256_unpacklo_epi32(a0, a1);
    let t1 = _mm256_unpackhi_epi32(a0, a1);
    let s01 = _mm256_add_epi32(t0, t1);
    let t2 = _mm256_unpacklo_epi32(a2, a3);
    let t3 = _mm256_unpackhi_epi32(a2, a3);
    let s23 = _mm256_add_epi32(t2, t3);
    let u0 = _mm256_unpacklo_epi64(s01, s23);
    let u1 = _mm256_unpackhi_epi64(s01, s23);
    let sum256 = _mm256_add_epi32(u0, u1);
    let lo = _mm256_castsi256_si128(sum256);
    let hi = _mm256_extracti128_si256::<1>(sum256);
    _mm_cvtepi32_ps(_mm_add_epi32(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_k4_scales_mins(scales: &[u8]) -> __m256i {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let u0 = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let u1 = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let u2 = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);
    let utmp3 = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
    let utmp2 = u1 & KMASK1;
    let utmp1 = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
    let utmp0 = u0 & KMASK1;
    // Lower 128 bits = sc0..sc7 (u16x8); upper 128 bits = m0..m7 (u16x8)
    _mm256_cvtepu8_epi16(_mm_set_epi32(
        utmp3 as i32,
        utmp2 as i32,
        utmp1 as i32,
        utmp0 as i32,
    ))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn broadcast_i16_from_lane(scales_256: __m256i, idx: usize) -> __m256i {
    let b0 = (idx * 2) as i8;
    let b1 = (idx * 2 + 1) as i8;
    let shuf = _mm256_set_epi8(
        b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1,
        b0, b1, b0, b1, b0, b1, b0, b1, b0,
    );
    _mm256_shuffle_epi8(scales_256, shuf)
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
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);

            // SAFETY: `qs` is 128 bytes (`c < 4`, `c*32 + 32 <= 128`); `xb.qs` is 256 i8s (`c*64 + 64 <= 256`).
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

                let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);

                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_lo, vsc1));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_hi, vsc2));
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
    // SAFETY: Runtime CPUID check guarantees AVX2; `vpmaddwd` has higher throughput than `vpmulld`.
    unsafe { vec_dot_q4_k_q8_k_avx2(weights, x_q8) }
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
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);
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

                let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);

                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_lo, vsc1));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p_hi, vsc2));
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
    // SAFETY: Runtime CPUID check guarantees AVX2; `vpmaddwd` has higher throughput than `vpmulld`.
    unsafe { vec_dot_q5_k_q8_k_avx2(weights, x_q8) }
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
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2 and FMA.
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
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
unsafe fn vec_dot_q4_k_q8_k_x4_vnni(weights: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
    // SAFETY: AVX2+FMA is available whenever AVX-512 VNNI is available; `vpmaddwd` avoids slow `vpmulld`.
    unsafe { vec_dot_q4_k_q8_k_x4_avx2(weights, xs) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_q8_k_x4_avx2(weights: &[u8], xs: [&[BlockQ8K]; 4]) -> [f32; 4] {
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
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);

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
                        let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                        let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                        $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(p_lo, vsc1));
                        $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(p_hi, vsc2));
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
        // SAFETY: `acc0..acc3` are valid `__m256i` registers and `sums` is 4 f32s.
        unsafe {
            let sumi = hsum4_i32_to_ps(acc0, acc1, acc2, acc3);
            let vd = _mm_set1_ps(d);
            let vdmin = _mm_set1_ps(dmin);
            let vsm = _mm_cvtepi32_ps(_mm_set_epi32(sm[3], sm[2], sm[1], sm[0]));
            let vxb_d = _mm_set_ps(xb3.d, xb2.d, xb1.d, xb0.d);
            let term = _mm_mul_ps(vxb_d, _mm_fmsub_ps(vd, sumi, _mm_mul_ps(vdmin, vsm)));
            let cur = _mm_loadu_ps(sums.as_ptr());
            _mm_storeu_ps(sums.as_mut_ptr(), _mm_add_ps(cur, term));
        }
    }
    sums
}

/// Computes `Q4_K · Q8_K` for 8 `Q8_K` vectors simultaneously, decoding each weight block once.
pub fn vec_dot_q4_k_q8_k_x8(weights: &[u8], xs: [&[BlockQ8K]; 8], simd: SimdCaps) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2 and FMA.
        return unsafe { vec_dot_q4_k_q8_k_x8_avx2(weights, xs) };
    }
    let lo = vec_dot_q4_k_q8_k_x4(weights, [xs[0], xs[1], xs[2], xs[3]], simd);
    let hi = vec_dot_q4_k_q8_k_x4(weights, [xs[4], xs[5], xs[6], xs[7]], simd);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_q8_k_x8_avx2(weights: &[u8], xs: [&[BlockQ8K]; 8]) -> [f32; 8] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sum_lo = _mm_setzero_ps();
    let mut sum_hi = _mm_setzero_ps();

    for (blk_idx, block) in weights.as_chunks::<144>().0.iter().enumerate() {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];

        let mut acc = [_mm256_setzero_si256(); 8];
        let mut sm = [0i32; 8];

        for c in 0..4 {
            let j = c * 2;
            let (sc1, m1) = get_scale_min_k4(j, scales);
            let (sc2, m2) = get_scale_min_k4(j + 1, scales);
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);

            // SAFETY: `qs` is 128 bytes, each `xs[i][blk_idx].qs` is 256 i8s.
            unsafe {
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                for i in 0..8 {
                    let xb = &xs[i][blk_idx];
                    let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                    let x_hi =
                        _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
                    let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                    let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_lo, vsc1));
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_hi, vsc2));
                    sm[i] += (m1 as i32) * (xb.bsums[c * 4] as i32 + xb.bsums[c * 4 + 1] as i32)
                        + (m2 as i32) * (xb.bsums[c * 4 + 2] as i32 + xb.bsums[c * 4 + 3] as i32);
                }
            }
        }
        // SAFETY: `acc[0..8]` are valid `__m256i` registers.
        unsafe {
            let vd = _mm_set1_ps(d);
            let vdmin = _mm_set1_ps(dmin);

            let s03 = hsum4_i32_to_ps(acc[0], acc[1], acc[2], acc[3]);
            let sm03 = _mm_cvtepi32_ps(_mm_set_epi32(sm[3], sm[2], sm[1], sm[0]));
            let xd03 = _mm_set_ps(
                xs[3][blk_idx].d,
                xs[2][blk_idx].d,
                xs[1][blk_idx].d,
                xs[0][blk_idx].d,
            );
            sum_lo = _mm_fmadd_ps(xd03, _mm_fmsub_ps(vd, s03, _mm_mul_ps(vdmin, sm03)), sum_lo);

            let s47 = hsum4_i32_to_ps(acc[4], acc[5], acc[6], acc[7]);
            let sm47 = _mm_cvtepi32_ps(_mm_set_epi32(sm[7], sm[6], sm[5], sm[4]));
            let xd47 = _mm_set_ps(
                xs[7][blk_idx].d,
                xs[6][blk_idx].d,
                xs[5][blk_idx].d,
                xs[4][blk_idx].d,
            );
            sum_hi = _mm_fmadd_ps(xd47, _mm_fmsub_ps(vd, s47, _mm_mul_ps(vdmin, sm47)), sum_hi);
        }
    }
    let mut out = [0.0f32; 8];
    // SAFETY: `out` has 8 f32 elements on the stack.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum_lo);
        _mm_storeu_ps(out.as_mut_ptr().add(4), sum_hi);
    }
    out
}

/// Computes `Q5_K · Q8_K` for 4 `Q8_K` vectors simultaneously, decoding each weight block once.
pub fn vec_dot_q5_k_q8_k_x4(weights: &[u8], xs: [&[BlockQ8K]; 4], simd: SimdCaps) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2 and FMA.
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
#[target_feature(enable = "avx2,fma")]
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
            let vsc1 = _mm256_set1_epi16(sc1 as i16);
            let vsc2 = _mm256_set1_epi16(sc2 as i16);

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
                        let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                        let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                        $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(p_lo, vsc1));
                        $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(p_hi, vsc2));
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
        // SAFETY: `acc0..acc3` are valid `__m256i` registers and `sums` is 4 f32s.
        unsafe {
            let sumi = hsum4_i32_to_ps(acc0, acc1, acc2, acc3);
            let vd = _mm_set1_ps(d);
            let vdmin = _mm_set1_ps(dmin);
            let vsm = _mm_cvtepi32_ps(_mm_set_epi32(sm[3], sm[2], sm[1], sm[0]));
            let vxb_d = _mm_set_ps(xb3.d, xb2.d, xb1.d, xb0.d);
            let term = _mm_mul_ps(vxb_d, _mm_fmsub_ps(vd, sumi, _mm_mul_ps(vdmin, vsm)));
            let cur = _mm_loadu_ps(sums.as_ptr());
            _mm_storeu_ps(sums.as_mut_ptr(), _mm_add_ps(cur, term));
        }
    }
    sums
}

/// Computes `Q6_K · Q8_K` for 4 `Q8_K` vectors simultaneously, decoding each weight block once.
pub fn vec_dot_q6_k_q8_k_x4(weights: &[u8], xs: [&[BlockQ8K]; 4], simd: SimdCaps) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2 and FMA.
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
#[target_feature(enable = "avx2,fma")]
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

        // SAFETY: `sc_all` is 16 bytes; each `xb.bsums` is 16 i16s (32 bytes).
        let sb = unsafe {
            let scales_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_all.as_ptr() as *const __m128i));
            [
                hsum_i32_256(_mm256_madd_epi16(
                    _mm256_loadu_si256(xb0.bsums.as_ptr() as *const __m256i),
                    scales_i16,
                )),
                hsum_i32_256(_mm256_madd_epi16(
                    _mm256_loadu_si256(xb1.bsums.as_ptr() as *const __m256i),
                    scales_i16,
                )),
                hsum_i32_256(_mm256_madd_epi16(
                    _mm256_loadu_si256(xb2.bsums.as_ptr() as *const __m256i),
                    scales_i16,
                )),
                hsum_i32_256(_mm256_madd_epi16(
                    _mm256_loadu_si256(xb3.bsums.as_ptr() as *const __m256i),
                    scales_i16,
                )),
            ]
        };

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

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
                    let sc0 = sc[k * 2] as i8 as i16;
                    let sc1 = sc[k * 2 + 1] as i8 as i16;
                    let sc_v = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
                    let x_off = half * 128 + k * 32;

                    macro_rules! step_x6 {
                        ($xb:expr, $acc:expr) => {
                            let xv =
                                _mm256_loadu_si256($xb.qs.as_ptr().add(x_off) as *const __m256i);
                            let prod16 = _mm256_maddubs_epi16(qv, xv);
                            $acc = _mm256_add_epi32($acc, _mm256_madd_epi16(prod16, sc_v));
                        };
                    }
                    step_x6!(xb0, acc0);
                    step_x6!(xb1, acc1);
                    step_x6!(xb2, acc2);
                    step_x6!(xb3, acc3);
                }
            }
        }
        // SAFETY: `acc0..acc3` are valid `__m256i` registers.
        unsafe {
            let sumi = hsum4_i32_to_ps(acc0, acc1, acc2, acc3);
            let vsb = _mm_cvtepi32_ps(_mm_set_epi32(sb[3], sb[2], sb[1], sb[0]));
            let diff = _mm_fnmadd_ps(_mm_set1_ps(32.0), vsb, sumi);
            let xd = _mm_set_ps(xb3.d, xb2.d, xb1.d, xb0.d);
            let cur = _mm_loadu_ps(sums.as_ptr());
            _mm_storeu_ps(
                sums.as_mut_ptr(),
                _mm_fmadd_ps(_mm_mul_ps(_mm_set1_ps(d), xd), diff, cur),
            );
        }
    }
    sums
}

/// Computes `Q6_K · Q8_K` for 8 `Q8_K` vectors simultaneously, decoding each weight block once.
pub fn vec_dot_q6_k_q8_k_x8(weights: &[u8], xs: [&[BlockQ8K]; 8], simd: SimdCaps) -> [f32; 8] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check via `SimdCaps` guarantees AVX2 and FMA.
        return unsafe { vec_dot_q6_k_q8_k_x8_avx2(weights, xs) };
    }
    let lo = vec_dot_q6_k_q8_k_x4(weights, [xs[0], xs[1], xs[2], xs[3]], simd);
    let hi = vec_dot_q6_k_q8_k_x4(weights, [xs[4], xs[5], xs[6], xs[7]], simd);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6_k_q8_k_x8_avx2(weights: &[u8], xs: [&[BlockQ8K]; 8]) -> [f32; 8] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut sum_lo = _mm_setzero_ps();
    let mut sum_hi = _mm_setzero_ps();

    for (blk_idx, block) in weights.as_chunks::<210>().0.iter().enumerate() {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = read_f16_le(&block[208..210]);

        // SAFETY: `sc_all` is 16 bytes; each `xs[i][blk_idx].bsums` is 32 bytes.
        let mut sb = [0i32; 8];
        unsafe {
            let scales_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_all.as_ptr() as *const __m128i));
            for i in 0..8 {
                sb[i] = hsum_i32_256(_mm256_madd_epi16(
                    _mm256_loadu_si256(xs[i][blk_idx].bsums.as_ptr() as *const __m256i),
                    scales_i16,
                ));
            }
        }

        let mut acc = [_mm256_setzero_si256(); 8];
        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];

            // SAFETY: `ql` is 64 bytes, `qh` is 32 bytes, each `xs[i][blk_idx].qs` is 256 i8s.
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
                    let sc0 = sc[k * 2] as i8 as i16;
                    let sc1 = sc[k * 2 + 1] as i8 as i16;
                    let sc_v = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
                    let x_off = half * 128 + k * 32;
                    for i in 0..8 {
                        let xv = _mm256_loadu_si256(
                            xs[i][blk_idx].qs.as_ptr().add(x_off) as *const __m256i
                        );
                        let prod16 = _mm256_maddubs_epi16(qv, xv);
                        acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(prod16, sc_v));
                    }
                }
            }
        }
        // SAFETY: `acc[0..8]` are valid `__m256i` registers.
        unsafe {
            let vd = _mm_set1_ps(d);
            let v32 = _mm_set1_ps(32.0);

            let s03 = hsum4_i32_to_ps(acc[0], acc[1], acc[2], acc[3]);
            let sb03 = _mm_cvtepi32_ps(_mm_set_epi32(sb[3], sb[2], sb[1], sb[0]));
            let xd03 = _mm_set_ps(
                xs[3][blk_idx].d,
                xs[2][blk_idx].d,
                xs[1][blk_idx].d,
                xs[0][blk_idx].d,
            );
            sum_lo = _mm_fmadd_ps(_mm_mul_ps(vd, xd03), _mm_fnmadd_ps(v32, sb03, s03), sum_lo);

            let s47 = hsum4_i32_to_ps(acc[4], acc[5], acc[6], acc[7]);
            let sb47 = _mm_cvtepi32_ps(_mm_set_epi32(sb[7], sb[6], sb[5], sb[4]));
            let xd47 = _mm_set_ps(
                xs[7][blk_idx].d,
                xs[6][blk_idx].d,
                xs[5][blk_idx].d,
                xs[4][blk_idx].d,
            );
            sum_hi = _mm_fmadd_ps(_mm_mul_ps(vd, xd47), _mm_fnmadd_ps(v32, sb47, s47), sum_hi);
        }
    }
    let mut out = [0.0f32; 8];
    // SAFETY: `out` has 8 f32 elements on the stack.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum_lo);
        _mm_storeu_ps(out.as_mut_ptr().add(4), sum_hi);
    }
    out
}

/// Computes `Q4_K · Q8_K` for 2 rows simultaneously, sharing the L1 load of `x_q8`.
pub fn vec_dot_q4_k_q8_k_rows2(
    w0: &[u8],
    w1: &[u8],
    x_q8: &[BlockQ8K],
    simd: SimdCaps,
) -> [f32; 2] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX2, FMA, and F16C.
        return unsafe { vec_dot_q4_k_q8_k_rows2_avx2(w0, w1, x_q8) };
    }
    [
        vec_dot_q4_k_q8_k(w0, x_q8, simd),
        vec_dot_q4_k_q8_k(w1, x_q8, simd),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_k_q8_k_rows2_avx2(w0: &[u8], w1: &[u8], x_q8: &[BlockQ8K]) -> [f32; 2] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sum01 = _mm_setzero_ps();

    for ((b0, b1), xb) in w0
        .as_chunks::<144>()
        .0
        .iter()
        .zip(w1.as_chunks::<144>().0.iter())
        .zip(x_q8.iter())
    {
        // SAFETY: `b0` and `b1` are 144 bytes; `xb` is a `BlockQ8K`.
        unsafe {
            let d0_raw = u32::from_le_bytes([b0[0], b0[1], b0[2], b0[3]]) as u64;
            let d1_raw = u32::from_le_bytes([b1[0], b1[1], b1[2], b1[3]]) as u64;
            let dd = _mm_cvtph_ps(_mm_cvtsi64_si128((d0_raw | (d1_raw << 32)) as i64));

            let ms0 = unpack_k4_scales_mins(&b0[4..16]);
            let ms1 = unpack_k4_scales_mins(&b1[4..16]);

            let bsums_v = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_castsi256_si128(bsums_v),
                _mm256_extracti128_si256::<1>(bsums_v),
            );
            let prod_m0 = _mm_madd_epi16(_mm256_extracti128_si256::<1>(ms0), q8s);
            let prod_m1 = _mm_madd_epi16(_mm256_extracti128_si256::<1>(ms1), q8s);

            let sc0_256 =
                _mm256_set_m128i(_mm256_castsi256_si128(ms0), _mm256_castsi256_si128(ms0));
            let sc1_256 =
                _mm256_set_m128i(_mm256_castsi256_si128(ms1), _mm256_castsi256_si128(ms1));

            let qs0 = &b0[16..144];
            let qs1 = &b1[16..144];
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();

            for c in 0..4 {
                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);

                let j = c * 2;
                let q0_raw = _mm256_loadu_si256(qs0.as_ptr().add(c * 32) as *const __m256i);
                let q0_lo = _mm256_and_si256(q0_raw, mask_0f);
                let q0_hi = _mm256_and_si256(_mm256_srli_epi16(q0_raw, 4), mask_0f);
                let p0_lo = _mm256_maddubs_epi16(q0_lo, x_lo);
                let p0_hi = _mm256_maddubs_epi16(q0_hi, x_hi);
                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_madd_epi16(p0_lo, broadcast_i16_from_lane(sc0_256, j)),
                );
                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_madd_epi16(p0_hi, broadcast_i16_from_lane(sc0_256, j + 1)),
                );

                let q1_raw = _mm256_loadu_si256(qs1.as_ptr().add(c * 32) as *const __m256i);
                let q1_lo = _mm256_and_si256(q1_raw, mask_0f);
                let q1_hi = _mm256_and_si256(_mm256_srli_epi16(q1_raw, 4), mask_0f);
                let p1_lo = _mm256_maddubs_epi16(q1_lo, x_lo);
                let p1_hi = _mm256_maddubs_epi16(q1_hi, x_hi);
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_madd_epi16(p1_lo, broadcast_i16_from_lane(sc1_256, j)),
                );
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_madd_epi16(p1_hi, broadcast_i16_from_lane(sc1_256, j + 1)),
                );
            }

            let h4 = hsum4_i32_to_ps(
                acc0,
                acc1,
                _mm256_zextsi128_si256(prod_m0),
                _mm256_zextsi128_si256(prod_m1),
            );
            let vsumm = _mm_movehl_ps(h4, h4);
            let vd = _mm_permute_ps::<0b10_00_10_00>(dd);
            let vdmin = _mm_permute_ps::<0b11_01_11_01>(dd);
            let diff = _mm_fmsub_ps(vd, h4, _mm_mul_ps(vdmin, vsumm));
            sum01 = _mm_fmadd_ps(_mm_set1_ps(xb.d), diff, sum01);
        }
    }
    let mut out = [0.0f32; 4];
    // SAFETY: `out` has 4 f32s on stack.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum01);
    }
    [out[0], out[1]]
}

/// Computes `Q5_K · Q8_K` for 2 rows simultaneously, sharing the L1 load of `x_q8`.
pub fn vec_dot_q5_k_q8_k_rows2(
    w0: &[u8],
    w1: &[u8],
    x_q8: &[BlockQ8K],
    simd: SimdCaps,
) -> [f32; 2] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX2, FMA, and F16C.
        return unsafe { vec_dot_q5_k_q8_k_rows2_avx2(w0, w1, x_q8) };
    }
    [
        vec_dot_q5_k_q8_k(w0, x_q8, simd),
        vec_dot_q5_k_q8_k(w1, x_q8, simd),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5_k_q8_k_rows2_avx2(w0: &[u8], w1: &[u8], x_q8: &[BlockQ8K]) -> [f32; 2] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let mut sum01 = _mm_setzero_ps();

    for ((b0, b1), xb) in w0
        .as_chunks::<176>()
        .0
        .iter()
        .zip(w1.as_chunks::<176>().0.iter())
        .zip(x_q8.iter())
    {
        // SAFETY: `b0` and `b1` are 176 bytes; `xb` is a `BlockQ8K`.
        unsafe {
            let d0_raw = u32::from_le_bytes([b0[0], b0[1], b0[2], b0[3]]) as u64;
            let d1_raw = u32::from_le_bytes([b1[0], b1[1], b1[2], b1[3]]) as u64;
            let dd = _mm_cvtph_ps(_mm_cvtsi64_si128((d0_raw | (d1_raw << 32)) as i64));

            let ms0 = unpack_k4_scales_mins(&b0[4..16]);
            let ms1 = unpack_k4_scales_mins(&b1[4..16]);

            let bsums_v = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_castsi256_si128(bsums_v),
                _mm256_extracti128_si256::<1>(bsums_v),
            );
            let prod_m0 = _mm_madd_epi16(_mm256_extracti128_si256::<1>(ms0), q8s);
            let prod_m1 = _mm_madd_epi16(_mm256_extracti128_si256::<1>(ms1), q8s);

            let sc0_256 =
                _mm256_set_m128i(_mm256_castsi256_si128(ms0), _mm256_castsi256_si128(ms0));
            let sc1_256 =
                _mm256_set_m128i(_mm256_castsi256_si128(ms1), _mm256_castsi256_si128(ms1));

            let qh0_v = _mm256_loadu_si256(b0[16..48].as_ptr() as *const __m256i);
            let qh1_v = _mm256_loadu_si256(b1[16..48].as_ptr() as *const __m256i);
            let qs0 = &b0[48..176];
            let qs1 = &b1[48..176];
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();

            for c in 0..4 {
                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
                let j = c * 2;
                let u1 = _mm256_set1_epi8((1u8 << j) as i8);
                let u2 = _mm256_set1_epi8((2u8 << j) as i8);

                let q0_raw = _mm256_loadu_si256(qs0.as_ptr().add(c * 32) as *const __m256i);
                let h0_1 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh0_v, u1), u1), bit16);
                let h0_2 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh0_v, u2), u2), bit16);
                let q0_lo = _mm256_add_epi8(_mm256_and_si256(q0_raw, mask_0f), h0_1);
                let q0_hi = _mm256_add_epi8(
                    _mm256_and_si256(_mm256_srli_epi16(q0_raw, 4), mask_0f),
                    h0_2,
                );
                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q0_lo, x_lo),
                        broadcast_i16_from_lane(sc0_256, j),
                    ),
                );
                acc0 = _mm256_add_epi32(
                    acc0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q0_hi, x_hi),
                        broadcast_i16_from_lane(sc0_256, j + 1),
                    ),
                );

                let q1_raw = _mm256_loadu_si256(qs1.as_ptr().add(c * 32) as *const __m256i);
                let h1_1 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh1_v, u1), u1), bit16);
                let h1_2 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh1_v, u2), u2), bit16);
                let q1_lo = _mm256_add_epi8(_mm256_and_si256(q1_raw, mask_0f), h1_1);
                let q1_hi = _mm256_add_epi8(
                    _mm256_and_si256(_mm256_srli_epi16(q1_raw, 4), mask_0f),
                    h1_2,
                );
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q1_lo, x_lo),
                        broadcast_i16_from_lane(sc1_256, j),
                    ),
                );
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q1_hi, x_hi),
                        broadcast_i16_from_lane(sc1_256, j + 1),
                    ),
                );
            }

            let h4 = hsum4_i32_to_ps(
                acc0,
                acc1,
                _mm256_zextsi128_si256(prod_m0),
                _mm256_zextsi128_si256(prod_m1),
            );
            let vsumm = _mm_movehl_ps(h4, h4);
            let vd = _mm_permute_ps::<0b10_00_10_00>(dd);
            let vdmin = _mm_permute_ps::<0b11_01_11_01>(dd);
            let diff = _mm_fmsub_ps(vd, h4, _mm_mul_ps(vdmin, vsumm));
            sum01 = _mm_fmadd_ps(_mm_set1_ps(xb.d), diff, sum01);
        }
    }
    let mut out = [0.0f32; 4];
    // SAFETY: `out` has 4 f32s on stack.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum01);
    }
    [out[0], out[1]]
}

/// Computes `Q6_K · Q8_K` for 2 rows simultaneously, sharing the L1 load of `x_q8`.
pub fn vec_dot_q6_k_q8_k_rows2(
    w0: &[u8],
    w1: &[u8],
    x_q8: &[BlockQ8K],
    simd: SimdCaps,
) -> [f32; 2] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX2, FMA, and F16C.
        return unsafe { vec_dot_q6_k_q8_k_rows2_avx2(w0, w1, x_q8) };
    }
    [
        vec_dot_q6_k_q8_k(w0, x_q8, simd),
        vec_dot_q6_k_q8_k(w1, x_q8, simd),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q6_k_q8_k_rows2_avx2(w0: &[u8], w1: &[u8], x_q8: &[BlockQ8K]) -> [f32; 2] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mut sum01 = _mm_setzero_ps();

    for ((b0, b1), xb) in w0
        .as_chunks::<210>()
        .0
        .iter()
        .zip(w1.as_chunks::<210>().0.iter())
        .zip(x_q8.iter())
    {
        // SAFETY: `b0` and `b1` are 210 bytes; `xb` is a `BlockQ8K`.
        unsafe {
            let d01_u32 = u16::from_le_bytes([b0[208], b0[209]]) as u32
                | ((u16::from_le_bytes([b1[208], b1[209]]) as u32) << 16);
            let dd = _mm_cvtph_ps(_mm_cvtsi32_si128(d01_u32 as i32));

            let bsums_v = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let sc0_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b0[192..208].as_ptr() as *const __m128i));
            let sc1_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b1[192..208].as_ptr() as *const __m128i));
            let sb0 = _mm256_madd_epi16(bsums_v, sc0_i16);
            let sb1 = _mm256_madd_epi16(bsums_v, sc1_i16);

            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();

            for half in 0..2 {
                let x_off = half * 128;
                let ql_off = half * 64;
                let qh_off = half * 32;
                let sc_off = half * 8;

                let x0 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off) as *const __m256i);
                let x1 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off + 32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off + 64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off + 96) as *const __m256i);

                macro_rules! accum_q6_row {
                    ($b:expr, $acc:expr) => {
                        let ql0 = _mm256_loadu_si256($b.as_ptr().add(ql_off) as *const __m256i);
                        let ql1 =
                            _mm256_loadu_si256($b.as_ptr().add(ql_off + 32) as *const __m256i);
                        let qh_v =
                            _mm256_loadu_si256($b.as_ptr().add(128 + qh_off) as *const __m256i);
                        let sc = &$b[192 + sc_off..192 + sc_off + 8];

                        let q1 = _mm256_or_si256(
                            _mm256_and_si256(ql0, mask_0f),
                            _mm256_slli_epi16(_mm256_and_si256(qh_v, mask_03), 4),
                        );
                        let sc_v0 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[1] as i8 as i16),
                            _mm_set1_epi16(sc[0] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x0), sc_v0),
                        );

                        let q2 = _mm256_or_si256(
                            _mm256_and_si256(ql1, mask_0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, 2), mask_03),
                                4,
                            ),
                        );
                        let sc_v1 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[3] as i8 as i16),
                            _mm_set1_epi16(sc[2] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x1), sc_v1),
                        );

                        let q3 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, 4), mask_03),
                                4,
                            ),
                        );
                        let sc_v2 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[5] as i8 as i16),
                            _mm_set1_epi16(sc[4] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x2), sc_v2),
                        );

                        let q4 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, 6), mask_03),
                                4,
                            ),
                        );
                        let sc_v3 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[7] as i8 as i16),
                            _mm_set1_epi16(sc[6] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x3), sc_v3),
                        );
                    };
                }
                accum_q6_row!(b0, acc0);
                accum_q6_row!(b1, acc1);
            }

            let h4 = hsum4_i32_to_ps(acc0, acc1, sb0, sb1);
            let vsb = _mm_movehl_ps(h4, h4);
            let diff = _mm_fnmadd_ps(_mm_set1_ps(32.0), vsb, h4);
            let vd = _mm_mul_ps(dd, _mm_set1_ps(xb.d));
            sum01 = _mm_fmadd_ps(vd, diff, sum01);
        }
    }
    let mut out = [0.0f32; 4];
    // SAFETY: `out` has 4 f32s on stack.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum01);
    }
    [out[0], out[1]]
}

/// Computes `Q4_K · Q8_K` for `count <= 16` (`16`, `8`, or `4`) columns stored in block-major layout
/// (`xs_blk_major[blk_idx * batch_stride + col_off + i]`), decoding each weight block once.
pub fn vec_dot_q4_k_q8_k_blk<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
    simd: SimdCaps,
) -> [f32; N] {
    #[cfg(target_arch = "x86_64")]
    if N == 16 && simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe {
            vec_dot_q4_k_q8_k_blk_vl::<N>(weights, xs_blk_major, batch_stride, col_off)
        };
    }
    #[cfg(target_arch = "x86_64")]
    if N <= 8 && simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe {
            vec_dot_q4_k_q8_k_blk_vl::<N>(weights, xs_blk_major, batch_stride, col_off)
        };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check guarantees AVX2 and FMA.
        return unsafe {
            vec_dot_q4_k_q8_k_blk_avx2::<N>(weights, xs_blk_major, batch_stride, col_off)
        };
    }
    let _ = simd;
    [0.0f32; N]
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn vec_dot_q4_k_q8_k_blk_vl<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> [f32; N] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sums = [0.0f32; N];

    for (blk_idx, block) in weights.as_chunks::<144>().0.iter().enumerate() {
        // SAFETY: Caller guarantees `xs_blk_major` has `blocks_len * batch_stride` elements.
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        // SAFETY: `block` is 144 bytes; `xs_blk[0..N]` are in-bounds `BlockQ8K`.
        unsafe {
            let dd_raw = i32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            let dd = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_raw));
            let vd = _mm_permute_ps::<0x00>(dd);
            let vdmin = _mm_permute_ps::<0x55>(dd);

            let ms = unpack_k4_scales_mins(&block[4..16]);
            let m128 = _mm256_extracti128_si256::<1>(ms);
            let sc128 = _mm256_castsi256_si128(ms);
            let scales_256 = _mm256_set_m128i(sc128, sc128);
            let qs = &block[16..144];

            let mut acc = [_mm256_setzero_si256(); N];
            for c in 0..4 {
                let j = c * 2;
                let vsc1 = broadcast_i16_from_lane(scales_256, j);
                let vsc2 = broadcast_i16_from_lane(scales_256, j + 1);
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                for i in 0..N {
                    let x_ptr = (*xs_blk.add(i)).qs.as_ptr();
                    let x_lo = _mm256_loadu_si256(x_ptr.add(c * 64) as *const __m256i);
                    let x_hi = _mm256_loadu_si256(x_ptr.add(c * 64 + 32) as *const __m256i);
                    let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                    let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_lo, vsc1));
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_hi, vsc2));
                }
            }

            let mut g = 0usize;
            while g + 4 <= N {
                let s = hsum4_i32_to_ps(acc[g], acc[g + 1], acc[g + 2], acc[g + 3]);
                let mut sm = [0i32; 4];
                for k in 0..4 {
                    let bsums_v =
                        _mm256_loadu_si256((*xs_blk.add(g + k)).bsums.as_ptr() as *const __m256i);
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(bsums_v),
                        _mm256_extracti128_si256::<1>(bsums_v),
                    );
                    let p = _mm_madd_epi16(m128, q8s);
                    let p2 = _mm_add_epi32(p, _mm_srli_si128::<8>(p));
                    let p1 = _mm_add_epi32(p2, _mm_srli_si128::<4>(p2));
                    sm[k] = _mm_cvtsi128_si32(p1);
                }
                let sm_f = _mm_cvtepi32_ps(_mm_set_epi32(sm[3], sm[2], sm[1], sm[0]));
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let cur = _mm_loadu_ps(sums.as_ptr().add(g));
                let term = _mm_mul_ps(xd, _mm_fmsub_ps(vd, s, _mm_mul_ps(vdmin, sm_f)));
                _mm_storeu_ps(sums.as_mut_ptr().add(g), _mm_add_ps(cur, term));
                g += 4;
            }
        }
    }
    sums
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q4_k_q8_k_blk_avx2<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> [f32; N] {
    if N > 8 {
        let mut out = [0.0f32; N];
        let half = N / 2;
        if half == 8 {
            // SAFETY: Runtime CPUID check guarantees AVX2 and FMA.
            let lo = unsafe {
                vec_dot_q4_k_q8_k_blk_avx2::<8>(weights, xs_blk_major, batch_stride, col_off)
            };
            // SAFETY: Same.
            let hi = unsafe {
                vec_dot_q4_k_q8_k_blk_avx2::<8>(weights, xs_blk_major, batch_stride, col_off + 8)
            };
            out[..8].copy_from_slice(&lo);
            out[8..16].copy_from_slice(&hi);
        }
        return out;
    }
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sums = [0.0f32; N];

    for (blk_idx, block) in weights.as_chunks::<144>().0.iter().enumerate() {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        let ms = unsafe { unpack_k4_scales_mins(&block[4..16]) };
        let m128 = _mm256_extracti128_si256::<1>(ms);
        let sc128 = _mm256_castsi256_si128(ms);
        let scales_256 = _mm256_set_m128i(sc128, sc128);
        let qs = &block[16..144];

        let mut acc = [_mm256_setzero_si256(); N];
        for c in 0..4 {
            let j = c * 2;
            unsafe {
                let vsc1 = broadcast_i16_from_lane(scales_256, j);
                let vsc2 = broadcast_i16_from_lane(scales_256, j + 1);
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                for i in 0..N {
                    let x_ptr = (*xs_blk.add(i)).qs.as_ptr();
                    let x_lo = _mm256_loadu_si256(x_ptr.add(c * 64) as *const __m256i);
                    let x_hi = _mm256_loadu_si256(x_ptr.add(c * 64 + 32) as *const __m256i);
                    let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                    let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_lo, vsc1));
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_hi, vsc2));
                }
            }
        }
        unsafe {
            let vd = _mm_set1_ps(d);
            let vdmin = _mm_set1_ps(dmin);
            let mut g = 0usize;
            while g + 4 <= N {
                let s = hsum4_i32_to_ps(acc[g], acc[g + 1], acc[g + 2], acc[g + 3]);
                let mut sm = [0i32; 4];
                for k in 0..4 {
                    let bsums_v =
                        _mm256_loadu_si256((*xs_blk.add(g + k)).bsums.as_ptr() as *const __m256i);
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(bsums_v),
                        _mm256_extracti128_si256::<1>(bsums_v),
                    );
                    let p = _mm_madd_epi16(m128, q8s);
                    let p2 = _mm_add_epi32(p, _mm_srli_si128::<8>(p));
                    let p1 = _mm_add_epi32(p2, _mm_srli_si128::<4>(p2));
                    sm[k] = _mm_cvtsi128_si32(p1);
                }
                let sm_f = _mm_cvtepi32_ps(_mm_set_epi32(sm[3], sm[2], sm[1], sm[0]));
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let cur = _mm_loadu_ps(sums.as_ptr().add(g));
                let term = _mm_mul_ps(xd, _mm_fmsub_ps(vd, s, _mm_mul_ps(vdmin, sm_f)));
                _mm_storeu_ps(sums.as_mut_ptr().add(g), _mm_add_ps(cur, term));
                g += 4;
            }
        }
    }
    sums
}

/// Computes `Q5_K · Q8_K` for `N` (`16`, `8`, or `4`) block-major columns, decoding weights once.
pub fn vec_dot_q5_k_q8_k_blk<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
    simd: SimdCaps,
) -> [f32; N] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe {
            vec_dot_q5_k_q8_k_blk_vl::<N>(weights, xs_blk_major, batch_stride, col_off)
        };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check guarantees AVX2 and FMA.
        return unsafe {
            vec_dot_q5_k_q8_k_blk_avx2::<N>(weights, xs_blk_major, batch_stride, col_off)
        };
    }
    let _ = simd;
    [0.0f32; N]
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn vec_dot_q5_k_q8_k_blk_vl<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> [f32; N] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let mut sums = [0.0f32; N];

    for (blk_idx, block) in weights.as_chunks::<176>().0.iter().enumerate() {
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        unsafe {
            let dd_raw = i32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            let dd = _mm_cvtph_ps(_mm_cvtsi32_si128(dd_raw));
            let vd = _mm_permute_ps::<0x00>(dd);
            let vdmin = _mm_permute_ps::<0x55>(dd);

            let ms = unpack_k4_scales_mins(&block[4..16]);
            let m128 = _mm256_extracti128_si256::<1>(ms);
            let sc128 = _mm256_castsi256_si128(ms);
            let scales_256 = _mm256_set_m128i(sc128, sc128);
            let qh_v = _mm256_loadu_si256(block[16..48].as_ptr() as *const __m256i);
            let qs = &block[48..176];

            let mut acc = [_mm256_setzero_si256(); N];
            for c in 0..4 {
                let j = c * 2;
                let vsc1 = broadcast_i16_from_lane(scales_256, j);
                let vsc2 = broadcast_i16_from_lane(scales_256, j + 1);
                let u1 = _mm256_set1_epi8((1u8 << j) as i8);
                let u2 = _mm256_set1_epi8((2u8 << j) as i8);
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u1), u1), bit16);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u2), u2), bit16);
                let q_lo = _mm256_add_epi8(_mm256_and_si256(q_raw, mask_0f), h1);
                let q_hi =
                    _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f), h2);

                for i in 0..N {
                    let x_ptr = (*xs_blk.add(i)).qs.as_ptr();
                    let x_lo = _mm256_loadu_si256(x_ptr.add(c * 64) as *const __m256i);
                    let x_hi = _mm256_loadu_si256(x_ptr.add(c * 64 + 32) as *const __m256i);
                    let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                    let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_lo, vsc1));
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_hi, vsc2));
                }
            }

            let mut g = 0usize;
            while g + 4 <= N {
                let s = hsum4_i32_to_ps(acc[g], acc[g + 1], acc[g + 2], acc[g + 3]);
                let mut sm = [0i32; 4];
                for k in 0..4 {
                    let bsums_v =
                        _mm256_loadu_si256((*xs_blk.add(g + k)).bsums.as_ptr() as *const __m256i);
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(bsums_v),
                        _mm256_extracti128_si256::<1>(bsums_v),
                    );
                    let p = _mm_madd_epi16(m128, q8s);
                    let p2 = _mm_add_epi32(p, _mm_srli_si128::<8>(p));
                    let p1 = _mm_add_epi32(p2, _mm_srli_si128::<4>(p2));
                    sm[k] = _mm_cvtsi128_si32(p1);
                }
                let sm_f = _mm_cvtepi32_ps(_mm_set_epi32(sm[3], sm[2], sm[1], sm[0]));
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let cur = _mm_loadu_ps(sums.as_ptr().add(g));
                let term = _mm_mul_ps(xd, _mm_fmsub_ps(vd, s, _mm_mul_ps(vdmin, sm_f)));
                _mm_storeu_ps(sums.as_mut_ptr().add(g), _mm_add_ps(cur, term));
                g += 4;
            }
        }
    }
    sums
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q5_k_q8_k_blk_avx2<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> [f32; N] {
    if N > 8 {
        let mut out = [0.0f32; N];
        if N == 16 {
            let lo = unsafe {
                vec_dot_q5_k_q8_k_blk_avx2::<8>(weights, xs_blk_major, batch_stride, col_off)
            };
            let hi = unsafe {
                vec_dot_q5_k_q8_k_blk_avx2::<8>(weights, xs_blk_major, batch_stride, col_off + 8)
            };
            out[..8].copy_from_slice(&lo);
            out[8..16].copy_from_slice(&hi);
        }
        return out;
    }
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bit16 = _mm256_set1_epi8(16);
    let mut sums = [0.0f32; N];

    for (blk_idx, block) in weights.as_chunks::<176>().0.iter().enumerate() {
        let d = read_f16_le(&block[0..2]);
        let dmin = read_f16_le(&block[2..4]);
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        let ms = unsafe { unpack_k4_scales_mins(&block[4..16]) };
        let m128 = _mm256_extracti128_si256::<1>(ms);
        let sc128 = _mm256_castsi256_si128(ms);
        let scales_256 = _mm256_set_m128i(sc128, sc128);
        let qh_v = unsafe { _mm256_loadu_si256(block[16..48].as_ptr() as *const __m256i) };
        let qs = &block[48..176];

        let mut acc = [_mm256_setzero_si256(); N];
        for c in 0..4 {
            let j = c * 2;
            unsafe {
                let vsc1 = broadcast_i16_from_lane(scales_256, j);
                let vsc2 = broadcast_i16_from_lane(scales_256, j + 1);
                let u1 = _mm256_set1_epi8((1u8 << j) as i8);
                let u2 = _mm256_set1_epi8((2u8 << j) as i8);
                let q_raw = _mm256_loadu_si256(qs.as_ptr().add(c * 32) as *const __m256i);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u1), u1), bit16);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, u2), u2), bit16);
                let q_lo = _mm256_add_epi8(_mm256_and_si256(q_raw, mask_0f), h1);
                let q_hi =
                    _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f), h2);

                for i in 0..N {
                    let x_ptr = (*xs_blk.add(i)).qs.as_ptr();
                    let x_lo = _mm256_loadu_si256(x_ptr.add(c * 64) as *const __m256i);
                    let x_hi = _mm256_loadu_si256(x_ptr.add(c * 64 + 32) as *const __m256i);
                    let p_lo = _mm256_maddubs_epi16(q_lo, x_lo);
                    let p_hi = _mm256_maddubs_epi16(q_hi, x_hi);
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_lo, vsc1));
                    acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(p_hi, vsc2));
                }
            }
        }
        unsafe {
            let vd = _mm_set1_ps(d);
            let vdmin = _mm_set1_ps(dmin);
            let mut g = 0usize;
            while g + 4 <= N {
                let s = hsum4_i32_to_ps(acc[g], acc[g + 1], acc[g + 2], acc[g + 3]);
                let mut sm = [0i32; 4];
                for k in 0..4 {
                    let bsums_v =
                        _mm256_loadu_si256((*xs_blk.add(g + k)).bsums.as_ptr() as *const __m256i);
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(bsums_v),
                        _mm256_extracti128_si256::<1>(bsums_v),
                    );
                    let p = _mm_madd_epi16(m128, q8s);
                    let p2 = _mm_add_epi32(p, _mm_srli_si128::<8>(p));
                    let p1 = _mm_add_epi32(p2, _mm_srli_si128::<4>(p2));
                    sm[k] = _mm_cvtsi128_si32(p1);
                }
                let sm_f = _mm_cvtepi32_ps(_mm_set_epi32(sm[3], sm[2], sm[1], sm[0]));
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let cur = _mm_loadu_ps(sums.as_ptr().add(g));
                let term = _mm_mul_ps(xd, _mm_fmsub_ps(vd, s, _mm_mul_ps(vdmin, sm_f)));
                _mm_storeu_ps(sums.as_mut_ptr().add(g), _mm_add_ps(cur, term));
                g += 4;
            }
        }
    }
    sums
}

/// Computes `Q6_K · Q8_K` for `N` (`16`, `8`, or `4`) block-major columns, decoding weights once.
pub fn vec_dot_q6_k_q8_k_blk<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
    simd: SimdCaps,
) -> [f32; N] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe {
            vec_dot_q6_k_q8_k_blk_vl::<N>(weights, xs_blk_major, batch_stride, col_off)
        };
    }
    #[cfg(target_arch = "x86_64")]
    if simd.avx2 && simd.fma {
        // SAFETY: Runtime CPUID check guarantees AVX2 and FMA.
        return unsafe {
            vec_dot_q6_k_q8_k_blk_avx2::<N>(weights, xs_blk_major, batch_stride, col_off)
        };
    }
    let _ = simd;
    [0.0f32; N]
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn vec_dot_q6_k_q8_k_blk_vl<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> [f32; N] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let v32 = _mm_set1_ps(32.0);
    let mut sums = [0.0f32; N];

    for (blk_idx, block) in weights.as_chunks::<210>().0.iter().enumerate() {
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        unsafe {
            let d_u16 = u16::from_le_bytes([block[208], block[209]]) as i32;
            let vd = _mm_permute_ps::<0x00>(_mm_cvtph_ps(_mm_cvtsi32_si128(d_u16)));
            let ql_all = &block[0..128];
            let qh_all = &block[128..192];
            let sc_all = &block[192..208];

            let scales_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_all.as_ptr() as *const __m128i));

            let mut acc = [_mm256_setzero_si256(); N];
            for half in 0..2 {
                let ql = &ql_all[half * 64..(half + 1) * 64];
                let qh = &qh_all[half * 32..(half + 1) * 32];
                let sc = &sc_all[half * 8..(half + 1) * 8];
                let ql0 = _mm256_loadu_si256(ql.as_ptr() as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql.as_ptr().add(32) as *const __m256i);
                let qh_v = _mm256_loadu_si256(qh.as_ptr() as *const __m256i);

                let q1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh_v, mask_03), 4),
                );
                let sc_v0 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[1] as i8 as i16),
                    _mm_set1_epi16(sc[0] as i8 as i16),
                );
                let x_off0 = half * 128;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off0) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xv), sc_v0),
                    );
                }

                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 2), mask_03), 4),
                );
                let sc_v1 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[3] as i8 as i16),
                    _mm_set1_epi16(sc[2] as i8 as i16),
                );
                let x_off1 = half * 128 + 32;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off1) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q2, xv), sc_v1),
                    );
                }

                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 4), mask_03), 4),
                );
                let sc_v2 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[5] as i8 as i16),
                    _mm_set1_epi16(sc[4] as i8 as i16),
                );
                let x_off2 = half * 128 + 64;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off2) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q3, xv), sc_v2),
                    );
                }

                let q4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 6), mask_03), 4),
                );
                let sc_v3 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[7] as i8 as i16),
                    _mm_set1_epi16(sc[6] as i8 as i16),
                );
                let x_off3 = half * 128 + 96;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off3) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q4, xv), sc_v3),
                    );
                }
            }

            let mut g = 0usize;
            while g + 4 <= N {
                let s = hsum4_i32_to_ps(acc[g], acc[g + 1], acc[g + 2], acc[g + 3]);
                let sb0 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb1 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g + 1)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb2 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g + 2)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb3 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g + 3)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb = hsum4_i32_to_ps(sb0, sb1, sb2, sb3);
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let cur = _mm_loadu_ps(sums.as_ptr().add(g));
                let term = _mm_mul_ps(_mm_mul_ps(vd, xd), _mm_fnmadd_ps(v32, sb, s));
                _mm_storeu_ps(sums.as_mut_ptr().add(g), _mm_add_ps(cur, term));
                g += 4;
            }
        }
    }
    sums
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_q6_k_q8_k_blk_avx2<const N: usize>(
    weights: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> [f32; N] {
    if N > 8 {
        let mut out = [0.0f32; N];
        if N == 16 {
            let lo = unsafe {
                vec_dot_q6_k_q8_k_blk_avx2::<8>(weights, xs_blk_major, batch_stride, col_off)
            };
            let hi = unsafe {
                vec_dot_q6_k_q8_k_blk_avx2::<8>(weights, xs_blk_major, batch_stride, col_off + 8)
            };
            out[..8].copy_from_slice(&lo);
            out[8..16].copy_from_slice(&hi);
        }
        return out;
    }
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let v32 = _mm_set1_ps(32.0);
    let mut sums = [0.0f32; N];

    for (blk_idx, block) in weights.as_chunks::<210>().0.iter().enumerate() {
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        let d = read_f16_le(&block[208..210]);
        let vd = _mm_set1_ps(d);
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];

        unsafe {
            let scales_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_all.as_ptr() as *const __m128i));
            let mut acc = [_mm256_setzero_si256(); N];
            for half in 0..2 {
                let ql = &ql_all[half * 64..(half + 1) * 64];
                let qh = &qh_all[half * 32..(half + 1) * 32];
                let sc = &sc_all[half * 8..(half + 1) * 8];
                let ql0 = _mm256_loadu_si256(ql.as_ptr() as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql.as_ptr().add(32) as *const __m256i);
                let qh_v = _mm256_loadu_si256(qh.as_ptr() as *const __m256i);

                let q1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh_v, mask_03), 4),
                );
                let sc_v0 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[1] as i8 as i16),
                    _mm_set1_epi16(sc[0] as i8 as i16),
                );
                let x_off0 = half * 128;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off0) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1, xv), sc_v0),
                    );
                }

                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 2), mask_03), 4),
                );
                let sc_v1 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[3] as i8 as i16),
                    _mm_set1_epi16(sc[2] as i8 as i16),
                );
                let x_off1 = half * 128 + 32;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off1) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q2, xv), sc_v1),
                    );
                }

                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 4), mask_03), 4),
                );
                let sc_v2 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[5] as i8 as i16),
                    _mm_set1_epi16(sc[4] as i8 as i16),
                );
                let x_off2 = half * 128 + 64;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off2) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q3, xv), sc_v2),
                    );
                }

                let q4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh_v, 6), mask_03), 4),
                );
                let sc_v3 = _mm256_set_m128i(
                    _mm_set1_epi16(sc[7] as i8 as i16),
                    _mm_set1_epi16(sc[6] as i8 as i16),
                );
                let x_off3 = half * 128 + 96;
                for i in 0..N {
                    let xv = _mm256_loadu_si256(
                        (*xs_blk.add(i)).qs.as_ptr().add(x_off3) as *const __m256i
                    );
                    acc[i] = _mm256_add_epi32(
                        acc[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q4, xv), sc_v3),
                    );
                }
            }

            let mut g = 0usize;
            while g + 4 <= N {
                let s = hsum4_i32_to_ps(acc[g], acc[g + 1], acc[g + 2], acc[g + 3]);
                let sb0 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb1 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g + 1)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb2 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g + 2)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb3 = _mm256_madd_epi16(
                    _mm256_loadu_si256((*xs_blk.add(g + 3)).bsums.as_ptr() as *const __m256i),
                    scales_i16,
                );
                let sb = hsum4_i32_to_ps(sb0, sb1, sb2, sb3);
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let cur = _mm_loadu_ps(sums.as_ptr().add(g));
                let term = _mm_mul_ps(_mm_mul_ps(vd, xd), _mm_fnmadd_ps(v32, sb, s));
                _mm_storeu_ps(sums.as_mut_ptr().add(g), _mm_add_ps(cur, term));
                g += 4;
            }
        }
    }
    sums
}

/// Computes `Q4_K · Q8_K` for 4 rows simultaneously (`b0..b3`), sharing `x_q8` in registers.
pub fn vec_dot_q4_k_q8_k_rows4(rows: [&[u8]; 4], x_q8: &[BlockQ8K], simd: SimdCaps) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe { vec_dot_q4_k_q8_k_rows4_vl(rows, x_q8) };
    }
    let lo = vec_dot_q4_k_q8_k_rows2(rows[0], rows[1], x_q8, simd);
    let hi = vec_dot_q4_k_q8_k_rows2(rows[2], rows[3], x_q8, simd);
    [lo[0], lo[1], hi[0], hi[1]]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn vec_dot_q4_k_q8_k_rows4_vl(rows: [&[u8]; 4], x_q8: &[BlockQ8K]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sum03 = _mm_setzero_ps();
    let nb = x_q8.len();
    let p0 = rows[0].as_ptr();
    let p1 = rows[1].as_ptr();
    let p2 = rows[2].as_ptr();
    let p3 = rows[3].as_ptr();

    for (blk_idx, xb) in x_q8.iter().enumerate().take(nb) {
        // SAFETY: Caller guarantees each row in `rows` has `nb * 144` bytes.
        unsafe {
            let b0 = std::slice::from_raw_parts(p0.add(blk_idx * 144), 144);
            let b1 = std::slice::from_raw_parts(p1.add(blk_idx * 144), 144);
            let b2 = std::slice::from_raw_parts(p2.add(blk_idx * 144), 144);
            let b3 = std::slice::from_raw_parts(p3.add(blk_idx * 144), 144);

            // Convert all 8 f16s [d0, dmin0, d1, dmin1, d2, dmin2, d3, dmin3] in 1 instruction.
            let dd01 = u32::from_le_bytes([b0[0], b0[1], b0[2], b0[3]]) as u64
                | ((u32::from_le_bytes([b1[0], b1[1], b1[2], b1[3]]) as u64) << 32);
            let dd23 = u32::from_le_bytes([b2[0], b2[1], b2[2], b2[3]]) as u64
                | ((u32::from_le_bytes([b3[0], b3[1], b3[2], b3[3]]) as u64) << 32);
            let dd_i128 = _mm_set_epi64x(dd23 as i64, dd01 as i64);
            let dd_f = _mm256_cvtph_ps(dd_i128); // [d0, dm0, d1, dm1, d2, dm2, d3, dm3]

            let ms0 = unpack_k4_scales_mins(&b0[4..16]);
            let ms1 = unpack_k4_scales_mins(&b1[4..16]);
            let ms2 = unpack_k4_scales_mins(&b2[4..16]);
            let ms3 = unpack_k4_scales_mins(&b3[4..16]);

            let bsums_v = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_castsi256_si128(bsums_v),
                _mm256_extracti128_si256::<1>(bsums_v),
            );
            let pm0 =
                _mm256_zextsi128_si256(_mm_madd_epi16(_mm256_extracti128_si256::<1>(ms0), q8s));
            let pm1 =
                _mm256_zextsi128_si256(_mm_madd_epi16(_mm256_extracti128_si256::<1>(ms1), q8s));
            let pm2 =
                _mm256_zextsi128_si256(_mm_madd_epi16(_mm256_extracti128_si256::<1>(ms2), q8s));
            let pm3 =
                _mm256_zextsi128_si256(_mm_madd_epi16(_mm256_extracti128_si256::<1>(ms3), q8s));
            let sm03 = hsum4_i32_to_ps(pm0, pm1, pm2, pm3);

            let sc0 = _mm256_set_m128i(_mm256_castsi256_si128(ms0), _mm256_castsi256_si128(ms0));
            let sc1 = _mm256_set_m128i(_mm256_castsi256_si128(ms1), _mm256_castsi256_si128(ms1));
            let sc2 = _mm256_set_m128i(_mm256_castsi256_si128(ms2), _mm256_castsi256_si128(ms2));
            let sc3 = _mm256_set_m128i(_mm256_castsi256_si128(ms3), _mm256_castsi256_si128(ms3));

            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            for c in 0..4 {
                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(c * 64 + 32) as *const __m256i);
                let j = c * 2;
                let off = 16 + c * 32;

                macro_rules! step_q4_row {
                    ($b:expr, $sc:expr, $acc:expr) => {
                        let q_raw = _mm256_loadu_si256($b.as_ptr().add(off) as *const __m256i);
                        let q_lo = _mm256_and_si256(q_raw, mask_0f);
                        let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(
                                _mm256_maddubs_epi16(q_lo, x_lo),
                                broadcast_i16_from_lane($sc, j),
                            ),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(
                                _mm256_maddubs_epi16(q_hi, x_hi),
                                broadcast_i16_from_lane($sc, j + 1),
                            ),
                        );
                    };
                }
                step_q4_row!(b0, sc0, acc0);
                step_q4_row!(b1, sc1, acc1);
                step_q4_row!(b2, sc2, acc2);
                step_q4_row!(b3, sc3, acc3);
            }

            let sumi03 = hsum4_i32_to_ps(acc0, acc1, acc2, acc3);
            // Extract [d0, d1, d2, d3] and [dm0, dm1, dm2, dm3] from dd_f
            let lo128 = _mm256_castps256_ps128(dd_f);
            let hi128 = _mm256_extractf128_ps::<1>(dd_f);
            let vd = _mm_shuffle_ps::<0b10_00_10_00>(lo128, hi128);
            let vdmin = _mm_shuffle_ps::<0b11_01_11_01>(lo128, hi128);
            let diff = _mm_fmsub_ps(vd, sumi03, _mm_mul_ps(vdmin, sm03));
            sum03 = _mm_fmadd_ps(_mm_set1_ps(xb.d), diff, sum03);
        }
    }

    let mut out = [0.0f32; 4];
    // SAFETY: `out` has 4 f32s on the stack.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum03);
    }
    out
}

/// Computes `Q4_K · Q8_K` for 2 rows x 8 block-major columns simultaneously (`16` outputs),
/// keeping the `8`-column `Q8_K` slice pinned in L1D and sharing `x` loads across both rows.
pub fn vec_dot_q4_k_q8_k_blk8_rows2(
    w0: &[u8],
    w1: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
    simd: SimdCaps,
) -> ([f32; 8], [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe {
            vec_dot_q4_k_q8_k_blk8_rows2_vl(w0, w1, xs_blk_major, batch_stride, col_off)
        };
    }
    (
        vec_dot_q4_k_q8_k_blk::<8>(w0, xs_blk_major, batch_stride, col_off, simd),
        vec_dot_q4_k_q8_k_blk::<8>(w1, xs_blk_major, batch_stride, col_off, simd),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn vec_dot_q4_k_q8_k_blk8_rows2_vl(
    w0: &[u8],
    w1: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> ([f32; 8], [f32; 8]) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut sum0_lo = _mm_setzero_ps();
    let mut sum0_hi = _mm_setzero_ps();
    let mut sum1_lo = _mm_setzero_ps();
    let mut sum1_hi = _mm_setzero_ps();

    for (blk_idx, (b0, b1)) in w0
        .as_chunks::<144>()
        .0
        .iter()
        .zip(w1.as_chunks::<144>().0.iter())
        .enumerate()
    {
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        unsafe {
            let d0_raw = u32::from_le_bytes([b0[0], b0[1], b0[2], b0[3]]) as u64;
            let d1_raw = u32::from_le_bytes([b1[0], b1[1], b1[2], b1[3]]) as u64;
            let dd = _mm_cvtph_ps(_mm_cvtsi64_si128((d0_raw | (d1_raw << 32)) as i64));
            let vd0 = _mm_permute_ps::<0x00>(dd);
            let vdmin0 = _mm_permute_ps::<0x55>(dd);
            let vd1 = _mm_permute_ps::<0xAA>(dd);
            let vdmin1 = _mm_permute_ps::<0xFF>(dd);

            let ms0 = unpack_k4_scales_mins(&b0[4..16]);
            let ms1 = unpack_k4_scales_mins(&b1[4..16]);
            let m0_128 = _mm256_extracti128_si256::<1>(ms0);
            let m1_128 = _mm256_extracti128_si256::<1>(ms1);
            let sc0_256 =
                _mm256_set_m128i(_mm256_castsi256_si128(ms0), _mm256_castsi256_si128(ms0));
            let sc1_256 =
                _mm256_set_m128i(_mm256_castsi256_si128(ms1), _mm256_castsi256_si128(ms1));

            let mut acc0 = [_mm256_setzero_si256(); 8];
            let mut acc1 = [_mm256_setzero_si256(); 8];

            for c in 0..4 {
                let j = c * 2;
                let off = 16 + c * 32;
                let q0_raw = _mm256_loadu_si256(b0.as_ptr().add(off) as *const __m256i);
                let q0_lo = _mm256_and_si256(q0_raw, mask_0f);
                let q0_hi = _mm256_and_si256(_mm256_srli_epi16(q0_raw, 4), mask_0f);
                let q1_raw = _mm256_loadu_si256(b1.as_ptr().add(off) as *const __m256i);
                let q1_lo = _mm256_and_si256(q1_raw, mask_0f);
                let q1_hi = _mm256_and_si256(_mm256_srli_epi16(q1_raw, 4), mask_0f);

                let vsc0_1 = broadcast_i16_from_lane(sc0_256, j);
                let vsc0_2 = broadcast_i16_from_lane(sc0_256, j + 1);
                let vsc1_1 = broadcast_i16_from_lane(sc1_256, j);
                let vsc1_2 = broadcast_i16_from_lane(sc1_256, j + 1);

                for i in 0..8 {
                    let x_ptr = (*xs_blk.add(i)).qs.as_ptr();
                    let x_lo = _mm256_loadu_si256(x_ptr.add(c * 64) as *const __m256i);
                    let x_hi = _mm256_loadu_si256(x_ptr.add(c * 64 + 32) as *const __m256i);

                    acc0[i] = _mm256_add_epi32(
                        acc0[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q0_lo, x_lo), vsc0_1),
                    );
                    acc0[i] = _mm256_add_epi32(
                        acc0[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q0_hi, x_hi), vsc0_2),
                    );
                    acc1[i] = _mm256_add_epi32(
                        acc1[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1_lo, x_lo), vsc1_1),
                    );
                    acc1[i] = _mm256_add_epi32(
                        acc1[i],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q1_hi, x_hi), vsc1_2),
                    );
                }
            }

            for half in 0..2 {
                let g = half * 4;
                let s0 = hsum4_i32_to_ps(acc0[g], acc0[g + 1], acc0[g + 2], acc0[g + 3]);
                let s1 = hsum4_i32_to_ps(acc1[g], acc1[g + 1], acc1[g + 2], acc1[g + 3]);
                let mut sm0 = [0i32; 4];
                let mut sm1 = [0i32; 4];
                for k in 0..4 {
                    let bsums_v =
                        _mm256_loadu_si256((*xs_blk.add(g + k)).bsums.as_ptr() as *const __m256i);
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(bsums_v),
                        _mm256_extracti128_si256::<1>(bsums_v),
                    );
                    let p0 = _mm_madd_epi16(m0_128, q8s);
                    let p0_2 = _mm_add_epi32(p0, _mm_srli_si128::<8>(p0));
                    sm0[k] = _mm_cvtsi128_si32(_mm_add_epi32(p0_2, _mm_srli_si128::<4>(p0_2)));

                    let p1 = _mm_madd_epi16(m1_128, q8s);
                    let p1_2 = _mm_add_epi32(p1, _mm_srli_si128::<8>(p1));
                    sm1[k] = _mm_cvtsi128_si32(_mm_add_epi32(p1_2, _mm_srli_si128::<4>(p1_2)));
                }
                let sm0_f = _mm_cvtepi32_ps(_mm_set_epi32(sm0[3], sm0[2], sm0[1], sm0[0]));
                let sm1_f = _mm_cvtepi32_ps(_mm_set_epi32(sm1[3], sm1[2], sm1[1], sm1[0]));
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let t0 = _mm_mul_ps(xd, _mm_fmsub_ps(vd0, s0, _mm_mul_ps(vdmin0, sm0_f)));
                let t1 = _mm_mul_ps(xd, _mm_fmsub_ps(vd1, s1, _mm_mul_ps(vdmin1, sm1_f)));
                if half == 0 {
                    sum0_lo = _mm_add_ps(sum0_lo, t0);
                    sum1_lo = _mm_add_ps(sum1_lo, t1);
                } else {
                    sum0_hi = _mm_add_ps(sum0_hi, t0);
                    sum1_hi = _mm_add_ps(sum1_hi, t1);
                }
            }
        }
    }
    let mut o0 = [0.0f32; 8];
    let mut o1 = [0.0f32; 8];
    unsafe {
        _mm_storeu_ps(o0.as_mut_ptr(), sum0_lo);
        _mm_storeu_ps(o0.as_mut_ptr().add(4), sum0_hi);
        _mm_storeu_ps(o1.as_mut_ptr(), sum1_lo);
        _mm_storeu_ps(o1.as_mut_ptr().add(4), sum1_hi);
    }
    (o0, o1)
}

/// Computes `Q6_K · Q8_K` for 2 rows x 8 block-major columns simultaneously (`16` outputs),
/// sharing `x` loads across both rows.
pub fn vec_dot_q6_k_q8_k_blk8_rows2(
    w0: &[u8],
    w1: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
    simd: SimdCaps,
) -> ([f32; 8], [f32; 8]) {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe {
            vec_dot_q6_k_q8_k_blk8_rows2_vl(w0, w1, xs_blk_major, batch_stride, col_off)
        };
    }
    (
        vec_dot_q6_k_q8_k_blk::<8>(w0, xs_blk_major, batch_stride, col_off, simd),
        vec_dot_q6_k_q8_k_blk::<8>(w1, xs_blk_major, batch_stride, col_off, simd),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn vec_dot_q6_k_q8_k_blk8_rows2_vl(
    w0: &[u8],
    w1: &[u8],
    xs_blk_major: &[BlockQ8K],
    batch_stride: usize,
    col_off: usize,
) -> ([f32; 8], [f32; 8]) {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let v32 = _mm_set1_ps(32.0);
    let mut sum0_lo = _mm_setzero_ps();
    let mut sum0_hi = _mm_setzero_ps();
    let mut sum1_lo = _mm_setzero_ps();
    let mut sum1_hi = _mm_setzero_ps();

    for (blk_idx, (b0, b1)) in w0
        .as_chunks::<210>()
        .0
        .iter()
        .zip(w1.as_chunks::<210>().0.iter())
        .enumerate()
    {
        let xs_blk = unsafe { xs_blk_major.as_ptr().add(blk_idx * batch_stride + col_off) };
        unsafe {
            let d01_u32 = u16::from_le_bytes([b0[208], b0[209]]) as u32
                | ((u16::from_le_bytes([b1[208], b1[209]]) as u32) << 16);
            let dd = _mm_cvtph_ps(_mm_cvtsi32_si128(d01_u32 as i32));
            let vd0 = _mm_permute_ps::<0x00>(dd);
            let vd1 = _mm_permute_ps::<0x55>(dd);

            let sc0_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b0[192..208].as_ptr() as *const __m128i));
            let sc1_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b1[192..208].as_ptr() as *const __m128i));

            let mut acc0 = [_mm256_setzero_si256(); 8];
            let mut acc1 = [_mm256_setzero_si256(); 8];

            for half in 0..2 {
                let ql0_0 = _mm256_loadu_si256(b0.as_ptr().add(half * 64) as *const __m256i);
                let ql0_1 = _mm256_loadu_si256(b0.as_ptr().add(half * 64 + 32) as *const __m256i);
                let qh0_v = _mm256_loadu_si256(b0.as_ptr().add(128 + half * 32) as *const __m256i);
                let sc0 = &b0[192 + half * 8..192 + half * 8 + 8];

                let ql1_0 = _mm256_loadu_si256(b1.as_ptr().add(half * 64) as *const __m256i);
                let ql1_1 = _mm256_loadu_si256(b1.as_ptr().add(half * 64 + 32) as *const __m256i);
                let qh1_v = _mm256_loadu_si256(b1.as_ptr().add(128 + half * 32) as *const __m256i);
                let sc1 = &b1[192 + half * 8..192 + half * 8 + 8];

                macro_rules! q6_step_rows2 {
                    ($k:expr, $q_0:expr, $q_1:expr) => {
                        let sv0 = _mm256_set_m128i(
                            _mm_set1_epi16(sc0[$k * 2 + 1] as i8 as i16),
                            _mm_set1_epi16(sc0[$k * 2] as i8 as i16),
                        );
                        let sv1 = _mm256_set_m128i(
                            _mm_set1_epi16(sc1[$k * 2 + 1] as i8 as i16),
                            _mm_set1_epi16(sc1[$k * 2] as i8 as i16),
                        );
                        let x_off = half * 128 + $k * 32;
                        for i in 0..8 {
                            let xv = _mm256_loadu_si256(
                                (*xs_blk.add(i)).qs.as_ptr().add(x_off) as *const __m256i
                            );
                            acc0[i] = _mm256_add_epi32(
                                acc0[i],
                                _mm256_madd_epi16(_mm256_maddubs_epi16($q_0, xv), sv0),
                            );
                            acc1[i] = _mm256_add_epi32(
                                acc1[i],
                                _mm256_madd_epi16(_mm256_maddubs_epi16($q_1, xv), sv1),
                            );
                        }
                    };
                }

                let q0_k0 = _mm256_or_si256(
                    _mm256_and_si256(ql0_0, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh0_v, mask_03), 4),
                );
                let q1_k0 = _mm256_or_si256(
                    _mm256_and_si256(ql1_0, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(qh1_v, mask_03), 4),
                );
                q6_step_rows2!(0, q0_k0, q1_k0);

                let q0_k1 = _mm256_or_si256(
                    _mm256_and_si256(ql0_1, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0_v, 2), mask_03), 4),
                );
                let q1_k1 = _mm256_or_si256(
                    _mm256_and_si256(ql1_1, mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1_v, 2), mask_03), 4),
                );
                q6_step_rows2!(1, q0_k1, q1_k1);

                let q0_k2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0_0, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0_v, 4), mask_03), 4),
                );
                let q1_k2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1_0, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1_v, 4), mask_03), 4),
                );
                q6_step_rows2!(2, q0_k2, q1_k2);

                let q0_k3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0_1, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0_v, 6), mask_03), 4),
                );
                let q1_k3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1_1, 4), mask_0f),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh1_v, 6), mask_03), 4),
                );
                q6_step_rows2!(3, q0_k3, q1_k3);
            }

            for half in 0..2 {
                let g = half * 4;
                let s0 = hsum4_i32_to_ps(acc0[g], acc0[g + 1], acc0[g + 2], acc0[g + 3]);
                let s1 = hsum4_i32_to_ps(acc1[g], acc1[g + 1], acc1[g + 2], acc1[g + 3]);
                let b0_v = _mm256_loadu_si256((*xs_blk.add(g)).bsums.as_ptr() as *const __m256i);
                let b1_v =
                    _mm256_loadu_si256((*xs_blk.add(g + 1)).bsums.as_ptr() as *const __m256i);
                let b2_v =
                    _mm256_loadu_si256((*xs_blk.add(g + 2)).bsums.as_ptr() as *const __m256i);
                let b3_v =
                    _mm256_loadu_si256((*xs_blk.add(g + 3)).bsums.as_ptr() as *const __m256i);
                let sb0 = hsum4_i32_to_ps(
                    _mm256_madd_epi16(b0_v, sc0_i16),
                    _mm256_madd_epi16(b1_v, sc0_i16),
                    _mm256_madd_epi16(b2_v, sc0_i16),
                    _mm256_madd_epi16(b3_v, sc0_i16),
                );
                let sb1 = hsum4_i32_to_ps(
                    _mm256_madd_epi16(b0_v, sc1_i16),
                    _mm256_madd_epi16(b1_v, sc1_i16),
                    _mm256_madd_epi16(b2_v, sc1_i16),
                    _mm256_madd_epi16(b3_v, sc1_i16),
                );
                let xd = _mm_set_ps(
                    (*xs_blk.add(g + 3)).d,
                    (*xs_blk.add(g + 2)).d,
                    (*xs_blk.add(g + 1)).d,
                    (*xs_blk.add(g)).d,
                );
                let t0 = _mm_mul_ps(_mm_mul_ps(vd0, xd), _mm_fnmadd_ps(v32, sb0, s0));
                let t1 = _mm_mul_ps(_mm_mul_ps(vd1, xd), _mm_fnmadd_ps(v32, sb1, s1));
                if half == 0 {
                    sum0_lo = _mm_add_ps(sum0_lo, t0);
                    sum1_lo = _mm_add_ps(sum1_lo, t1);
                } else {
                    sum0_hi = _mm_add_ps(sum0_hi, t0);
                    sum1_hi = _mm_add_ps(sum1_hi, t1);
                }
            }
        }
    }
    let mut o0 = [0.0f32; 8];
    let mut o1 = [0.0f32; 8];
    unsafe {
        _mm_storeu_ps(o0.as_mut_ptr(), sum0_lo);
        _mm_storeu_ps(o0.as_mut_ptr().add(4), sum0_hi);
        _mm_storeu_ps(o1.as_mut_ptr(), sum1_lo);
        _mm_storeu_ps(o1.as_mut_ptr().add(4), sum1_hi);
    }
    (o0, o1)
}

/// Computes `Q6_K · Q8_K` for 4 rows simultaneously (`rows[0..4]`), sharing `x_q8` in L1/registers.
pub fn vec_dot_q6_k_q8_k_rows4(rows: [&[u8]; 4], x_q8: &[BlockQ8K], simd: SimdCaps) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd.avx512f && simd.avx512bw && simd.avx512vl && simd.fma && simd.f16c {
        // SAFETY: Runtime CPUID check guarantees AVX-512VL/BW/F, FMA, and F16C.
        return unsafe { vec_dot_q6_k_q8_k_rows4_vl(rows, x_q8) };
    }
    let lo = vec_dot_q6_k_q8_k_rows2(rows[0], rows[1], x_q8, simd);
    let hi = vec_dot_q6_k_q8_k_rows2(rows[2], rows[3], x_q8, simd);
    [lo[0], lo[1], hi[0], hi[1]]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,fma,f16c")]
unsafe fn vec_dot_q6_k_q8_k_rows4_vl(rows: [&[u8]; 4], x_q8: &[BlockQ8K]) -> [f32; 4] {
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let v32 = _mm_set1_ps(32.0);
    let mut sum03 = _mm_setzero_ps();
    let nb = x_q8.len();
    let p0 = rows[0].as_ptr();
    let p1 = rows[1].as_ptr();
    let p2 = rows[2].as_ptr();
    let p3 = rows[3].as_ptr();

    for (blk_idx, xb) in x_q8.iter().enumerate().take(nb) {
        // SAFETY: Caller guarantees each row has `nb * 210` bytes.
        unsafe {
            let b0 = std::slice::from_raw_parts(p0.add(blk_idx * 210), 210);
            let b1 = std::slice::from_raw_parts(p1.add(blk_idx * 210), 210);
            let b2 = std::slice::from_raw_parts(p2.add(blk_idx * 210), 210);
            let b3 = std::slice::from_raw_parts(p3.add(blk_idx * 210), 210);

            let d01 = u16::from_le_bytes([b0[208], b0[209]]) as u64
                | ((u16::from_le_bytes([b1[208], b1[209]]) as u64) << 16)
                | ((u16::from_le_bytes([b2[208], b2[209]]) as u64) << 32)
                | ((u16::from_le_bytes([b3[208], b3[209]]) as u64) << 48);
            let dd = _mm_cvtph_ps(_mm_cvtsi64_si128(d01 as i64));

            let bsums_v = _mm256_loadu_si256(xb.bsums.as_ptr() as *const __m256i);
            let sc0_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b0[192..208].as_ptr() as *const __m128i));
            let sc1_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b1[192..208].as_ptr() as *const __m128i));
            let sc2_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b2[192..208].as_ptr() as *const __m128i));
            let sc3_i16 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(b3[192..208].as_ptr() as *const __m128i));
            let sb03 = hsum4_i32_to_ps(
                _mm256_madd_epi16(bsums_v, sc0_i16),
                _mm256_madd_epi16(bsums_v, sc1_i16),
                _mm256_madd_epi16(bsums_v, sc2_i16),
                _mm256_madd_epi16(bsums_v, sc3_i16),
            );

            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            for half in 0..2 {
                let x_off = half * 128;
                let ql_off = half * 64;
                let qh_off = half * 32;
                let sc_off = half * 8;

                let x0 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off) as *const __m256i);
                let x1 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off + 32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off + 64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xb.qs.as_ptr().add(x_off + 96) as *const __m256i);

                macro_rules! accum_q6_r4 {
                    ($b:expr, $acc:expr) => {
                        let ql0 = _mm256_loadu_si256($b.as_ptr().add(ql_off) as *const __m256i);
                        let ql1 =
                            _mm256_loadu_si256($b.as_ptr().add(ql_off + 32) as *const __m256i);
                        let qh_v =
                            _mm256_loadu_si256($b.as_ptr().add(128 + qh_off) as *const __m256i);
                        let sc = &$b[192 + sc_off..192 + sc_off + 8];

                        let q1 = _mm256_or_si256(
                            _mm256_and_si256(ql0, mask_0f),
                            _mm256_slli_epi16(_mm256_and_si256(qh_v, mask_03), 4),
                        );
                        let sv0 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[1] as i8 as i16),
                            _mm_set1_epi16(sc[0] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x0), sv0),
                        );

                        let q2 = _mm256_or_si256(
                            _mm256_and_si256(ql1, mask_0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, 2), mask_03),
                                4,
                            ),
                        );
                        let sv1 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[3] as i8 as i16),
                            _mm_set1_epi16(sc[2] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q2, x1), sv1),
                        );

                        let q3 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, 4), mask_03),
                                4,
                            ),
                        );
                        let sv2 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[5] as i8 as i16),
                            _mm_set1_epi16(sc[4] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q3, x2), sv2),
                        );

                        let q4 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                            _mm256_slli_epi16(
                                _mm256_and_si256(_mm256_srli_epi16(qh_v, 6), mask_03),
                                4,
                            ),
                        );
                        let sv3 = _mm256_set_m128i(
                            _mm_set1_epi16(sc[7] as i8 as i16),
                            _mm_set1_epi16(sc[6] as i8 as i16),
                        );
                        $acc = _mm256_add_epi32(
                            $acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q4, x3), sv3),
                        );
                    };
                }
                accum_q6_r4!(b0, acc0);
                accum_q6_r4!(b1, acc1);
                accum_q6_r4!(b2, acc2);
                accum_q6_r4!(b3, acc3);
            }

            let sumi03 = hsum4_i32_to_ps(acc0, acc1, acc2, acc3);
            let diff = _mm_fnmadd_ps(v32, sb03, sumi03);
            let vd = _mm_mul_ps(dd, _mm_set1_ps(xb.d));
            sum03 = _mm_fmadd_ps(vd, diff, sum03);
        }
    }
    let mut out = [0.0f32; 4];
    // SAFETY: `out` has 4 f32s on the stack.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), sum03);
    }
    out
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
