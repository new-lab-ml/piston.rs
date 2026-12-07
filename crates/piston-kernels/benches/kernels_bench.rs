use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use piston_gguf::GgmlType;
use piston_hw::SimdCaps;
use piston_kernels::{mat_vec_mul, vec_dot};

fn make_quant_row(ty: GgmlType, cols: usize) -> Vec<u8> {
    let bytes = ty.byte_size(cols as u64).unwrap() as usize;
    let mut raw = vec![0u8; bytes];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = ((i * 37 + 13) % 256) as u8;
    }
    raw
}

fn bench_vec_dot(c: &mut Criterion) {
    let simd = SimdCaps::detect();
    let cols = 3072;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 1536.0) * 0.001).collect();

    let mut group = c.benchmark_group("vec_dot_3072");
    for ty in [
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq4Xs,
    ] {
        let row = make_quant_row(ty, cols);
        group.bench_function(format!("{ty}"), |b| {
            b.iter(|| vec_dot(ty, black_box(&row), black_box(&x), simd).unwrap())
        });
    }
    group.finish();
}

fn bench_mat_vec_mul(c: &mut Criterion) {
    let simd = SimdCaps::detect();
    let rows = 3072;
    let cols = 3072;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 1536.0) * 0.001).collect();
    let mut out = vec![0.0f32; rows];
    let row_bytes = GgmlType::Q4K.byte_size(cols as u64).unwrap() as usize;
    let weights = vec![0x3Au8; rows * row_bytes];

    c.bench_function("mat_vec_mul_q4k_3072x3072_t6", |b| {
        b.iter(|| {
            mat_vec_mul(
                GgmlType::Q4K,
                black_box(&weights),
                rows,
                cols,
                black_box(&x),
                &mut out,
                6,
                simd,
            )
            .unwrap()
        })
    });
}

criterion_group!(benches, bench_vec_dot, bench_mat_vec_mul);
criterion_main!(benches);
