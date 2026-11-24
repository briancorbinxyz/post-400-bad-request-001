use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use j4s_bench::*;
use std::hint::black_box;
use std::time::Duration;

type F = unsafe fn(&[u8], &mut [u8]) -> Result<usize, DecodeError>;

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

fn tail_fns() -> Vec<(&'static str, F)> {
    let mut v: Vec<(&'static str, F)> =
        vec![("raw", tail_raw), ("guarded", tail_guarded), ("slice", tail_slice)];
    #[cfg(feature = "nightly")]
    v.push(("select", tail_select));
    v
}

fn decode_fns() -> Vec<(&'static str, F)> {
    let mut v: Vec<(&'static str, F)> = vec![
        ("raw", decode_raw),
        ("raw_blocks_slice_tail", decode_raw_blocks_slice_tail),
        ("guarded", decode_guarded),
        ("slice", decode_slice),
    ];
    #[cfg(feature = "nightly")]
    v.push(("select", decode_select));
    v.push(("careful_scalar", decode_careful));
    v
}

/// One tail, one length, repeated: the branch predictor sees the same thing every time.
fn tail(c: &mut Criterion) {
    let mut g = c.benchmark_group("tail");
    // decoded bytes -> encoded tail: 3 -> "xxxx", 1 -> "xx==", 15 -> 20, 30 -> 40,
    // 32 -> 44 with "=", 33 -> 44, 44 -> 60 with "=", 45 -> 60
    for n in [1usize, 3, 15, 30, 32, 33, 44, 45] {
        let text = encode(&bytes(n, n as u64));
        let label = format!("{}ch_{}B", text.len(), n);
        for (name, f) in tail_fns() {
            g.bench_with_input(BenchmarkId::new(name, &label), &text, |b, text| {
                let mut dst = [0u8; 64];
                b.iter(|| unsafe { f(black_box(text), black_box(&mut dst)) })
            });
        }
    }
    g.finish();
}

/// 256 tails of shuffled lengths and paddings, so the size isn't predictable.
fn tail_mixed(c: &mut Criterion) {
    let mut g = c.benchmark_group("tail_mixed");
    let sizes = bytes(256, 42);
    let texts: Vec<Vec<u8>> = sizes
        .iter()
        .enumerate()
        .map(|(i, &s)| encode(&bytes(1 + s as usize % 45, i as u64)))
        .collect();
    g.throughput(Throughput::Elements(texts.len() as u64));
    for (name, f) in tail_fns() {
        g.bench_function(name, |b| {
            let mut dst = [0u8; 64];
            b.iter(|| {
                let mut total = 0;
                for text in &texts {
                    total += unsafe { f(black_box(text), black_box(&mut dst)) }.unwrap();
                }
                total
            })
        });
    }
    g.finish();
}

/// Whole decodes: full blocks then one tail.
fn decode(c: &mut Criterion) {
    let mut g = c.benchmark_group("decode");
    for n in [24usize, 66, 1002, 65535] {
        let text = encode(&bytes(n, n as u64));
        g.throughput(Throughput::Bytes(text.len() as u64));
        for (name, f) in decode_fns() {
            g.bench_with_input(BenchmarkId::new(name, format!("{n}B")), &text, |b, text| {
                let mut dst = vec![0u8; n + 64];
                b.iter(|| unsafe { f(black_box(text), black_box(&mut dst)) })
            });
        }
    }
    g.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    targets = tail, tail_mixed, decode
}
criterion_main!(benches);
