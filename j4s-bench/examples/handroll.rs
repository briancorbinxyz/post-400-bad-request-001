//! The same hand-written timing loop as the Mojo harness (`j4s.mojo`), so the
//! two languages are measured the same way: batches sized to about half a
//! millisecond, 50 warm-up batches, 300 measured, median and best per call.
use j4s_bench::*;
use std::hint::black_box;
use std::time::Instant;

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

fn report(name: &str, samples: &mut [f64]) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{name} median {} min {}", samples[samples.len() / 2], samples[0]);
}

fn bench(name: &str, f: F, text: &[u8], dst_len: usize) {
    let mut dst = vec![0u8; dst_len];
    let mut iters = 64u64;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(unsafe { f(black_box(text), black_box(&mut dst)) }.ok());
        }
        if t0.elapsed().as_nanos() > 500_000 || iters > 100_000_000 {
            break;
        }
        iters *= 2;
    }
    let mut samples = Vec::new();
    for s in 0..350 {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(unsafe { f(black_box(text), black_box(&mut dst)) }.ok());
        }
        let ns = t0.elapsed().as_nanos() as f64;
        if s >= 50 {
            samples.push(ns / iters as f64);
        }
    }
    report(name, &mut samples);
}

fn bench_mixed(name: &str, f: F, texts: &[Vec<u8>]) {
    let mut dst = vec![0u8; 64];
    let mut samples = Vec::new();
    for s in 0..350 {
        let t0 = Instant::now();
        for _ in 0..2000 {
            let mut total = 0;
            for text in texts {
                total += unsafe { f(black_box(text), black_box(&mut dst)) }.unwrap();
            }
            black_box(total);
        }
        let ns = t0.elapsed().as_nanos() as f64;
        if s >= 50 {
            samples.push(ns / 2000.0);
        }
    }
    report(name, &mut samples);
}

fn main() {
    let tails: [(&str, F); 3] = [("raw", tail_raw), ("guarded", tail_guarded), ("slice", tail_slice)];
    for n in [1usize, 3, 15, 30, 32, 33, 44, 45] {
        let text = encode(&bytes(n, n as u64));
        for (name, f) in tails {
            bench(&format!("tail/{name}/{}ch_{n}B", text.len()), f, &text, 64);
        }
    }
    let sizes = bytes(256, 42);
    let texts: Vec<Vec<u8>> =
        sizes.iter().enumerate().map(|(i, &s)| encode(&bytes(1 + s as usize % 45, i as u64))).collect();
    for (name, f) in tails {
        bench_mixed(&format!("tail_mixed/{name}"), f, &texts);
    }
    let decodes: [(&str, F); 5] = [
        ("raw", decode_raw),
        ("raw_blocks_slice_tail", decode_raw_blocks_slice_tail),
        ("guarded", decode_guarded),
        ("slice", decode_slice),
        ("careful_scalar", decode_careful),
    ];
    for n in [24usize, 66, 1002, 65535] {
        let text = encode(&bytes(n, n as u64));
        for (name, f) in decodes {
            bench(&format!("decode/{name}/{n}B"), f, &text, n + 64);
        }
    }
}
