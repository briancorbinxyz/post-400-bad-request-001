//! The article's store_select snippet, verbatim, then run with an all-ones mask.
#![feature(portable_simd)]
use std::simd::{Mask, Simd};

fn store_tail(dst: &mut [u8], decoded: Simd<u8, 64>) {
    // Even Java4Shell's all-ones mask writes only dst.len() bytes.
    decoded.store_select(dst, Mask::from_bitmask(u64::MAX));
}

fn main() {
    let mut arena = [0u8; 128];
    let promised = 16;
    store_tail(&mut arena[..promised], Simd::splat(0x41));
    let written = arena.iter().filter(|&&b| b == 0x41).count();
    println!("destination: {promised} bytes; bytes written: {written}; past the end: {}", written - promised);
}
