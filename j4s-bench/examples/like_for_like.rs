//! The article's like-for-like snippet, verbatim, then run on Java4Shell's input shape.
use std::arch::x86_64::*;

// Like-for-like: the same bug, in Rust.
#[target_feature(enable = "avx512bw,bmi2")]
unsafe fn store_tail(dst: *mut u8, decoded: __m512i, len: usize, pads: usize) {
    let out = (len / 4 * 3).wrapping_sub(pads);     // wraps, as the C++ does
    let mask = _bzhi_u64(u64::MAX, out as u32);       // low 8 bits 255: all ones
    _mm512_mask_storeu_epi8(dst as *mut i8, mask, decoded);  // 64 bytes, no bounds
}

fn main() {
    assert!(is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("bmi2"));
    // One 128-byte allocation. The decoder was promised only the first 16 bytes of it.
    let mut arena = [0u8; 128];
    let promised = 16;
    unsafe {
        let decoded = _mm512_set1_epi8(0x41);
        store_tail(arena.as_mut_ptr(), decoded, 2, 1); // "A=": length 2, one '='
    }
    let written = arena.iter().filter(|&&b| b == 0x41).count();
    println!("destination: {promised} bytes; bytes written: {written}; past the end: {}", written - promised);
}
