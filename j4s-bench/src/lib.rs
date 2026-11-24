//! A Base64 decoder for AVX-512 VBMI, written to measure one thing: what the
//! store costs when it goes through a bounds-checked slice and not a raw
//! masked store.
//!
//! Every variant shares the load, the lookup, the error check and the packing.
//! They differ only in how the decoded bytes reach the destination.
//!
//! Not HotSpot's code and not a port of it. The vector steps follow the
//! published VBMI method (lookup with `vpermi2b`, merge with `vpmaddubsw` and
//! `vpmaddwd`, pack with `vpermb`). Simplifications: the tail is the last 1 to
//! 64 characters, and the unused bits of a padded group are not checked.
#![cfg_attr(feature = "nightly", feature(portable_simd))]

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512vbmi",
    target_feature = "avx512bw",
    target_feature = "bmi2"
)))]
compile_error!("build on an AVX-512 VBMI machine with -C target-cpu=native");

use std::arch::x86_64::*;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum DecodeError {
    Invalid,
    NoSpace,
}

const INVALID: u8 = 0x80;

const fn lut() -> [u8; 128] {
    let mut t = [INVALID; 128];
    let mut i = 0;
    while i < 26 {
        t[b'A' as usize + i] = i as u8;
        t[b'a' as usize + i] = 26 + i as u8;
        i += 1;
    }
    let mut i = 0;
    while i < 10 {
        t[b'0' as usize + i] = 52 + i as u8;
        i += 1;
    }
    t[b'+' as usize] = 62;
    t[b'/' as usize] = 63;
    t
}

/// Character to 6-bit value; 0x80 marks a character that isn't Base64.
static LUT: [u8; 128] = lut();

const fn pack_idx() -> [u8; 64] {
    let mut p = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        p[3 * i] = (4 * i + 2) as u8;
        p[3 * i + 1] = (4 * i + 1) as u8;
        p[3 * i + 2] = (4 * i) as u8;
        i += 1;
    }
    p
}

/// Picks the 3 decoded bytes out of each 32-bit lane, in order.
static PACK: [u8; 64] = pack_idx();

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Plain scalar encoder, used to make inputs for the tests and the benchmark.
pub fn encode(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]);
        out.push(ALPHABET[(n >> 18) as usize & 63]);
        out.push(ALPHABET[(n >> 12) as usize & 63]);
        out.push(if chunk.len() > 1 { ALPHABET[(n >> 6) as usize & 63] } else { b'=' });
        out.push(if chunk.len() > 2 { ALPHABET[n as usize & 63] } else { b'=' });
    }
    out
}

fn value(c: u8) -> Result<u32, DecodeError> {
    match LUT.get(c as usize) {
        Some(&v) if v != INVALID => Ok(u32::from(v)),
        _ => Err(DecodeError::Invalid),
    }
}

/// The careful way, one character at a time, every write bounds-checked.
/// The fast tail falls back to this, as HotSpot's fix falls back to Java.
pub fn decode_careful(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    let body = src.iter().position(|&c| c == b'=').map_or(src, |p| &src[..p]);
    let pads = src.len() - body.len();
    if src[body.len()..].iter().any(|&c| c != b'=') || pads > 2 || (pads > 0 && src.len() % 4 != 0)
    {
        return Err(DecodeError::Invalid);
    }
    let mut w = 0;
    let mut groups = body.chunks_exact(4);
    for g in &mut groups {
        let bits = value(g[0])? << 18 | value(g[1])? << 12 | value(g[2])? << 6 | value(g[3])?;
        dst[w..w + 3].copy_from_slice(&[(bits >> 16) as u8, (bits >> 8) as u8, bits as u8]);
        w += 3;
    }
    match *groups.remainder() {
        [] => {}
        [a, b] => {
            dst[w] = ((value(a)? << 6 | value(b)?) >> 4) as u8;
            w += 1;
        }
        [a, b, c] => {
            let bits = value(a)? << 12 | value(b)? << 6 | value(c)?;
            dst[w..w + 2].copy_from_slice(&[(bits >> 10) as u8, (bits >> 2) as u8]);
            w += 2;
        }
        _ => return Err(DecodeError::Invalid),
    }
    Ok(w)
}

#[derive(Clone, Copy)]
struct Consts {
    lo: __m512i,
    hi: __m512i,
    pack: __m512i,
    merge1: __m512i,
    merge2: __m512i,
}

#[inline(always)]
fn consts() -> Consts {
    // SAFETY: LUT is 128 bytes and PACK is 64, so each load reads 64 bytes in bounds.
    unsafe {
        Consts {
            lo: _mm512_loadu_si512(LUT.as_ptr().cast()),
            hi: _mm512_loadu_si512(LUT.as_ptr().add(64).cast()),
            pack: _mm512_loadu_si512(PACK.as_ptr().cast()),
            merge1: _mm512_set1_epi32(0x0140_0140),
            merge2: _mm512_set1_epi32(0x0001_1000),
        }
    }
}

/// 64 characters in, 48 decoded bytes out (in the low 48 lanes), plus one
/// error bit per character that isn't Base64.
#[inline(always)]
fn translate(c: &Consts, input: __m512i) -> (__m512i, u64) {
    // SAFETY: register-only operations; the crate refuses to build without these CPU features.
    unsafe {
        let values = _mm512_permutex2var_epi8(c.lo, input, c.hi);
        let errors = _mm512_movepi8_mask(_mm512_or_si512(values, input));
        let pairs = _mm512_maddubs_epi16(values, c.merge1);
        let quads = _mm512_madd_epi16(pairs, c.merge2);
        (_mm512_permutexvar_epi8(c.pack, quads), errors)
    }
}

#[inline(always)]
fn to_bytes(v: __m512i) -> [u8; 64] {
    let mut scratch = [0u8; 64];
    // SAFETY: a fixed 64-byte store into a 64-byte local.
    unsafe { _mm512_storeu_si512(scratch.as_mut_ptr().cast(), v) };
    scratch
}

const BLOCK_MASK: u64 = (1 << 48) - 1;

/// How decoded bytes reach the destination. `w` is how many are there already.
///
/// # Safety
/// For `Raw`, and for the block step of `RawBlocksSliceTail`, the caller must
/// guarantee the destination has room: nothing checks. The others check.
trait Store {
    /// Store the 48 bytes of a full block. `more` says another full block follows.
    unsafe fn block(dst: &mut [u8], w: usize, packed: __m512i, more: bool)
        -> Result<(), DecodeError>;
    /// Store the first `out` bytes of the tail.
    unsafe fn tail(dst: &mut [u8], w: usize, packed: __m512i, out: usize)
        -> Result<(), DecodeError>;
}

/// A plain 64-byte store, as HotSpot's block loop makes. Only 48 bytes are
/// decoded output; the 16 after them are overwritten by whatever comes next.
#[inline(always)]
unsafe fn raw_block_full(dst: &mut [u8], w: usize, packed: __m512i) {
    _mm512_storeu_si512(dst.as_mut_ptr().add(w).cast(), packed);
}

/// Exactly 48 bytes, through a constant mask.
#[inline(always)]
unsafe fn raw_block_masked(dst: &mut [u8], w: usize, packed: __m512i) {
    _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(w).cast(), BLOCK_MASK, packed);
}

/// Full store while another block follows to cover the spare 16 bytes;
/// exact masked store for the last block.
#[inline(always)]
unsafe fn raw_block(dst: &mut [u8], w: usize, packed: __m512i, more: bool) {
    if more {
        raw_block_full(dst, w, packed);
    } else {
        raw_block_masked(dst, w, packed);
    }
}

/// The store HotSpot's stub makes: a mask built from the size, no bounds.
#[inline(always)]
unsafe fn raw_tail(dst: &mut [u8], w: usize, packed: __m512i, out: usize) {
    let mask = _bzhi_u64(u64::MAX, out as u32);
    _mm512_mask_storeu_epi8(dst.as_mut_ptr().add(w).cast(), mask, packed);
}

#[inline(always)]
fn slice_block(dst: &mut [u8], w: usize, packed: __m512i) {
    dst[w..][..48].copy_from_slice(&to_bytes(packed)[..48]);
}

/// The store the article recommends: a wrong `out` panics here.
#[inline(always)]
fn slice_tail(dst: &mut [u8], w: usize, packed: __m512i, out: usize) {
    dst[w..][..out].copy_from_slice(&to_bytes(packed)[..out]);
}

#[inline(always)]
fn room(dst: &[u8], w: usize, need: usize) -> Result<(), DecodeError> {
    match dst.len().checked_sub(w) {
        Some(room) if room >= need => Ok(()),
        _ => Err(DecodeError::NoSpace),
    }
}

/// Raw masked stores everywhere, nothing checked. HotSpot's shape.
struct Raw;
impl Store for Raw {
    #[inline(always)]
    unsafe fn block(dst: &mut [u8], w: usize, packed: __m512i, more: bool)
        -> Result<(), DecodeError> {
        raw_block(dst, w, packed, more);
        Ok(())
    }
    #[inline(always)]
    unsafe fn tail(dst: &mut [u8], w: usize, p: __m512i, out: usize) -> Result<(), DecodeError> {
        raw_tail(dst, w, p, out);
        Ok(())
    }
}

/// Raw block stores, bounds-checked slice copy for the tail only.
struct RawBlocksSliceTail;
impl Store for RawBlocksSliceTail {
    #[inline(always)]
    unsafe fn block(dst: &mut [u8], w: usize, packed: __m512i, more: bool)
        -> Result<(), DecodeError> {
        raw_block(dst, w, packed, more);
        Ok(())
    }
    #[inline(always)]
    unsafe fn tail(dst: &mut [u8], w: usize, p: __m512i, out: usize) -> Result<(), DecodeError> {
        slice_tail(dst, w, p, out);
        Ok(())
    }
}

/// Every store through a bounds-checked slice copy.
struct Slice;
impl Store for Slice {
    #[inline(always)]
    unsafe fn block(dst: &mut [u8], w: usize, packed: __m512i, _more: bool)
        -> Result<(), DecodeError> {
        slice_block(dst, w, packed);
        Ok(())
    }
    #[inline(always)]
    unsafe fn tail(dst: &mut [u8], w: usize, p: __m512i, out: usize) -> Result<(), DecodeError> {
        slice_tail(dst, w, p, out);
        Ok(())
    }
}

/// Raw masked stores, each behind an explicit check against the destination length.
struct Guarded;
impl Store for Guarded {
    #[inline(always)]
    unsafe fn block(dst: &mut [u8], w: usize, packed: __m512i, more: bool)
        -> Result<(), DecodeError> {
        // The full 64-byte store needs a following block and the room; else exactly 48.
        if more && room(dst, w, 64).is_ok() {
            raw_block_full(dst, w, packed);
        } else {
            room(dst, w, 48)?;
            raw_block_masked(dst, w, packed);
        }
        Ok(())
    }
    #[inline(always)]
    unsafe fn tail(dst: &mut [u8], w: usize, p: __m512i, out: usize) -> Result<(), DecodeError> {
        room(dst, w, out)?;
        raw_tail(dst, w, p, out);
        Ok(())
    }
}

/// Slice copies for blocks; portable SIMD's bounds-aware masked store for the tail.
#[cfg(feature = "nightly")]
struct Select;
#[cfg(feature = "nightly")]
impl Store for Select {
    #[inline(always)]
    unsafe fn block(dst: &mut [u8], w: usize, packed: __m512i, _more: bool)
        -> Result<(), DecodeError> {
        slice_block(dst, w, packed);
        Ok(())
    }
    #[inline(always)]
    unsafe fn tail(dst: &mut [u8], w: usize, p: __m512i, out: usize) -> Result<(), DecodeError> {
        use std::simd::{Mask, Simd};
        let mask = Mask::from_bitmask(_bzhi_u64(u64::MAX, out as u32));
        Simd::<u8, 64>::from(p).store_select(&mut dst[w..], mask);
        Ok(())
    }
}

/// The last 1 to 64 characters.
#[inline(always)]
unsafe fn tail_with<S: Store>(
    c: &Consts,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
) -> Result<usize, DecodeError> {
    let len = src.len();
    // The check HotSpot's fix added, plus ragged lengths: these go the careful way.
    if len < 4 || len % 4 != 0 {
        return decode_careful(src, &mut dst[w..]).map(|n| w + n);
    }
    let mut out = len / 4 * 3;
    let mut chars = len;
    if src[len - 1] == b'=' {
        out -= 1;
        chars -= 1;
        if src[len - 2] == b'=' {
            out -= 1;
            chars -= 1;
        }
    }
    // Lanes past the input, and the padding, read as 'A' (value 0).
    let in_mask = _bzhi_u64(u64::MAX, chars as u32);
    // SAFETY: the mask covers only the first `chars` bytes of `src`.
    let input = _mm512_mask_loadu_epi8(_mm512_set1_epi8(b'A' as i8), in_mask, src.as_ptr().cast());
    let (packed, errors) = translate(c, input);
    if errors != 0 {
        return Err(DecodeError::Invalid);
    }
    S::tail(dst, w, packed, out)?;
    Ok(w + out)
}

#[inline(always)]
unsafe fn decode_with<S: Store>(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    if src.is_empty() {
        return Ok(0);
    }
    let c = consts();
    let (blocks, tail) = src.split_at((src.len() - 1) / 64 * 64);
    let mut w = 0;
    let last = blocks.len() / 64;
    for (i, block) in blocks.chunks_exact(64).enumerate() {
        // SAFETY: `block` is exactly 64 bytes.
        let input = _mm512_loadu_si512(block.as_ptr().cast());
        let (packed, errors) = translate(&c, input);
        if errors != 0 {
            return Err(DecodeError::Invalid);
        }
        S::block(dst, w, packed, i + 1 < last)?;
        w += 48;
    }
    tail_with::<S>(&c, tail, dst, w)
}

/// Whole decode, raw masked stores, nothing checked.
///
/// # Safety
/// `dst` must have room for every decoded byte.
pub unsafe fn decode_raw(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    decode_with::<Raw>(src, dst)
}

/// Whole decode, raw block stores, bounds-checked tail.
///
/// # Safety
/// `dst` must have room for the decoded bytes of every full block.
pub unsafe fn decode_raw_blocks_slice_tail(
    src: &[u8],
    dst: &mut [u8],
) -> Result<usize, DecodeError> {
    decode_with::<RawBlocksSliceTail>(src, dst)
}

/// Whole decode, every store a bounds-checked slice copy.
pub fn decode_slice(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    // SAFETY: Slice checks every store.
    unsafe { decode_with::<Slice>(src, dst) }
}

/// Whole decode, raw masked stores behind explicit length checks.
pub fn decode_guarded(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    // SAFETY: Guarded checks the room before every store.
    unsafe { decode_with::<Guarded>(src, dst) }
}

/// Whole decode, slice copies for blocks and `store_select` for the tail.
#[cfg(feature = "nightly")]
pub fn decode_select(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    // SAFETY: Select's stores are both bounds-aware.
    unsafe { decode_with::<Select>(src, dst) }
}

/// Tail only (1 to 64 characters), raw masked store.
///
/// # Safety
/// `dst` must have room for every decoded byte.
pub unsafe fn tail_raw(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    assert!((1..=64).contains(&src.len()));
    tail_with::<Raw>(&consts(), src, dst, 0)
}

/// Tail only, bounds-checked slice copy.
pub fn tail_slice(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    assert!((1..=64).contains(&src.len()));
    // SAFETY: Slice checks every store.
    unsafe { tail_with::<Slice>(&consts(), src, dst, 0) }
}

/// Tail only, raw masked store behind an explicit length check.
pub fn tail_guarded(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    assert!((1..=64).contains(&src.len()));
    // SAFETY: Guarded checks the room before the store.
    unsafe { tail_with::<Guarded>(&consts(), src, dst, 0) }
}

/// Tail only, portable SIMD's `store_select`.
#[cfg(feature = "nightly")]
pub fn tail_select(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    assert!((1..=64).contains(&src.len()));
    // SAFETY: store_select makes no access outside `dst`.
    unsafe { tail_with::<Select>(&consts(), src, dst, 0) }
}
