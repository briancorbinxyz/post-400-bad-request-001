//! A simplified model of the tail step of an AVX-512 Base64 decoder, after
//! HotSpot's `generate_base64_decodeBlock` (before openjdk/jdk 5177a70).
//! Not a port of the SIMD code: the masked vector store is a slice copy.

#[derive(Debug, PartialEq)]
pub enum DecodeError {
    Invalid,
}

fn value(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some(u32::from(c - b'A')),
        b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
        b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// The careful way, one character at a time: what HotSpot's fix falls back to
/// (`L_bruteForce`, then Java).
pub fn decode_careful(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    let body = src
        .iter()
        .position(|&c| c == b'=')
        .map_or(src, |p| &src[..p]);
    let pads = src.len() - body.len();
    if src[body.len()..].iter().any(|&c| c != b'=') || pads > 2 || (pads > 0 && src.len() % 4 != 0)
    {
        return Err(DecodeError::Invalid);
    }
    let (mut bits, mut n, mut w) = (0u32, 0, 0);
    for &c in body {
        bits = (bits << 6) | value(c).ok_or(DecodeError::Invalid)?;
        n += 1;
        if n == 4 {
            dst[w..w + 3].copy_from_slice(&[(bits >> 16) as u8, (bits >> 8) as u8, bits as u8]);
            w += 3;
            n = 0;
            bits = 0;
        }
    }
    match n {
        0 => {}
        2 => {
            dst[w] = (bits >> 4) as u8;
            w += 1;
        }
        3 => {
            dst[w..w + 2].copy_from_slice(&[(bits >> 10) as u8, (bits >> 2) as u8]);
            w += 2;
        }
        _ => return Err(DecodeError::Invalid),
    }
    Ok(w)
}

/// Whole blocks of four, with '=' only as the last one's padding. Anything else, such as a
/// character left over, is for the careful path to judge.
fn is_whole_blocks(src: &[u8]) -> bool {
    let digits = src.iter().position(|&c| c == b'=').unwrap_or(src.len());
    src.len() % 4 == 0 && src.len() - digits <= 2 && src[digits..].iter().all(|&c| c == b'=')
}

/// The fast tail: 1 to 63 bytes left. The output size is (len / 4) * 3, less
/// one for each '=' at the end, and that many bytes are stored.
pub fn decode_tail(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    // The check HotSpot's fix added: a tail shorter than one block goes the careful way.
    if src.len() < 4 {
        return decode_careful(src, dst);
    }
    let mut out = src.len() / 4 * 3;
    if src[src.len() - 1] == b'=' {
        out -= 1;
        if src[src.len() - 2] == b'=' {
            out -= 1;
        }
    }
    if !is_whole_blocks(src) {
        return decode_careful(src, dst);
    }
    let mut decoded = [0u8; 48];
    for (i, group) in src.chunks_exact(4).enumerate() {
        let mut bits = 0u32;
        for &c in group {
            let v = if c == b'=' {
                0
            } else {
                value(c).ok_or(DecodeError::Invalid)?
            };
            bits = (bits << 6) | v;
        }
        decoded[i * 3..i * 3 + 3].copy_from_slice(&[
            (bits >> 16) as u8,
            (bits >> 8) as u8,
            bits as u8,
        ]);
    }
    dst[..out].copy_from_slice(&decoded[..out]);
    Ok(out)
}

/// What `bzhiq` does: keep the low `index` bits of `x`, where `index` is the
/// low 8 bits of the register; at 64 or more, nothing is cleared.
pub fn bzhi(x: u64, index: u64) -> u64 {
    let n = index & 0xff;
    if n >= 64 {
        x
    } else {
        x & ((1u64 << n) - 1)
    }
}

/// The HotSpot arithmetic as written: a signed size, decremented per '='.
/// Returns the store mask the masked 64-byte store would use.
pub fn hotspot_output_mask(tail_len: i64, pads: i64) -> u64 {
    let output_size = tail_len / 4 * 3 - pads;
    bzhi(u64::MAX, output_size as u64)
}

/// The output size with the overflow handled where it happens: no size if
/// the '=' would take it below zero.
pub fn checked_output_size(src: &[u8]) -> Option<usize> {
    let mut out = src.len() / 4 * 3;
    if src.last() == Some(&b'=') {
        out = out.checked_sub(1)?;
        if src.len().checked_sub(2).and_then(|i| src.get(i)) == Some(&b'=') {
            out = out.checked_sub(1)?;
        }
    }
    Some(out)
}

/// The fast tail with checked arithmetic and no length guard: when there is
/// no size, it goes the careful way.
pub fn decode_tail_checked(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    let Some(out) = checked_output_size(src) else {
        return decode_careful(src, dst);
    };
    if !is_whole_blocks(src) {
        return decode_careful(src, dst);
    }
    let mut decoded = [0u8; 48];
    for (i, group) in src.chunks_exact(4).enumerate() {
        let mut bits = 0u32;
        for &c in group {
            let v = if c == b'=' {
                0
            } else {
                value(c).ok_or(DecodeError::Invalid)?
            };
            bits = (bits << 6) | v;
        }
        decoded[i * 3..i * 3 + 3].copy_from_slice(&[
            (bits >> 16) as u8,
            (bits >> 8) as u8,
            bits as u8,
        ]);
    }
    dst[..out].copy_from_slice(&decoded[..out]);
    Ok(out)
}
