// The fast tail and the careful path give the same answer for malformed text: a character left
// over, padding after a whole block, and '=' where no padding goes.
use tail::{decode_careful, decode_tail, decode_tail_checked, DecodeError};

type Decode = fn(&[u8], &mut [u8]) -> Result<usize, DecodeError>;

fn decode(f: Decode, src: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let mut dst = [0u8; 64];
    f(src, &mut dst).map(|n| dst[..n].to_vec())
}

#[test]
fn malformed_text_is_rejected() {
    for s in ["AAAAA", "AAAA=", "AAAAA=", "====", "=AAA", "AA=A"] {
        assert_eq!(decode(decode_tail, s.as_bytes()), Err(DecodeError::Invalid), "{s}");
        assert_eq!(decode(decode_tail_checked, s.as_bytes()), Err(DecodeError::Invalid), "{s}");
    }
}

/// Every text of 1 to 8 characters made of a digit that's zero, one that isn't, '=' and a
/// character Base64 doesn't have.
#[test]
fn the_fast_tail_agrees_with_the_careful_path() {
    const CHARS: [u8; 4] = *b"A/=*";
    for len in 1..=8u32 {
        for n in 0..4usize.pow(len) {
            let src: Vec<u8> = (0..len).map(|i| CHARS[n / 4usize.pow(i) % 4]).collect();
            let careful = decode(decode_careful, &src);
            let text = String::from_utf8_lossy(&src);
            assert_eq!(decode(decode_tail, &src), careful, "{text}");
            assert_eq!(decode(decode_tail_checked, &src), careful, "{text}");
        }
    }
}
