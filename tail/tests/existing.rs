// Tests shaped like a suite that checks valid inputs and bad characters,
// but never a padded tail shorter than one block.
use tail::{decode_tail, DecodeError};

fn decode(s: &str) -> Result<Vec<u8>, DecodeError> {
    let mut dst = [0u8; 64];
    decode_tail(s.as_bytes(), &mut dst).map(|n| dst[..n].to_vec())
}

#[test]
fn whole_blocks() {
    assert_eq!(decode("TWFu").unwrap(), b"Man");
    assert_eq!(decode("TWFuTWFu").unwrap(), b"ManMan");
}

#[test]
fn padded_blocks() {
    assert_eq!(decode("TWE=").unwrap(), b"Ma");
    assert_eq!(decode("TQ==").unwrap(), b"M");
    assert_eq!(decode("TWFuTQ==").unwrap(), b"ManM");
}

#[test]
fn a_bad_character() {
    assert_eq!(decode("TW*u"), Err(DecodeError::Invalid));
}
