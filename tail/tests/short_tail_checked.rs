use tail::{decode_tail_checked, DecodeError};

#[test]
fn a_padded_tail_shorter_than_a_block_is_rejected() {
    for s in ["=", "A=", "AA="] {
        let mut dst = [0u8; 64];
        assert_eq!(decode_tail_checked(s.as_bytes(), &mut dst), Err(DecodeError::Invalid), "{s}");
        assert_eq!(dst, [0u8; 64], "{s} wrote bytes");
    }
}
