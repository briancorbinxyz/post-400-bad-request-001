// The regression test the closed PR proposed, in spirit: a padded tail
// shorter than one block is rejected, and nothing is written.
use tail::{decode_tail, hotspot_output_mask, DecodeError};

#[test]
fn a_padded_tail_shorter_than_a_block_is_rejected() {
    for s in ["=", "A=", "AA="] {
        let mut dst = [0u8; 64];
        assert_eq!(
            decode_tail(s.as_bytes(), &mut dst),
            Err(DecodeError::Invalid),
            "{s}"
        );
        assert_eq!(dst, [0u8; 64], "{s} wrote bytes");
    }
}

#[test]
fn the_hotspot_arithmetic_masks_all_64_bytes() {
    // A 1-byte tail with one '=': size (1 / 4) * 3 - 1 = -1, so the store mask keeps every byte.
    assert_eq!(hotspot_output_mask(1, 1), u64::MAX);
    assert_eq!(hotspot_output_mask(4, 1), 0b11);
}
