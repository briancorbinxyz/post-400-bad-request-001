use proptastic::{bytes, for_all};
use tail::{decode_careful, decode_tail, decode_tail_checked, DecodeError};

type Decode = fn(&[u8], &mut [u8]) -> Result<usize, DecodeError>;

fn run(decode: Decode, text: &str) -> Result<Vec<u8>, DecodeError> {
    let mut dst = [0u8; 64];
    decode(text.as_bytes(), &mut dst).map(|n| dst[..n].to_vec())
}

#[test]
fn the_fast_tail_answers_as_the_careful_path_does() {
    // Up to 45 bytes is up to 60 characters: one tail.
    for_all(bytes().of_size(0..=45).in_base64().non_canonical()).check(|text| {
        let careful = run(decode_careful, &text);
        assert_eq!(run(decode_tail, &text), careful);
        assert_eq!(run(decode_tail_checked, &text), careful);
    });
}
