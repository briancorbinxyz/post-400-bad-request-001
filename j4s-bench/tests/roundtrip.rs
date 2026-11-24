use j4s_bench::*;

type F = unsafe fn(&[u8], &mut [u8]) -> Result<usize, DecodeError>;

fn decoders() -> Vec<(&'static str, F, bool)> {
    // name, function, checks its own bounds
    let mut v: Vec<(&'static str, F, bool)> = vec![
        ("careful", decode_careful, true),
        ("raw", decode_raw, false),
        ("raw_blocks_slice_tail", decode_raw_blocks_slice_tail, false),
        ("slice", decode_slice, true),
        ("guarded", decode_guarded, true),
    ];
    #[cfg(feature = "nightly")]
    v.push(("select", decode_select, true));
    v
}

fn tails() -> Vec<(&'static str, F)> {
    let mut v: Vec<(&'static str, F)> =
        vec![("raw", tail_raw), ("slice", tail_slice), ("guarded", tail_guarded)];
    #[cfg(feature = "nightly")]
    v.push(("select", tail_select));
    v
}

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

#[test]
fn every_length_round_trips_and_writes_nothing_else() {
    for n in 0..=400 {
        let plain = bytes(n, n as u64 + 7);
        let text = encode(&plain);
        for (name, f, checked) in decoders() {
            // In an arena with canaries: nothing past the decoded bytes may change.
            let mut arena = vec![0xAAu8; n + 128];
            let got = unsafe { f(&text, &mut arena) };
            assert_eq!(got, Ok(n), "{name} length {n}");
            assert_eq!(&arena[..n], &plain[..], "{name} length {n}");
            assert!(arena[n..].iter().all(|&b| b == 0xAA), "{name} length {n} wrote past the end");
            // Into a destination of exactly the right size.
            if checked {
                let mut exact = vec![0u8; n];
                assert_eq!(unsafe { f(&text, &mut exact) }, Ok(n), "{name} exact {n}");
                assert_eq!(exact, plain, "{name} exact {n}");
            }
        }
    }
}

#[test]
fn tail_functions_agree() {
    for n in 1..=48 {
        let plain = bytes(n, n as u64 + 99);
        let text = encode(&plain);
        for (name, f) in tails() {
            let mut arena = [0xAAu8; 128];
            assert_eq!(unsafe { f(&text, &mut arena) }, Ok(n), "{name} length {n}");
            assert_eq!(&arena[..n], &plain[..], "{name} length {n}");
            assert!(arena[n..].iter().all(|&b| b == 0xAA), "{name} length {n} wrote past the end");
        }
    }
}

#[test]
fn a_bad_character_is_rejected() {
    let mut in_block = encode(&bytes(300, 1));
    in_block[10] = b'*';
    let mut in_tail = encode(&bytes(300, 2));
    let last = in_tail.len() - 2;
    in_tail[last] = b'*';
    for (name, f, _) in decoders() {
        let mut dst = vec![0u8; 400];
        assert_eq!(unsafe { f(&in_block, &mut dst) }, Err(DecodeError::Invalid), "{name} block");
        assert_eq!(unsafe { f(&in_tail, &mut dst) }, Err(DecodeError::Invalid), "{name} tail");
    }
}

#[test]
fn a_padded_tail_shorter_than_a_block_is_rejected() {
    for s in ["=", "A=", "AA="] {
        for (name, f) in tails() {
            let mut dst = [0u8; 64];
            assert_eq!(unsafe { f(s.as_bytes(), &mut dst) }, Err(DecodeError::Invalid), "{name} {s}");
            assert_eq!(dst, [0u8; 64], "{name} {s} wrote bytes");
        }
    }
}

#[test]
fn checked_stores_refuse_a_short_destination() {
    let text = encode(&bytes(300, 3));
    let mut short = vec![0u8; 299];
    assert_eq!(decode_guarded(&text, &mut short), Err(DecodeError::NoSpace));
    let tail = encode(&bytes(30, 4));
    let mut short = [0u8; 29];
    assert_eq!(tail_guarded(&tail, &mut short), Err(DecodeError::NoSpace));
    let panicked = std::panic::catch_unwind(move || {
        let mut short = [0u8; 29];
        let _ = tail_slice(&tail, &mut short);
    });
    assert!(panicked.is_err(), "the slice store must panic on a short destination");
}
