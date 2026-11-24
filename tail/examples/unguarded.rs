// The fast tail without the guard. As in HotSpot, the tail starts after the
// blocks already decoded, and the second '=' check reads the byte before it.
fn main() {
    let arg = std::env::args().nth(1).unwrap();
    let buf = arg.as_bytes();
    let start = buf.len() / 64 * 64; // blocks of 64 already decoded
    let len = buf.len() - start; // 1 to 63 left
    let mut out = len / 4 * 3;
    if buf[start + len - 1] == b'=' {
        out -= 1;
        if buf[start + len - 2] == b'=' {
            out -= 1;
        }
    }
    let decoded = [0u8; 64];
    let mut dst = vec![0u8; 64];
    dst[..out].copy_from_slice(&decoded[..out]);
    println!("stored {out} bytes");
}
