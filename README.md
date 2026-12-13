# 400 Bad Request, Memory Safety All the Way Down

Code behind the article
[400 Bad Request, Memory Safety All the Way Down](https://www.sympatheticengineering.com/Library/03-Resources/400-Bad-Request,-Memory-Safety-All-the-Way-Down).
It looks at Java4Shell (CVE-2026-114938), an out-of-bounds write in the
AVX-512 Base64 decoder that HotSpot generates for itself, and asks what
changes when the fast path is written in a memory-safe way.

None of this is HotSpot's code or a port of it. It contains no exploit and no
trigger for a real JVM.

## What's here

| Folder | What it is | Needs |
| --- | --- | --- |
| `tail/` | A small model of the decoder's tail arithmetic in safe Rust, with the two test suites the article runs a mutation tool against, a third (`malformed.rs`) that holds the fast tail to the careful path, and a property test (`agree.rs`, [proptastic](https://docs.proptastic.io) 1.2) that draws Base64 a strict decoder must refuse and checks both tails answer as the careful path does. | Any machine with Rust. |
| `j4s-bench/` | A real AVX-512 VBMI Base64 decoder in Rust, in several versions that differ only in how decoded bytes are stored. Tests, a Criterion benchmark and a hand-written timing loop. | x86-64 with AVX-512 VBMI and BMI2. |
| `j4s-mojo/` | The same kernel in Mojo: with x86 intrinsics (`j4s.mojo`), without them (`j4s_portable.mojo`), and the unguarded arithmetic on Java4Shell's input shape (`unguarded.mojo`). | Same hardware, Mojo 1.2. |

## Running it

The model crate:

```sh
cd tail
cargo test
cargo run --example unguarded -- "A="            # debug: panics at the subtraction
cargo run --release --example unguarded -- "A="  # release: panics at the bounds-checked store
```

Both panics are the point of the example.

The benchmark crate (it refuses to build without AVX-512 VBMI):

```sh
cd j4s-bench
cargo test --release
cargo run --release --example like_for_like   # the raw store writes past its destination
cargo bench --bench store                      # Criterion
cargo run --release --example handroll         # the plain timing loop
cargo +nightly run --release --features nightly --example store_select
```

`run-all.sh` and `run-repeat.sh` are the pinned runs used for the article.

The Mojo kernels:

```sh
cd j4s-mojo
python3 -m venv .venv && . .venv/bin/activate && pip install mojo
mojo build j4s.mojo -o j4s && ./j4s          # tests
./j4s bench                                  # timings
mojo build unguarded.mojo -o unguarded
./unguarded raw                              # writes past the destination
./unguarded                                  # aborts at the bounds check
```

## Results

Measured on a Ryzen 9 9950X3D under WSL2, with Rust 1.99.1 and Mojo 1.2.0, in
November 2026. The article has the tables. In short:

- A bounds check on the store costs one compare and one branch.
- In Rust, storing every block through a bounds-checked slice costs about 2%
  on a 64 KB decode.
- A hand-written length check placed in the block loop costs more than that.
- In Mojo, raw and hand-guarded stores match Rust. The bounds-checked span
  copy is about four times slower on large inputs with default settings.
