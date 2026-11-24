"""A Base64 decoder in Mojo with no x86 intrinsics: the lookup, merge and pack
are written with ordinary SIMD operations and the compiler picks the instructions.
Otherwise identical to `j4s.mojo`, to measure what the store costs
when it goes through a bounds-checked span and not a raw masked store.

The same kernel as the Rust `j4s-bench` crate: every variant shares the load,
the lookup, the error check and the packing, and differs only in the store.
Not HotSpot's code. The tail is the last 1 to 64 characters, and the unused
bits of a padded group are not checked.

Return values: the number of bytes decoded, INVALID or NO_SPACE.
"""

from std.benchmark import black_box, keep
from std.memory import bitcast
from std.sys import argv
from std.sys.intrinsics import masked_load, masked_store
from std.time import perf_counter_ns

comptime U8x64 = SIMD[DType.uint8, 64]
comptime Mask64 = SIMD[DType.bool, 64]

comptime INVALID = -1
comptime NO_SPACE = -2

# Store variants.
comptime RAW = 0  # raw masked stores, nothing checked: HotSpot's shape
comptime GUARDED = 1  # raw stores behind explicit length checks
comptime SLICE = 2  # scratch buffer, then a bounds-checked span copy
comptime RAW_BLOCKS_SLICE_TAIL = 3  # raw blocks, span copy for the tail only


def value_of(ch: Int) -> Int:
    if ch >= 65 and ch <= 90:
        return ch - 65
    if ch >= 97 and ch <= 122:
        return ch - 97 + 26
    if ch >= 48 and ch <= 57:
        return ch - 48 + 52
    if ch == 43:
        return 62
    if ch == 47:
        return 63
    return 0x80


def make_lut(half: Int) -> U8x64:
    """Character to 6-bit value; 0x80 marks a character that isn't Base64."""
    var t = U8x64(0x80)
    for c in range(64):
        t[c] = UInt8(value_of(c + half * 64))
    return t


def make_pack() -> U8x64:
    """Picks the 3 decoded bytes out of each 32-bit lane, in order."""
    var p = U8x64(0)
    for i in range(16):
        p[3 * i] = UInt8(4 * i + 2)
        p[3 * i + 1] = UInt8(4 * i + 1)
        p[3 * i + 2] = UInt8(4 * i)
    return p


def make_iota() -> U8x64:
    var p = U8x64(0)
    for i in range(64):
        p[i] = UInt8(i)
    return p


comptime IOTA = make_iota()


@inline(.always)
def first(n: Int) -> Mask64:
    """A mask with the first `n` lanes on. Like `bzhi`, it reads only the low
    eight bits of `n`: -1 reads as 255, and anything from 64 up means all 64."""
    return IOTA.lt(U8x64(UInt8(n & 0xFF)))


@inline(.always)
def values_of(input: U8x64) -> U8x64:
    """Character to 6-bit value by range, with plain compares and selects.
    Anything that isn't Base64 comes out as 0x80."""
    var upper = input.ge(U8x64(65)) & input.le(U8x64(90))  # A-Z -> 0..25
    var lower = input.ge(U8x64(97)) & input.le(U8x64(122))  # a-z -> 26..51
    var digit = input.ge(U8x64(48)) & input.le(U8x64(57))  # 0-9 -> 52..61
    var v = U8x64(0x80)
    v = upper.select(input - U8x64(65), v)
    v = lower.select(input - U8x64(71), v)
    v = digit.select(input + U8x64(4), v)
    v = input.eq(U8x64(43)).select(U8x64(62), v)  # +
    v = input.eq(U8x64(47)).select(U8x64(63), v)  # /
    return v


@inline(.always)
def any_invalid(values: U8x64, input: U8x64) -> Bool:
    return bitcast[DType.int8, 64](values | input).lt(SIMD[DType.int8, 64](0)).reduce_or()


@inline(.always)
def pack(values: U8x64) -> U8x64:
    """64 six-bit values in, 48 decoded bytes out (in the low 48 lanes).
    Shifts and ors on 32-bit lanes, then a compile-time shuffle."""
    var x = bitcast[DType.uint32, 16](values)  # lane = v0 | v1<<8 | v2<<16 | v3<<24
    var m = SIMD[DType.uint32, 16](0x3F)
    var quads = (
        ((x & m) << 18) | (((x >> 8) & m) << 12) | (((x >> 16) & m) << 6) | (x >> 24)
    )
    # Bytes 2, 1, 0 of each lane, in order; the last 16 lanes are unused.
    return bitcast[DType.uint8, 64](quads).shuffle[
        2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12,
        18, 17, 16, 22, 21, 20, 26, 25, 24, 30, 29, 28,
        34, 33, 32, 38, 37, 36, 42, 41, 40, 46, 45, 44,
        50, 49, 48, 54, 53, 52, 58, 57, 56, 62, 61, 60,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ]()


def decode_careful(src: Span[UInt8, _], dst: MutSpan[UInt8, _], w0: Int) -> Int:
    """The careful way, one character at a time, every write bounds-checked.
    The fast tail falls back to this, as HotSpot's fix falls back to Java."""
    var n = len(src)
    var body = n
    for i in range(n):
        if src[i] == 61:
            body = i
            break
    var pads = n - body
    for i in range(body, n):
        if src[i] != 61:
            return INVALID
    if pads > 2 or (pads > 0 and n % 4 != 0):
        return INVALID
    var w = w0
    var bits = 0
    var k = 0
    for i in range(body):
        var v = value_of(Int(src[i]))
        if v == 0x80:
            return INVALID
        bits = (bits << 6) | v
        k += 1
        if k == 4:
            dst[w] = UInt8((bits >> 16) & 0xFF)
            dst[w + 1] = UInt8((bits >> 8) & 0xFF)
            dst[w + 2] = UInt8(bits & 0xFF)
            w += 3
            k = 0
            bits = 0
    if k == 2:
        dst[w] = UInt8((bits >> 4) & 0xFF)
        w += 1
    elif k == 3:
        dst[w] = UInt8((bits >> 10) & 0xFF)
        dst[w + 1] = UInt8((bits >> 2) & 0xFF)
        w += 2
    elif k == 1:
        return INVALID
    return w


@inline(.always)
def store_tail_raw(dst: MutSpan[UInt8, _], w: Int, packed: U8x64, count: Int):
    """The store HotSpot's stub makes: a mask built from the size, no bounds."""
    masked_store[size=64](packed, dst.unsafe_ptr().unsafe_offset(w), first(count))


@inline(.always)
def store_tail_slice(dst: MutSpan[UInt8, _], w: Int, packed: U8x64, count: Int):
    """Through a bounds-checked span: a wrong `count` aborts here."""
    var scratch = Array[UInt8, 64](fill=0)
    scratch.unsafe_ptr().unsafe_store(0, packed)
    dst[w : w + count].copy_from(Span(scratch)[0:count])


@inline(.always)
def store_block[variant: Int](
    dst: MutSpan[UInt8, _], w: Int, packed: U8x64, more: Bool
) -> Bool:
    """Store the 48 bytes of a full block. `more`: another full block follows."""
    comptime if variant == SLICE:
        var scratch = Array[UInt8, 64](fill=0)
        scratch.unsafe_ptr().unsafe_store(0, packed)
        dst[w : w + 48].copy_from(Span(scratch)[0:48])
        return True
    else:
        comptime if variant == GUARDED:
            # The full 64-byte store needs a following block and the room; else exactly 48.
            if more and len(dst) - w >= 64:
                dst.unsafe_ptr().unsafe_store(w, packed)
                return True
            if len(dst) - w < 48:
                return False
            masked_store[size=64](packed, dst.unsafe_ptr().unsafe_offset(w), first(48))
            return True
        else:
            # A plain 64-byte store while another block follows to cover the
            # spare 16 bytes; exactly 48 through a mask for the last block.
            if more:
                dst.unsafe_ptr().unsafe_store(w, packed)
            else:
                masked_store[size=64](packed, dst.unsafe_ptr().unsafe_offset(w), first(48))
            return True


@inline(.always)
def tail_with[variant: Int](src: Span[UInt8, _], dst: MutSpan[UInt8, _], w: Int) -> Int:
    """The last 1 to 64 characters."""
    var n = len(src)
    # The check HotSpot's fix added, plus ragged lengths: these go the careful way.
    if n < 4 or n % 4 != 0:
        return decode_careful(src, dst, w)
    var count = n // 4 * 3
    var chars = n
    if src[n - 1] == 61:
        count -= 1
        chars -= 1
        if src[n - 2] == 61:
            count -= 1
            chars -= 1
    # Lanes past the input, and the padding, read as 'A' (value 0).
    var input = masked_load[size=64](src.unsafe_ptr(), first(chars), U8x64(65))
    var values = values_of(input)
    if any_invalid(values, input):
        return INVALID
    var packed = pack(values)
    comptime if variant == RAW:
        store_tail_raw(dst, w, packed, count)
    elif variant == GUARDED:
        if count > len(dst) - w:
            return NO_SPACE
        store_tail_raw(dst, w, packed, count)
    else:
        store_tail_slice(dst, w, packed, count)
    return w + count


@inline(.always)
def decode_with[variant: Int](src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    var n = len(src)
    if n == 0:
        return 0
    var blocks = (n - 1) // 64
    var sp = src.unsafe_ptr()
    var w = 0
    for i in range(blocks):
        var input = sp.unsafe_load[width=64](i * 64)
        var values = values_of(input)
        if any_invalid(values, input):
            return INVALID
        if not store_block[variant](dst, w, pack(values), i + 1 < blocks):
            return NO_SPACE
        w += 48
    return tail_with[variant](src[blocks * 64 : n], dst, w)


# Out-of-line entry points, one per variant, so each call is one real call.


@inline(.never)
def tail_raw(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return tail_with[RAW](src, dst, 0)


@inline(.never)
def tail_guarded(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return tail_with[GUARDED](src, dst, 0)


@inline(.never)
def tail_slice(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return tail_with[SLICE](src, dst, 0)


@inline(.never)
def decode_raw(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return decode_with[RAW](src, dst)


@inline(.never)
def decode_guarded(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return decode_with[GUARDED](src, dst)


@inline(.never)
def decode_slice(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return decode_with[SLICE](src, dst)


@inline(.never)
def decode_raw_blocks_slice_tail(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return decode_with[RAW_BLOCKS_SLICE_TAIL](src, dst)


@inline(.never)
def decode_scalar(src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    return decode_careful(src, dst, 0)


@inline(.always)
def call[which: Int](src: Span[UInt8, _], dst: MutSpan[UInt8, _]) -> Int:
    """0-2: tails (raw, guarded, slice). 10-14: whole decodes."""
    comptime if which == 0:
        return tail_raw(src, dst)
    elif which == 1:
        return tail_guarded(src, dst)
    elif which == 2:
        return tail_slice(src, dst)
    elif which == 10:
        return decode_raw(src, dst)
    elif which == 11:
        return decode_guarded(src, dst)
    elif which == 12:
        return decode_slice(src, dst)
    elif which == 13:
        return decode_raw_blocks_slice_tail(src, dst)
    else:
        return decode_scalar(src, dst)


# Inputs: the same generator and encoder as the Rust crate.


def random_bytes(n: Int, seed: Int) -> List[UInt8]:
    var x = UInt64(seed) | 1
    var out = List[UInt8](capacity=n)
    for _ in range(n):
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        out.append(UInt8((x >> 24) & 0xFF))
    return out^


def alphabet(v: Int) -> UInt8:
    if v < 26:
        return UInt8(65 + v)
    if v < 52:
        return UInt8(97 + v - 26)
    if v < 62:
        return UInt8(48 + v - 52)
    if v == 62:
        return UInt8(43)
    return UInt8(47)


def encode(bytes: List[UInt8]) -> List[UInt8]:
    var out = List[UInt8]()
    var n = len(bytes)
    var i = 0
    while i < n:
        var left = n - i
        var b0 = Int(bytes[i])
        var b1 = Int(bytes[i + 1]) if left > 1 else 0
        var b2 = Int(bytes[i + 2]) if left > 2 else 0
        var v = (b0 << 16) | (b1 << 8) | b2
        out.append(alphabet((v >> 18) & 63))
        out.append(alphabet((v >> 12) & 63))
        out.append(alphabet((v >> 6) & 63) if left > 1 else UInt8(61))
        out.append(alphabet(v & 63) if left > 2 else UInt8(61))
        i += 3
    return out^


# Tests.


def check(ok: Bool, what: String, mut fails: Int):
    if not ok:
        fails += 1
        print("FAIL:", what)


def test_round_trip[which: Int](name: String, mut fails: Int):
    for n in range(401):
        var plain = random_bytes(n, n + 7)
        var text = encode(plain)
        # In an arena with canaries: nothing past the decoded bytes may change.
        var arena = List[UInt8](length=n + 128, fill=0xAA)
        var got = call[which](Span(text), Span(arena))
        var same = got == n
        for i in range(n):
            if arena[i] != plain[i]:
                same = False
        for i in range(n, n + 128):
            if arena[i] != 0xAA:
                same = False
        check(same, name + " length " + String(n), fails)


def test_tails[which: Int](name: String, mut fails: Int):
    for n in range(1, 49):
        var plain = random_bytes(n, n + 99)
        var text = encode(plain)
        var arena = List[UInt8](length=128, fill=0xAA)
        var got = call[which](Span(text), Span(arena))
        var same = got == n
        for i in range(n):
            if arena[i] != plain[i]:
                same = False
        for i in range(n, 128):
            if arena[i] != 0xAA:
                same = False
        check(same, name + " tail " + String(n), fails)
    # A padded tail shorter than a block is rejected, and nothing is written.
    for n in range(1, 4):
        var s = List[UInt8]()
        for _ in range(n - 1):
            s.append(65)
        s.append(61)
        var dst = List[UInt8](length=64, fill=0)
        var got = call[which](Span(s), Span(dst))
        var clean = got == INVALID
        for i in range(64):
            if dst[i] != 0:
                clean = False
        check(clean, name + " short padded tail " + String(n), fails)


def test_bad_character[which: Int](name: String, mut fails: Int):
    var in_block = encode(random_bytes(300, 1))
    in_block[10] = 42
    var in_tail = encode(random_bytes(300, 2))
    in_tail[len(in_tail) - 2] = 42
    var dst = List[UInt8](length=400, fill=0)
    check(call[which](Span(in_block), Span(dst)) == INVALID, name + " bad block", fails)
    check(call[which](Span(in_tail), Span(dst)) == INVALID, name + " bad tail", fails)


def run_tests() -> Int:
    var fails = 0
    test_round_trip[10]("raw", fails)
    test_round_trip[11]("guarded", fails)
    test_round_trip[12]("slice", fails)
    test_round_trip[13]("raw_blocks_slice_tail", fails)
    test_round_trip[14]("careful", fails)
    test_tails[0]("raw", fails)
    test_tails[1]("guarded", fails)
    test_tails[2]("slice", fails)
    test_bad_character[10]("raw", fails)
    test_bad_character[11]("guarded", fails)
    test_bad_character[12]("slice", fails)
    test_bad_character[13]("raw_blocks_slice_tail", fails)
    test_bad_character[14]("careful", fails)
    # Checked stores refuse a short destination.
    var text = encode(random_bytes(300, 3))
    var short = List[UInt8](length=299, fill=0)
    check(decode_guarded(Span(text), Span(short)) == NO_SPACE, "guarded short decode", fails)
    var tail = encode(random_bytes(30, 4))
    var short_tail = List[UInt8](length=29, fill=0)
    check(tail_guarded(Span(tail), Span(short_tail)) == NO_SPACE, "guarded short tail", fails)
    return fails


# Timing: batches of calls, median and best batch, in nanoseconds per call.


def report(name: String, mut samples: List[Float64], per: Int):
    # Insertion sort; there are only a few hundred samples.
    for i in range(1, len(samples)):
        var j = i
        while j > 0 and samples[j - 1] > samples[j]:
            var t = samples[j]
            samples[j] = samples[j - 1]
            samples[j - 1] = t
            j -= 1
    var median = samples[len(samples) // 2] / Float64(per)
    var best = samples[0] / Float64(per)
    print(name, "median", median, "min", best)


def bench[which: Int](name: String, text: List[UInt8], dst_len: Int):
    var dst = List[UInt8](length=dst_len, fill=0)
    var src_span = Span(text)
    var dst_span = Span(dst)
    # Size the batch to about a millisecond.
    var iters = 64
    while True:
        var t0 = perf_counter_ns()
        for _ in range(iters):
            var r = call[which](black_box(src_span), black_box(dst_span))
            keep(r)
        if perf_counter_ns() - t0 > 500_000 or iters > 100_000_000:
            break
        iters *= 2
    var samples = List[Float64]()
    for s in range(350):
        var t0 = perf_counter_ns()
        for _ in range(iters):
            var r = call[which](black_box(src_span), black_box(dst_span))
            keep(r)
        var t1 = perf_counter_ns()
        if s >= 50:
            samples.append(Float64(t1 - t0) / Float64(iters))
    report(name, samples, 1)


def bench_mixed[which: Int](name: String, texts: List[List[UInt8]]):
    var dst = List[UInt8](length=64, fill=0)
    var dst_span = Span(dst)
    var samples = List[Float64]()
    for s in range(350):
        var t0 = perf_counter_ns()
        for _ in range(2000):
            var total = 0
            for i in range(len(texts)):
                var src_span = Span(texts[i])
                total += call[which](black_box(src_span), black_box(dst_span))
            keep(total)
        var t1 = perf_counter_ns()
        if s >= 50:
            samples.append(Float64(t1 - t0) / 2000.0)
    report(name, samples, 1)


def run_benches():
    # One tail, one length, repeated.
    for n in [1, 3, 15, 30, 32, 33, 44, 45]:
        var text = encode(random_bytes(n, n))
        var label = String(len(text)) + "ch_" + String(n) + "B"
        bench[0]("tail/raw/" + label, text, 64)
        bench[1]("tail/guarded/" + label, text, 64)
        bench[2]("tail/slice/" + label, text, 64)
    # 256 tails of shuffled lengths and paddings.
    var sizes = random_bytes(256, 42)
    var texts = List[List[UInt8]]()
    for i in range(256):
        texts.append(encode(random_bytes(1 + Int(sizes[i]) % 45, i)))
    bench_mixed[0]("tail_mixed/raw", texts)
    bench_mixed[1]("tail_mixed/guarded", texts)
    bench_mixed[2]("tail_mixed/slice", texts)
    # Whole decodes: full blocks then one tail.
    for n in [24, 66, 1002, 65535]:
        var text = encode(random_bytes(n, n))
        var label = String(n) + "B"
        bench[10]("decode/raw/" + label, text, n + 64)
        bench[13]("decode/raw_blocks_slice_tail/" + label, text, n + 64)
        bench[11]("decode/guarded/" + label, text, n + 64)
        bench[12]("decode/slice/" + label, text, n + 64)
        bench[14]("decode/careful_scalar/" + label, text, n + 64)


def main():
    var fails = run_tests()
    if fails > 0:
        print("tests failed:", fails)
        return
    print("tests ok")
    if len(argv()) > 1 and argv()[1] == "bench":
        run_benches()
