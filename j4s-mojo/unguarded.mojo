"""Java4Shell's tail arithmetic in Mojo, without the length check, on the `A=`
shape: once with the raw masked store and once through a bounds-checked span."""

from std.sys import argv
from std.sys.intrinsics import masked_store

comptime U8x64 = SIMD[DType.uint8, 64]


def make_iota() -> U8x64:
    var p = U8x64(0)
    for i in range(64):
        p[i] = UInt8(i)
    return p


comptime IOTA = make_iota()


def output_size(src: Span[UInt8, _]) -> Int:
    var n = len(src)
    var count = n // 4 * 3
    if src[n - 1] == 61:
        count -= 1  # 0 becomes -1: Int is signed, and nothing traps
    return count


def store_raw(dst: MutSpan[UInt8, _], decoded: U8x64, count: Int):
    # Like bzhi, the mask reads the low eight bits of the size: -1 is 255, all lanes on.
    var mask = IOTA.lt(U8x64(UInt8(count & 0xFF)))
    masked_store[size=64](decoded, dst.unsafe_ptr(), mask)  # 64 bytes, no bounds


def store_checked(dst: MutSpan[UInt8, _], decoded: U8x64, count: Int):
    var scratch = Array[UInt8, 64](fill=0)
    scratch.unsafe_ptr().unsafe_store(0, decoded)
    dst[0:count].copy_from(Span(scratch)[0:count])  # a wrong `count` aborts here


def main():
    var src: List[UInt8] = [65, 61]  # "A="
    # One 128-byte allocation. The decoder was promised only the first 16 bytes of it.
    var arena = List[UInt8](length=128, fill=0)
    var promised = Span(arena)[0:16]
    var count = output_size(Span(src))
    print("output size:", count)
    if len(argv()) > 1 and argv()[1] == "raw":
        store_raw(promised, U8x64(0x41), count)
    else:
        store_checked(promised, U8x64(0x41), count)
    var written = 0
    for i in range(128):
        if arena[i] == 0x41:
            written += 1
    print("destination: 16 bytes; bytes written:", written, "; past the end:", written - 16)
