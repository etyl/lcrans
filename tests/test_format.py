import math
import zlib

import numpy as np
import pytest

from lcrans import cpu, default_lanes
from lcrans.format import (
    LOG2_LUT,
    LOWER,
    MAX_LANES,
    _pack,
    as_buffer,
    cost_fp,
    get_varint,
    head_bytes,
    put_varint,
    read_stream,
    write_stream,
)


@pytest.mark.parametrize(
    "n, est_bits, lanes",
    [
        (0, None, 0),
        (-5, None, 0),
        (1, None, 1),
        (100, None, 1),
        (1 << 14, None, 1),
        (31 << 14, None, 31),
        (32 << 14, None, 32),
        ((47 << 14) + 5, None, 32),  # 47 -> nearest multiple of 32
        (48 << 14, None, 64),
        (100 << 14, None, 96),
        (70000 << 14, None, 65536),  # policy cap
        (1 << 20, 66560 * 10, 10),  # payload cap
        (1 << 20, 66560 * 10 - 1, 9),
        (1 << 20, 0, 1),
        (1 << 20, 1 << 40, 64),
        (40, 1 << 40, 1),
    ],
)
def test_default_lanes_table(n, est_bits, lanes):
    assert default_lanes(n, est_bits) == lanes


def test_log2_lut_matches_definition():
    assert LOG2_LUT.dtype == np.int64 and LOG2_LUT.shape == (256,)
    for m in range(256):
        exact = math.log2(1 + m / 256) * 65536
        assert LOG2_LUT[m] == round(exact)
        assert abs(exact - math.floor(exact) - 0.5) > 1e-6  # rounding is not platform-sensitive


def _cost_ref(f: int, p: int) -> int:
    e = f.bit_length() - 1
    m = ((f << 8) >> e) & 255
    return (p << 16) - ((e << 16) + int(LOG2_LUT[m]))


@pytest.mark.parametrize("p", [1, 8, 24, 30])
def test_cost_fp_matches_python_reference(p):
    rng = np.random.default_rng(p)
    f = np.unique(np.r_[1, 2, 3, (1 << p), (1 << p) - 1, rng.integers(1, (1 << p) + 1, 500)])
    f = f[f <= 1 << p]
    assert cost_fp(f, p).tolist() == [_cost_ref(int(v), p) for v in f]
    # within a LUT step of the true cost
    assert np.all(np.abs(cost_fp(f, p) / 65536 + np.log2(f / 2.0**p)) < 0.006)


def _leb128(v: int) -> bytes:
    """Shortest unsigned LEB128, by the definition."""
    out = bytearray()
    while v >= 0x80:
        out.append(v & 0x7F | 0x80)
        v >>= 7
    return bytes(out + bytes([v]))


def _get(data: bytes, pos: int = 0):
    return tuple(int(v) for v in get_varint(np.frombuffer(data, np.uint8), pos))


@pytest.mark.parametrize("v", [0, 1, 127, 128, 300, 2**32, 2**56 - 1, 2**56, 2**63 - 1])
def test_varint_round_trip(v):
    """The numba writer and reader every stream path uses."""
    out = np.full(12, 0xAA, np.uint8)
    end = put_varint(out, 1, v)
    data = out[1:end].tobytes()
    assert data == _leb128(v) and len(data) <= 9
    assert _get(b"x" + data + b"\x05", 1) == (v, 1 + len(data))


def test_varint_rejects_overlong_overflow_and_truncation():
    """One byte form per value: no trailing zero group, at most 9 bytes."""
    for v in (0, 1, 127, 2**56 - 1):  # the same value padded with zero groups
        ext = bytearray(_leb128(v))
        while len(ext) < 9:
            ext[-1] |= 0x80
            ext.append(0)
            assert _get(bytes(ext))[0] == -2, ext.hex()
    assert _get(b"\xff" * 8 + b"\x7f") == (2**63 - 1, 9)
    assert _get(b"\x80" * 9 + b"\x01")[0] == -2  # 2**63: a 10th byte
    assert _get(b"\xff" * 12)[0] == -2
    for data in (b"", b"\x80", b"\x80\x80", b"\xff" * 8):
        assert _get(data)[0] == -1, data


# ---------------------------------------------------------------- stream format
_varint = _leb128


def _le(v, k: int) -> bytes:
    return (int(v) & ((1 << (8 * k)) - 1)).to_bytes(k, "little")


def _esc_code(e: int, k: int) -> str:
    """FORMAT.md escape code of offset ``e`` (``d`` past the row edge, side), stream order."""
    side, d = (1, e) if e >= 0 else (0, -1 - e)
    u = d + (1 << k)
    return "0" * (u.bit_length() - k - 1) + format(u, "b") + str(side)


def _ref_escapes(escapes, k=None) -> bytes:
    """The order byte ``k`` (by default the smallest best) and the padded payload."""
    t = [int(e) for e in escapes]
    if k is None:
        k = min(range(33), key=lambda j: (sum(len(_esc_code(e, j)) for e in t), j))
    return _blob(k, "".join(_esc_code(e, k) for e in t))


def _blob(k: int, bits: str) -> bytes:
    """Order byte ``k``, then the bit string ``bits`` (stream order) padded with zeros."""
    bits += "0" * (-len(bits) % 8)
    return bytes([k]) + bytes(int(bits[i : i + 8][::-1], 2) for i in range(0, len(bits), 8))


def _ref_stream(heads, block_words, escapes, words) -> bytes:
    """The README layout, written out by hand (``heads`` sets the lanes)."""
    heads = [int(x) for x in heads]
    N, E = len(heads), len(escapes)
    k = [max(5, -(-x.bit_length() // 8)) for x in heads]
    out = _varint((k[0] + 4 * len(words)) << 2 | (E > 0) if N == 1 else (N - 2) << 2 | 2 | (E > 0))
    blob = _ref_escapes(escapes) if E else b""
    if E:
        out += _varint(E - 1) + blob[:1]
    if N > 1:
        out += b"".join(_varint(int(w)) for w in block_words)
        codes = k + [5] * (-N % 4)
        out += bytes(sum((codes[i + j] - 5) << (2 * j) for j in range(4)) for i in range(0, N, 4))
    out += blob[1:]
    out += b"".join(_le(x, kj) for x, kj in zip(heads, k))
    return out + b"".join(_le(w, 4) for w in words)


def _parse(data: bytes, offset: int = 0) -> str:
    """'ok' / 'error' from `read_stream`, checked against the numba one-lane
    parser, which must accept, decline (another stream) or reject alike."""
    try:
        r = read_stream(as_buffer(data), offset)
        got = "ok"
    except ValueError:
        got = "error"
    _, status = cpu.DecodeOne.open(np.frombuffer(data, np.uint8), offset)
    if got == "error":
        assert status == -1 or (status == 0 and data[offset] & 2)  # a multi-lane header
    else:
        assert status == (1 if r[0] == 1 else 0)
    return got


def _random_heads(rng, n):
    """Final states of every byte length 5 to 8, spread over each range."""
    k = rng.integers(5, 9, n)
    lo = (np.int64(1) << (8 * (k - 1))).astype(np.uint64)
    span = lo.astype(np.float64) * 255
    return lo + (rng.random(n) * span).astype(np.uint64)


def _random_escapes(rng, E):
    """Escape offsets over their whole range ``[-2**32, 2**32)``, extremes included, mostly small."""
    e = rng.integers(-(2**32), 2**32, E) >> rng.integers(0, 33, E)
    e[: min(E, 2)] = [-(2**32), 2**32 - 1][: min(E, 2)]
    return e


@pytest.mark.parametrize("threaded", [False, True])
def test_threaded_pack_escapes_matches(monkeypatch, threaded):
    """`cpu.pack_escapes` past ``cpu._PACK_PAR`` offsets (lowered here) codes chunks of
    ``C`` offsets in their own regions and merges the bytes they share: the blob and ``x0``
    of `format.pack_escapes`, the FORMAT.md layout, at every chunk size (one offset per
    chunk, chunks ending inside a byte and on byte boundaries: 2-bit codes, 4 per chunk)."""
    from lcrans.format import pack_escapes

    rng = np.random.default_rng(5)
    monkeypatch.setattr(cpu, "_PACK_PAR", 1)
    cases = [(_random_escapes(rng, 300), C) for C in (1, 3, 7, 64, 299, 300, 1000)]
    cases += [(np.zeros(101, np.int64), 4), (np.full(50, -1, np.int64), 4), (rng.integers(-40, 40, 999), 13)]
    for t, C in cases:
        monkeypatch.setattr(cpu, "_PACK_CHUNK", C)
        want = pack_escapes(t)
        assert bytes(want[0]) == _ref_escapes(t)
        kernel = cpu._pack_chunks_par if threaded else cpu._pack_chunks_ser
        assert np.array_equal(kernel(t, C), want[0])
        got = cpu.pack_escapes(t)
        assert np.array_equal(got[0], want[0]) and got[1] == want[1]
    with pytest.raises(ValueError, match="escape offsets"):
        cpu.pack_escapes(np.array([5, 2**32, 0], np.int64))
    assert not cpu._pack_chunks_ser(np.array([0, -(2**32) - 1], np.int64), 1).size


def _check_round_trip(N, bw, esc, words, heads):
    data = write_stream(N, bw, esc, words, heads)
    assert data == _ref_stream(heads, bw, esc, words)
    framed = b"ab" + data + b"\x07tail"
    lanes, bw2, esc2, w2, h2, end, x0 = read_stream(as_buffer(framed), 2)
    assert (lanes, end) == (N, 2 + len(data))
    assert x0 == LOWER + (zlib.crc32(_ref_escapes(esc)) if len(esc) else 0)
    assert bw2.tolist() == [int(w) for w in bw] and esc2.tolist() == [int(v) for v in esc]
    assert w2.tolist() == [int(w) for w in words] and h2.tolist() == [int(h) for h in heads]
    assert (bw2.dtype, esc2.dtype, w2.dtype, h2.dtype) == (np.int64, np.int64, np.uint32, np.uint64)
    assert _parse(framed, 2) == "ok"
    for k in range(len(data)):  # every proper prefix is truncated
        assert _parse(data[:k]) == "error", k
    return data


def test_head_bytes():
    x = np.array([1 << 32, (1 << 40) - 1, 1 << 40, (1 << 48) - 1, 1 << 48, (1 << 56) - 1, 1 << 56, 2**64 - 1], np.uint64)
    assert head_bytes(x).tolist() == [5, 5, 6, 6, 7, 7, 8, 8]


def test_empty_stream():
    assert write_stream(0, None, None, None, None) == b"\x00"
    lanes, bw, esc, words, heads, end, x0 = read_stream(as_buffer(b"x\x00y"), 1)
    assert (lanes, end, bw.size, esc.size, words.size, heads.size, x0) == (0, 2, 0, 0, 0, 0, LOWER)
    assert _parse(b"\x00") == "ok"


@pytest.mark.parametrize("E", [0, 1, 2, 128, 129])  # E - 1 = 127 / 128: varint of 1 / 2 bytes
@pytest.mark.parametrize("m, x", [(0, 1 << 32), (0, 2**64 - 1), (1, 5 << 40), (6, 3 << 48), (6, 1 << 56), (40, 1 << 33)])
def test_single_lane_layout(E, m, x):
    """B = k + 4m bytes; h = B << 2 | has_escapes takes one byte up to B = 31."""
    rng = np.random.default_rng(E * 100 + m)
    esc = _random_escapes(rng, E)
    words = rng.integers(0, 2**32, m, dtype=np.uint64).astype(np.uint32)
    data = _check_round_trip(1, [m], esc, words, [x])
    B = int(head_bytes(np.array([x], np.uint64))[0]) + 4 * m
    assert len(_varint(B << 2 | (E > 0))) == (1 if B < 32 else 2)
    esc_bytes = len(_varint(E - 1)) + len(_ref_escapes(esc)) if E else 0
    assert len(data) == len(_varint(B << 2)) + esc_bytes + B


@pytest.mark.parametrize("N", [2, 3, 4, 5, 32, 33, 34, 35, 100])  # N - 2 = 31 / 32: varint of 1 / 2 bytes
@pytest.mark.parametrize("E", [0, 1, 129])
def test_multi_lane_layout(N, E):
    rng = np.random.default_rng(N * 10 + E)
    bw = rng.integers(0, 6, -(-N // 32))
    if N == 3:
        bw[0] = 0  # a block without renormalization words
    words = rng.integers(0, 2**32, int(bw.sum()), dtype=np.uint64).astype(np.uint32)
    esc = _random_escapes(rng, E)
    heads = _random_heads(rng, N)
    heads[0], heads[-1] = 1 << 32, 2**64 - 1
    data = _check_round_trip(N, bw, esc, words, heads)
    assert data[0] & 3 == 2 | (E > 0)
    assert len(_varint((N - 2) << 2 | 3)) == (1 if N - 2 < 32 else 2)


def test_max_lanes():
    N = MAX_LANES
    rng = np.random.default_rng(0)
    heads = _random_heads(rng, N)
    bw = rng.integers(0, 3, N // 32)
    words = np.arange(bw.sum(), dtype=np.uint32)
    data = write_stream(N, bw, [], words, heads)
    lanes, bw2, _, w2, h2, end, _ = read_stream(as_buffer(data))
    assert (lanes, end) == (N, len(data))
    assert np.array_equal(h2, heads) and np.array_equal(bw2, bw) and np.array_equal(w2, words)
    over = _varint((N + 1 - 2) << 2 | 2) + data[len(_varint((N - 2) << 2 | 2)) :]
    assert _parse(over) == "error"


def _single(B, E=0, head=b"\x00\x00\x00\x00\x01", rest=b"", blob=None):
    """A one-lane stream: header, ``E`` escapes (``blob``: their order byte and payload),
    then ``head + rest`` as its B bytes."""
    if blob is None:
        blob = _ref_escapes(range(-(E // 2), E - E // 2)) if E else b""
    out = _varint(B << 2 | (E > 0)) + (_varint(E - 1) if E else b"") + blob
    return out + head + rest


def test_malformed_headers_rejected():
    ok = _single(5)
    assert _parse(ok) == "ok" and read_stream(as_buffer(ok))[4].tolist() == [1 << 32]
    assert _parse(_single(9, E=1, rest=b"\x01\x02\x03\x04")) == "ok"
    bad = [
        *(_varint(B << 2 | e) + bytes(16) for B in range(5) for e in (0, 1) if B or e),  # B < 5
        _single(6, head=b"\x00\x00\x00\x00\x01\x00"),  # non-canonical: 5 bytes' worth in 6
        _single(5, head=b"\xff\xff\xff\xff\x00"),  # a state below 2**32
        _single(9, rest=b"\x01\x02\x03"),  # 3 of a word's 4 bytes
        _single(9, E=1, rest=b"\x01\x02\x03"),
        _single(1 << 60),  # B beyond the buffer
        _varint(5 << 2 | 1) + _varint(2**62) + bytes(40),  # E beyond the buffer
        _varint(5 << 2 | 1) + _varint(2**63 - 1) + bytes(40),  # E = 2**63 overflows int64
        _varint(5 << 2 | 1) + _varint(39) + bytes(1) + b"\xff" * 10,  # 40 codes take 80 bits or more
        _single(5, E=1, head=b"", blob=b"\x00\x03\x00\x00\x00\x01"),  # the payload eats the state
        _single(5, E=1, blob=b""),  # no order byte
        _single(5, E=1, blob=b"\x00"),  # no payload
        _single(5, E=1, blob=_blob(33, "1" * 40)),  # k > 32
        _single(5, E=1, blob=_blob(0, "0" * 33 + "1" * 40)),  # q > 32 - k
        _single(5, E=1, blob=_blob(5, "0" * 28 + "1" * 40)),
        _single(5, E=1, blob=_blob(32, "0" + "1" * 40)),
        _single(5, E=1, blob=_blob(0, "0" * 40)),  # no 1 bit at all
        _single(5, E=1, blob=_blob(0, "111")),  # nonzero padding
        _single(5, E=1, blob=_blob(0, "11000001")),
        _single(5, E=2, blob=_blob(0, "11")),  # one code of two
        _varint(5 << 2 | 1) + _varint(0) + _blob(0, "0" * 16),  # codes past the end of the buffer
        _varint(5 << 2 | 1) + _varint(0) + _blob(3, "0001"),
        _varint(5 << 2 | 1) + b"\xff" * 10,  # varint overflow
        b"\xff" * 10,
        b"\x80",
        b"",
        b"\x80\x00",  # the empty stream's h = 0 in two bytes
        bytes([ok[0] | 0x80, 0]) + ok[1:],  # h with a zero group
        _varint(9 << 2 | 1) + b"\x80\x00" + b"\x00\x03" + bytes(4) + b"\x01" + bytes(4),  # E - 1 = 0 in two bytes
    ]
    assert _parse(_varint(9 << 2 | 1) + b"\x00" + b"\x00\x03" + bytes(4) + b"\x01" + bytes(4)) == "ok"
    # the longest codes parse (u of 33 bits; d past 2**32 - 1 only fails at decoding)
    for k, e in ((0, 2**33 - 2), (0, -(2**33) + 1), (5, 2**33 - 2**5 - 1), (32, 0), (32, 2**32 - 1)):
        data = _single(5, E=1, blob=_ref_escapes([e], k))
        assert _parse(data) == "ok" and read_stream(as_buffer(data))[2].tolist() == [e]
    assert _parse(_single(5, E=1, blob=_blob(0, "0" * 32 + "1" * 34))) == "ok"
    for data in bad:
        assert _parse(data) == "error", data
    # several lanes: lane j's state length code k_j - 5 in bits 2j..2j+1 of byte j // 4
    heads = [1 << 32, 1 << 40, 1 << 48, 1 << 56, 2**64 - 1]
    good = write_stream(5, [2], [], [7, 8], heads)
    assert _parse(good) == "ok"
    hdr = 2  # h = 3 << 2 | 2, then one block word count
    assert good[hdr : hdr + 2] == bytes([0 | 1 << 2 | 2 << 4 | 3 << 6, 3])
    for b in range(2, 8):  # the last code byte's unused bits
        c = bytearray(good)
        c[hdr + 1] |= 1 << b
        assert _parse(bytes(c)) == "error"
    c = bytearray(good)
    c[hdr + 2 + 4] = 0  # lane 0: the top byte of its 5-byte state
    assert _parse(bytes(c)) == "error"
    c = bytearray(good)
    c[hdr] = 1  # lane 0 claims 6 bytes: lane 1's low byte (0) becomes its top byte
    assert _parse(bytes(c)) == "error"
    assert _parse(_varint(3 << 2 | 2) + _varint(1 << 60) + bytes(64)) == "error"  # block words
    c = bytearray(good)
    c[1:2] = bytes([c[1] | 0x80, 0])  # the block word count with a zero group
    assert _parse(bytes(c)) == "error"
    assert _parse(_varint(3 << 2 | 3) + _varint(2**63 - 1) + bytes(64)) == "error"  # escapes
    assert _parse(good[:-1]) == "error"
    with pytest.raises(ValueError):
        read_stream(as_buffer(good), len(good) + 1)
    for off in (-1, len(good) + 1):
        assert cpu.DecodeOne.open(np.frombuffer(good, np.uint8), off)[1] == -1


def test_canonical_streams_only():
    """Every stream re-serializes to itself: each field has one byte form
    (shortest varints, shortest states), which the decoder enforces."""
    rng = np.random.default_rng(3)
    for N in (1, 1, 2, 7, 33, 64, 65):
        bw = rng.integers(0, 4, -(-N // 32))
        heads = _random_heads(rng, N)
        words = rng.integers(0, 2**32, int(bw.sum()), dtype=np.uint64).astype(np.uint32)
        esc = _random_escapes(rng, int(rng.integers(0, 3)))
        data = write_stream(N, bw, esc, words, heads)
        assert write_stream(*read_stream(as_buffer(data))[:5]) == data


@pytest.mark.parametrize("N", [1, 2, 3, 4, 5, 7, 8, 31, 33, 4096, 4099])
def test_pack_matches_reference_layout(N):
    """`_pack` writes each state as 8 bytes and lets the next one overwrite
    the excess: compared with the hand-written layout for every lane count
    modulo 4 and states of every length, the last one shortest too."""
    rng = np.random.default_rng(N)
    for trial in range(3):
        heads = _random_heads(rng, N)
        if trial == 1:
            heads[-1] = 1 << 32
        if trial == 2:
            heads[:] = 2**64 - 1
        bw = rng.integers(0, 4, -(-N // 32))
        words = rng.integers(0, 2**32, int(bw.sum()), dtype=np.uint64).astype(np.uint32)
        esc = _random_escapes(rng, int(rng.integers(0, 3)))
        assert write_stream(N, bw, esc, words, heads) == _ref_stream(heads, bw, esc, words)
        hdr, split = _pack(N, bw.astype(np.int64), len(esc), 0, len(words), heads)
        assert hdr.size == split + int(head_bytes(heads).sum())
