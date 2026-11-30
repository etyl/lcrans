"""Stream constants, header serialization, lane policy and cost estimate (integer-only)."""

from __future__ import annotations

import zlib

import numpy as np
from llvmlite import ir
from numba import njit, types as nbtypes
from numba.core import cgutils
from numba.extending import intrinsic

from . import fixed as _fx

BLOCK = 32  # lanes per block (one word stream each)
WIDTHS = (1, BLOCK)  # block widths a stream may declare
WIDE = 1 << 21  # header: h >> 2 >= WIDE declares width 1 (N - 2 + WIDE)
LOWER = 1 << 32  # rANS state lower bound; lanes start and end here (lane 0: plus the escapes' CRC)
MAX_LANES = 1 << 20  # largest lane count a stream may declare
DEFAULT_MAX_LANES = 1 << 16  # policy: lane cap
SYMS_PER_LANE = 1 << 14  # policy: symbols per lane
LANE_COST_BITS = 66560  # policy: estimated payload bits per lane
MIN_LANE_SYMS = 1 << 20  # policy: at least one lane per this many symbols
WIDTH1_MAX_LANES = 256  # policy: width 1 up to this many lanes
MAX_PRECISION = 30
COST_FRAC = 16  # fractional bits of cost_fp
MAX_K = 32  # largest Exp-Golomb order of the escape codes

# round(log2(1 + m / 256) * 2**16) without libm: identical on every platform
LOG2_LUT = np.array(
    [((2 * (_fx.ln(256 + m, 256) << COST_FRAC)) + _fx.LN2) // (2 * _fx.LN2) for m in range(256)], np.int64
)


def cost_fp(freq, precision: int) -> np.ndarray:
    """Exact fixed-point (``COST_FRAC`` bits) ``-log2(f / 2**P)`` of frequencies ``f >= 1``."""
    f = np.asarray(freq, np.int64)
    e = np.frexp(f.astype(np.float64))[1].astype(np.int64) - 1  # exact for f < 2**53
    m = ((f << 8) >> e) & 255
    return (int(precision) << COST_FRAC) - ((e << COST_FRAC) + LOG2_LUT[m])


def default_lanes(n: int, est_bits: int | None = None) -> int:
    """Encoder lane count for ``n`` symbols of ``est_bits`` estimated bits; 0 iff n <= 0."""
    n = int(n)
    if n <= 0:
        return 0
    lanes = n >> 14
    if lanes >= BLOCK:
        lanes = ((lanes + BLOCK // 2) // BLOCK) * BLOCK
    if est_bits is not None:
        lanes = max(min(lanes, int(est_bits) // LANE_COST_BITS), n // MIN_LANE_SYMS)
    return max(1, min(lanes, n, DEFAULT_MAX_LANES))


def default_width(lanes: int) -> int:
    return 1 if 1 < int(lanes) <= WIDTH1_MAX_LANES else BLOCK


def check_width(width) -> int | None:
    if width is None:
        return None
    if width not in WIDTHS or isinstance(width, bool):
        raise ValueError(f"width must be None or one of {WIDTHS}")
    return int(width)


def n_blocks(lanes: int, width: int = BLOCK) -> int:
    return -(-int(lanes) // int(width))


def block_lanes(lanes: int, width: int = BLOCK) -> np.ndarray:
    g = n_blocks(lanes, width)
    out = np.full(g, width, np.int64)
    if g:
        out[-1] = lanes - width * (g - 1)
    return out


HEAD_MIN = 5  # a final state in [2**32, 2**64) takes 5 to 8 bytes
_H40, _H48, _H56 = np.uint64(1 << 40), np.uint64(1 << 48), np.uint64(1 << 56)


def head_bytes(heads: np.ndarray) -> np.ndarray:
    """Canonical byte length (5 to 8, top byte nonzero) of each final state."""
    x = np.asarray(heads, np.uint64)
    return HEAD_MIN + (x >= _H40).astype(np.int64) + (x >= _H48) + (x >= _H56)


@njit(cache=True, nogil=True)
def put_varint(out, o, v):
    """Shortest-form LEB128 of ``0 <= v < 2**63`` into ``out[o:]``; returns the next offset."""
    while v >= 0x80:
        out[o] = (v & 0x7F) | 0x80
        o += 1
        v >>= 7
    out[o] = v
    return o + 1


@njit(cache=True, nogil=True)
def get_varint(buf, pos):
    """LEB128 at ``buf[pos:]``: ``(value, next pos)``; value -1 if truncated, -2 if not
    shortest form or over 63 bits."""
    v = 0
    shift = 0
    while True:
        if pos >= buf.size:
            return -1, pos
        b = np.int64(buf[pos])
        pos += 1
        v |= (b & 0x7F) << shift
        if b < 0x80:
            if b == 0 and shift:
                return -2, pos
            return v, pos
        shift += 7
        if shift > 56:
            return -2, pos


@njit(cache=True, nogil=True)
def head_len(x):
    k = HEAD_MIN
    for t in (_H40, _H48, _H56):
        if x >= t:
            k += 1
    return k


def _crc_entry(c: int) -> int:
    for _ in range(8):
        c = (c >> 1) ^ (0xEDB88320 if c & 1 else 0)
    return c


# CRC-32 (zlib) table, for the numba paths; host paths call zlib.crc32.
def _crc_tables() -> np.ndarray:
    """Slicing-by-8 tables: ``t[j][i]`` is the CRC update of byte ``i`` followed by ``j`` zero bytes."""
    t = np.zeros((8, 256), np.int64)
    t[0] = [_crc_entry(i) for i in range(256)]
    for j in range(1, 8):
        t[j] = (t[j - 1] >> 8) ^ t[0][t[j - 1] & 0xFF]
    return t


_CRC = _crc_tables()
# bit-reversed bytes
_REV8 = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], np.int64)


@njit(cache=True, nogil=True)
def crc32(buf, a, b, crc=0):
    """``zlib.crc32(buf[a:b], crc)`` of a C-contiguous uint8 array."""
    c = crc ^ 0xFFFFFFFF
    i = a
    while i + 8 <= b:
        w = np.int64(_get_u64(buf, i) ^ np.uint64(c))
        c = 0
        for j in range(8):
            c ^= _CRC[7 - j, (w >> (8 * j)) & 0xFF]
        i += 8
    for i in range(i, b):
        c = _CRC[0, (c ^ buf[i]) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


@intrinsic
def _clz(typingctx, x):
    """Leading zero bits of int64 ``x`` (64 for 0)."""

    def codegen(context, builder, signature, args):
        return builder.ctlz(args[0], ir.Constant(ir.IntType(1), 0))

    return nbtypes.int64(nbtypes.int64), codegen


@intrinsic
def _ctz(typingctx, x):
    """Trailing zero bits of uint64 ``x`` (64 for 0)."""

    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return nbtypes.uint64(nbtypes.uint64), codegen


def _u64_ptr(context, builder, arytype, ary, o):
    data = context.make_array(arytype)(context, builder, ary).data
    return builder.bitcast(builder.gep(data, [o]), ir.IntType(64).as_pointer())


@intrinsic
def _get_u64(typingctx, buf, o):
    """The 8 bytes ``buf[o : o + 8]`` (C-contiguous uint8) as a little-endian uint64."""
    if not (isinstance(buf, nbtypes.Array) and buf.dtype == nbtypes.uint8 and buf.layout == "C"):
        return None

    def codegen(context, builder, signature, args):
        return builder.load(_u64_ptr(context, builder, signature.args[0], *args), align=1)

    return nbtypes.uint64(buf, nbtypes.int64), codegen


@intrinsic
def _put_u64(typingctx, out, o, v):
    """Store uint64 ``v`` little-endian into ``out[o : o + 8]`` (C-contiguous uint8)."""
    if not (isinstance(out, nbtypes.Array) and out.dtype == nbtypes.uint8 and out.layout == "C"):
        return None

    def codegen(context, builder, signature, args):
        builder.store(args[2], _u64_ptr(context, builder, signature.args[0], args[0], args[1]), align=1)
        return context.get_dummy_value()

    return nbtypes.void(out, nbtypes.int64, nbtypes.uint64), codegen


@intrinsic
def _bitrev(typingctx, x):
    """The 64 bits of uint64 ``x`` in reverse order."""

    def codegen(context, builder, signature, args):
        fnty = ir.FunctionType(ir.IntType(64), [ir.IntType(64)])
        return builder.call(cgutils.get_or_insert_function(builder.module, fnty, "llvm.bitreverse.i64"), args)

    return nbtypes.uint64(nbtypes.uint64), codegen


@njit(cache=True, nogil=True, inline="always")
def _rev(u, n):
    """The low ``n <= 40`` bits of int64 ``u`` in reverse order."""
    r = 0
    for b in range(5):
        r |= _REV8[(u >> (8 * b)) & 255] << (32 - 8 * b)
    return r >> (40 - n)


@njit(cache=True, nogil=True)
def _esc_hist(t, a, b, hist):
    """Add escape offsets ``t[a:b]`` to ``hist`` (33 * 33 int64: [bit length L of d, leading
    ones of d], d the offset's magnitude); False if one is outside ``[-2**32, 2**32)``."""
    for i in range(a, b):
        d = t[i] if t[i] >= 0 else -1 - t[i]
        L = 64 - _clz(d)
        if L > 32:
            return False
        hist[33 * L + L - 64 + _clz(((1 << L) - 1) ^ d)] += 1
    return True


@njit(cache=True, nogil=True)
def _hist_bits(hist, used, k):
    """Payload bits of the offsets counted in ``hist`` (nonzero at ``used``) at order ``k``."""
    c = 0
    for b in used:
        L, m = divmod(b, 33)
        # bit length of d + 2**k: carries past bit L - 1 iff the top L - k bits of d are ones
        bl = k + 1 if L <= k else L + (1 if m >= L - k else 0)
        c += hist[b] * (2 * bl - k)  # q zeros, the bl bits, the side bit
    return c


@njit(cache=True, nogil=True)
def _esc_costs(t):
    """Payload bits (no padding) of escape offsets ``t`` at each order ``k = 0 .. MAX_K``;
    all -1 if an offset is outside ``[-2**32, 2**32)``."""
    hist = np.zeros(33 * 33, np.int64)
    costs = np.full(MAX_K + 1, -1, np.int64)
    if _esc_hist(t, 0, t.size, hist):
        used = np.flatnonzero(hist)
        for k in range(MAX_K + 1):
            costs[k] = _hist_bits(hist, used, k)
    return costs


@njit(cache=True, nogil=True)
def _best_order(costs):
    """The smallest order of least cost."""
    k = 0
    for j in range(1, MAX_K + 1):
        if costs[j] < costs[k]:
            k = j
    return k


@njit(cache=True, nogil=True)
def _pack_run(t, a, b, k, out, o, n):
    """Codes of offsets ``t[a:b]`` at order ``k`` into ``out`` from byte ``o``, after ``n < 8``
    zero bits; the end (bytes, a partial last one included). Stores 8 bytes at a time: 16
    bytes of room past the end."""
    acc = np.uint64(0)  # pending bits, n of them, below 8 between codes
    for i in range(a, b):
        side = 1 if t[i] >= 0 else 0
        u = (t[i] if side else -1 - t[i]) + (1 << k)
        bl = 64 - _clz(u)
        code = _bitrev(np.uint64(u)) >> np.uint64(64 - bl) | np.uint64(side << bl)  # u's bits, the side bit
        z = bl - k - 1  # the q zero bits
        tot = n + z + bl + 1
        if tot < 64:  # one store
            acc |= code << np.uint64(n + z)
            _put_u64(out, o, acc)
            o += tot >> 3
            acc = acc >> np.uint64(tot & ~7)
            n = tot & 7
            continue
        n += z  # n < 40
        _put_u64(out, o, acc)
        o += n >> 3
        acc = acc >> np.uint64(n & ~7)
        n &= 7
        acc |= code << np.uint64(n)  # n < 42
        n += bl + 1
        _put_u64(out, o, acc)
        o += n >> 3
        acc = acc >> np.uint64(n & ~7)
        n &= 7
    if n:
        out[o] = acc & np.uint64(0xFF)
        o += 1
    return o


@njit(cache=True, nogil=True)
def _pack_escapes(t):
    """``[k] + payload`` (uint8) of escape offsets ``t``: k is the smallest best order; empty
    if an offset is out of range."""
    costs = _esc_costs(t)
    if costs[0] < 0:
        return np.zeros(0, np.uint8)
    k = _best_order(costs)
    out = np.zeros(1 + (costs[k] + 7) // 8 + 16, np.uint8)  # 8-byte stores past the end
    out[0] = k
    return out[: _pack_run(t, 0, t.size, k, out, 1, 0)]


def pack_escapes(escapes) -> tuple[np.ndarray, int]:
    """``(blob, x0)`` of escape offsets (see `read_stream`): ``blob`` is the order byte ``k``
    then the payload (uint8), ``x0 = 2**32 + crc32(blob)`` lane 0's initial state; empty
    and ``2**32`` without escapes."""
    t = np.ascontiguousarray(escapes, np.int64).reshape(-1)
    if not t.size:
        return np.zeros(0, np.uint8), LOWER
    blob = _pack_escapes(t)
    if not blob.size:
        raise ValueError("escape offsets must be in [-2**32, 2**32)")
    return blob, LOWER + zlib.crc32(blob)


def escape_bits(escapes) -> int:
    """Payload bits of escape offsets at the encoder's order (no padding, no ``k`` byte)."""
    t = np.ascontiguousarray(escapes, np.int64).reshape(-1)
    costs = _esc_costs(t)
    if costs[0] < 0:
        raise ValueError("escape offsets must be in [-2**32, 2**32)")
    return int(costs.min())


@njit(cache=True, nogil=True)
def _pack(lanes, block_words, n_esc, k, n_words, heads, width=BLOCK):
    """Header and lane states as uint8, and the escape payload's offset; states overlap
    8-byte writes."""
    N = lanes
    multi = N > 1
    nc = (N + 3) // 4 if multi else 0
    out = np.empty(31 + 10 * block_words.size + nc + 8 * N, np.uint8)
    flag = 1 if n_esc else 0
    if multi:
        o = put_varint(out, 0, (N - 2 + (WIDE if width == 1 else 0)) << 2 | 2 | flag)
    else:
        o = put_varint(out, 0, (head_len(heads[0]) + 4 * n_words) << 2 | flag)
    if n_esc:
        o = put_varint(out, o, n_esc - 1)
        out[o] = k
        o += 1
    if multi:
        for g in range(block_words.size):
            o = put_varint(out, o, block_words[g])
    cpos = o
    o += nc
    split = o
    code = 0
    for j in range(N):
        x = heads[j]
        k = (x >= _H40) + (x >= _H48) + (x >= _H56)
        code |= k << (2 * (j & 3))
        if (j & 3) == 3:
            out[cpos + (j >> 2)] = code
            code = 0
        for b in range(8):
            out[o + b] = (x >> np.uint64(8 * b)) & np.uint64(0xFF)
        o += HEAD_MIN + k
    if multi and N & 3:
        out[cpos + (N >> 2)] = code  # unused bits stay 0
    return out[:o], split


def write_stream(lanes: int, block_words, escapes, words, heads, width: int = BLOCK, blob=None) -> bytes:
    """Serialize a stream: ``block_words[g]`` words of ``words`` per block, ``heads`` every
    lane's final state, ``escapes`` the escape offsets (only their count is read if ``blob``,
    their `pack_escapes` blob, is given); ``lanes == 0`` writes ``b"\x00"``."""
    lanes = int(lanes)
    if lanes == 0:
        return b"\x00"
    bw = np.ascontiguousarray(block_words, np.int64).reshape(-1)
    heads = np.ascontiguousarray(heads, np.uint64).reshape(-1)
    n_esc = len(escapes)
    if blob is None:
        blob = pack_escapes(escapes)[0]
    k = int(blob[0]) if n_esc else 0
    hdr, split = _pack(lanes, bw, n_esc, k, len(words), heads, check_width(width))
    words = np.ascontiguousarray(words, "<u4")
    return b"".join([hdr[:split], np.asarray(blob[1:], np.uint8), hdr[split:], words])


def as_buffer(data) -> memoryview:
    """Flat byte view of ``data``; non-contiguous input is copied."""
    mv = memoryview(data)
    if not mv.c_contiguous:
        mv = memoryview(mv.tobytes())
    if mv.ndim != 1 or mv.itemsize != 1 or mv.format not in ("B", "b", "c"):
        mv = mv.cast("B")
    return mv


_ERRORS = {
    1: "truncated lcrans stream (varint)",
    2: "malformed lcrans stream (varint overlong or past 63 bits)",
    3: "malformed lcrans stream: too many lanes",
    4: "malformed lcrans stream (lane shorter than its state)",
    5: "truncated lcrans stream (escapes)",
    6: "truncated lcrans stream (block words)",
    7: "truncated lcrans stream (state lengths)",
    8: "malformed lcrans stream (state length padding)",
    9: "truncated lcrans stream (lane states)",
    10: "malformed lcrans stream (non-canonical lane state)",
    11: "truncated lcrans stream",
    12: f"malformed lcrans stream (escape code order above {MAX_K})",
    13: "malformed lcrans stream (escape code too long)",
    14: "malformed lcrans stream (escape padding)",
}


@njit(cache=True, nogil=True, inline="always")
def _refill(buf, pos, acc, n):
    """Bits of ``buf[pos:]`` appended to the ``n`` bits of ``acc``, whole bytes, up to more
    than 56 bits (or the buffer's end): ``(pos, acc, n)``."""
    if pos + 8 <= buf.size:
        k = (63 - n) >> 3
        acc |= (_get_u64(buf, pos) << np.uint64(n)) & ((np.uint64(1) << np.uint64(n + 8 * k)) - np.uint64(1))
        return pos + k, acc, n + 8 * k
    while n <= 56 and pos < buf.size:
        acc |= np.uint64(buf[pos]) << np.uint64(n)
        n += 8
        pos += 1
    return pos, acc, n


@njit(cache=True, nogil=True)
def _scan_escapes(buf, pos, e, k, t):
    """Parse ``e`` order-``k`` escape codes at ``buf[pos:]``, into offsets ``t`` unless it is
    empty: ``(status, end)``, status 0 or an ``_ERRORS`` key, ``end`` past the padding."""
    store = t.size > 0
    acc = np.uint64(0)  # next stream bit at bit 0
    n = 0  # bits in acc
    qmax = MAX_K - k
    one = np.uint64(1)
    for i in range(e):
        pos, acc, n = _refill(buf, pos, acc, n)
        if acc == 0:
            return (13 if n > qmax else 5), pos
        q = np.int64(_ctz(acc))
        if q > qmax:
            return 13, pos
        acc >>= np.uint64(q)
        n -= q
        bl = q + k + 1
        if n <= bl:  # long code: more bits after the zeros
            pos, acc, n = _refill(buf, pos, acc, n)
            if n <= bl:
                return 5, pos
        d = _rev(np.int64(acc & np.uint64(0xFFFFFFFFFF)), bl) - (1 << k)
        if store:
            t[i] = d ^ (np.int64((acc >> np.uint64(bl)) & one) - 1)  # side 0: -1 - d
        acc >>= np.uint64(bl + 1)
        n -= bl + 1
    if acc & ((one << np.uint64(n & 7)) - one):
        return 14, pos
    return 0, pos - (n >> 3)


@njit(cache=True, nogil=True)
def _escapes_at(buf, pos, e1):
    """``(status, k, offset past it)`` for ``E = e1 + 1`` escapes whose order byte is at
    ``buf[pos]``."""
    if e1 >= 4 * (buf.size - pos - 1):  # past the order byte, a code takes 2 bits or more
        return 5, 0, pos
    k = np.int64(buf[pos])
    if k > MAX_K:
        return 12, k, pos
    return 0, k, pos + 1


_EAGER = 1 << 12  # escapes always allocated before their codes are validated


@njit(cache=True, nogil=True)
def _read_escapes(buf, pos, e, k):
    """``(status, offsets, end)`` of the ``e`` order-``k`` escape codes at ``buf[pos:]``, as
    `_scan_escapes`. Past `_EAGER` escapes and 1 per 4 bytes left (32 bits a code, which
    most streams have counting their words), the codes are validated before ``offsets`` is
    allocated, so a malformed stream cannot make it allocate more than twice its size."""
    t = np.zeros(0, np.int64)
    if e * (k + 2) > 8 * (buf.size - pos):  # a code takes k + 2 bits or more
        return 5, t, pos
    if e > _EAGER and 4 * e > buf.size - pos:
        status, end = _scan_escapes(buf, pos, e, k, t)
        if status:
            return status, t, end
    t = np.empty(e, np.int64)
    status, end = _scan_escapes(buf, pos, e, k, t)
    return status, t, end


@njit(cache=True, nogil=True)
def _parse(buf, pos):
    """``(status, lanes, escapes, order byte offset, payload offset, payload end, words offset,
    word count, end, block_words, heads, width)`` of the stream at ``buf[pos:]``; status 0 or
    an ``_ERRORS`` key; the three escape offsets are -1 without escapes."""
    size = buf.size
    bw = np.zeros(0, np.int64)
    heads = np.zeros(0, np.uint64)
    t = np.zeros(0, np.int64)
    W = BLOCK
    h, pos = get_varint(buf, pos)
    if h < 0:
        return -h, 0, t, -1, -1, -1, 0, 0, 0, bw, heads, W
    if h == 0:
        return 0, 0, t, -1, -1, -1, 0, 0, pos, bw, heads, W
    multi = h & 2
    v = h >> 2
    if multi and v >= WIDE:
        W = 1
        v -= WIDE
    N = v + 2 if multi else 1
    nb = h >> 2
    if multi and N > MAX_LANES:
        return 3, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
    if not multi and nb < HEAD_MIN:
        return 4, 1, t, -1, -1, -1, 0, 0, 0, bw, heads, W
    kpos = epos = eend = -1
    k = 0
    if h & 1:
        e1, pos = get_varint(buf, pos)
        if e1 < 0:
            return -e1, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        kpos = pos
        status, k, pos = _escapes_at(buf, pos, e1)
        if status:
            return status, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
    if not multi:
        if kpos >= 0:
            epos = pos
            status, t, pos = _read_escapes(buf, pos, e1 + 1, k)
            if status:
                return status, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
            eend = pos
        if nb > size - pos:
            return 11, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        k = HEAD_MIN + (nb - HEAD_MIN) % 4
        if buf[pos + k - 1] == 0:
            return 10, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        x = np.uint64(0)
        for b in range(k):
            x |= np.uint64(buf[pos + b]) << np.uint64(8 * b)
        heads = np.full(1, x, np.uint64)
        total = (nb - HEAD_MIN) // 4
        bw = np.full(1, total, np.int64)
        return 0, N, t, kpos, epos, eend, pos + k, total, pos + nb, bw, heads, W
    G = (N + W - 1) // W
    bw = np.empty(G, np.int64)
    total = 0
    for g in range(G):
        w, pos = get_varint(buf, pos)
        if w < 0:
            return -w, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        if w > (size - pos) // 4 - total:
            return 6, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        total += w
        bw[g] = w
    nc = (N + 3) // 4
    if nc > size - pos:
        return 7, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
    if N % 4 and buf[pos + nc - 1] >> (2 * (N % 4)):
        return 8, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
    cpos = pos
    pos += nc
    if kpos >= 0:
        epos = pos
        status, t, pos = _read_escapes(buf, pos, e1 + 1, k)
        if status:
            return status, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        eend = pos
    heads = np.empty(N, np.uint64)
    for j in range(N):
        k = HEAD_MIN + ((buf[cpos + (j >> 2)] >> (2 * (j & 3))) & 3)
        if k > size - pos:
            return 9, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        if buf[pos + k - 1] == 0:
            return 10, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
        x = np.uint64(0)
        for b in range(k):
            x |= np.uint64(buf[pos + b]) << np.uint64(8 * b)
        heads[j] = x
        pos += k
    if total > (size - pos) // 4:
        return 11, N, t, -1, -1, -1, 0, 0, 0, bw, heads, W
    return 0, N, t, kpos, epos, eend, pos, total, pos + 4 * total, bw, heads, W


def read_stream(buf: memoryview, offset: int = 0):
    """Parse and validate the stream at ``buf[offset:]``.

    Returns ``(lanes, block_words int64[G], escapes int64[E], words uint32[W], heads uint64[N],
    end, x0)``: ``end`` is the offset past the stream, ``x0`` lane 0's initial encoder state
    (``2**32``, plus the escapes' CRC if any), where its decoder must end. Escape offset ``e``
    is value ``vmin + e`` if ``e < 0``, else ``vmin + nsym + e``, under the row its symbol
    decodes with. Raises ValueError if malformed or truncated.
    """
    r = read_stream_width(buf, offset)
    return r[:6] + r[7:]


def read_stream_width(buf: memoryview, offset: int = 0):
    """`read_stream` with the block width (32 for one lane) before ``x0``."""
    size = len(buf)
    if not 0 <= offset <= size:
        raise ValueError("offset outside the buffer")
    status, lanes, t, kpos, epos, eend, wpos, total, end, bw, heads, width = _parse(np.frombuffer(buf, np.uint8), offset)
    if status:
        raise ValueError(_ERRORS[status] + (f" ({lanes} > {MAX_LANES})" if status == 3 else ""))
    x0 = LOWER
    if kpos >= 0:
        x0 += zlib.crc32(buf[epos:eend], zlib.crc32(buf[kpos : kpos + 1]))
    words = np.frombuffer(buf, "<u4", total, wpos).astype(np.uint32)
    return lanes, bw, t, words, heads, end, width, x0
