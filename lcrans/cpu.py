"""Numba backend: the README coder on numpy arrays, threaded over lane blocks.

Tables are trusted; stream-derived reads are bounds-checked and set error flags.
"""

from __future__ import annotations

import itertools
import os
import threading
import types
import zlib

import numba
import numpy as np
from numba import njit, prange, types as nbtypes
from numba.extending import intrinsic

from .format import (BLOCK, LOWER, MAX_K, _best_order, _esc_hist, _escapes_at, _hist_bits, _pack_escapes,
                     _pack_run, _read_escapes, crc32, get_varint, head_len, pack_escapes as _pack_serial,
                     put_varint)

_CHUNK = 1 << 16  # symbols per thread task in `prepare`
_PACK_CHUNK = 1 << 14  # escapes per thread task in `pack_escapes`
_PACK_PAR = 1 << 17  # escapes from which `pack_escapes` runs threaded
_U32 = np.uint64(32)
_LO32 = np.uint64(0xFFFFFFFF)
_LOWER = np.uint64(LOWER)


def _cores() -> int:
    """Physical cores in this process's CPU affinity, or NUMBA_NUM_THREADS if set."""
    if "NUMBA_NUM_THREADS" in os.environ:
        return numba.config.NUMBA_NUM_THREADS
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:
        cpus = list(range(os.cpu_count() or 1))
    cores = set()
    for c in cpus:
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                cores.add(f.read().strip())
        except OSError:
            cores.add(str(c))
    return max(1, min(numba.config.NUMBA_NUM_THREADS, len(cores)))


THREADS = _cores()


def _set_threads() -> None:
    """Set numba's thread count to this process's CPU affinity."""
    if "NUMBA_NUM_THREADS" in os.environ:
        return
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    numba.set_num_threads(max(1, min(numba.config.NUMBA_NUM_THREADS, n)))


_set_threads()


def threads() -> int:
    """Threads of the next threaded kernel on this thread."""
    return min(numba.get_num_threads(), THREADS)


_SERIAL = 1 << 15  # symbols below which a coder call runs serially
_PREPARE_PAR = 1 << 17  # symbols from which a part's `prepare` runs threaded


# Threaded kernels run one at a time, process-wide.
_PARALLEL = threading.Lock()


def _fresh_lock() -> None:
    global _PARALLEL
    _PARALLEL = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_fresh_lock)


class _Locked:
    def __init__(self, kernel):
        self.kernel = kernel

    def __call__(self, *args):
        with _PARALLEL:
            n0 = numba.get_num_threads()
            numba.set_num_threads(min(n0, THREADS))
            try:
                return self.kernel(*args)
            finally:
                numba.set_num_threads(n0)


def _variants(fn):
    # numba's disk cache is keyed by qualname: the serial copy needs its own.
    serial = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__ + "_serial")
    serial.__qualname__ = fn.__qualname__ + "_serial"
    par = njit(cache=True, parallel=True, nogil=True)(fn)
    return _Locked(par), njit(cache=True, nogil=True)(serial)


def _prepare(sym, row, cdf, cost, start, vmin, nsym, cf):
    n = sym.size
    n_rows = nsym.size
    slots = cf.size > 0
    n_chunks = (n + _CHUNK - 1) // _CHUNK
    csum = np.zeros(n_chunks, np.int64)
    nbad = np.zeros(n_chunks, np.int64)
    nesc = np.zeros(n_chunks, np.int64)
    for k in prange(n_chunks):
        cs = 0
        bd = 0
        es = 0
        for i in range(k * _CHUNK, min(n, (k + 1) * _CHUNK)):
            r = row[i]
            if r < 0 or r >= n_rows:
                bd += 1
                continue
            st = start[r]
            s = np.int64(sym[i]) - vmin[r]
            if s < 0 or s >= nsym[r]:
                s = nsym[r]
                es += 1
            if slots:
                c = np.int64(cdf[st + s])
                cf[i] = c | ((np.int64(cdf[st + s + 1]) - c) << 32)
            cs += cost[st + s]
        csum[k] = cs
        nbad[k] = bd
        nesc[k] = es
    offs = np.zeros(n_chunks + 1, np.int64)
    for k in range(n_chunks):
        offs[k + 1] = offs[k] + nesc[k]
    escapes = np.empty(offs[n_chunks], np.int64)
    if offs[n_chunks]:
        for k in prange(n_chunks):
            if nesc[k] == 0:
                continue
            o = offs[k]
            for i in range(k * _CHUNK, min(n, (k + 1) * _CHUNK)):
                r = row[i]
                if r < 0 or r >= n_rows:
                    continue
                s = np.int64(sym[i]) - vmin[r]
                if s < 0 or s >= nsym[r]:
                    escapes[o] = s if s < 0 else s - nsym[r]
                    o += 1
    return csum.sum(), nbad.sum(), escapes


_prepare_par, _prepare_ser = _variants(_prepare)


def _prepare_wide(sym, row, cost, start, vmin, nsym, low, last, octave, ucost, ustart, n_low):
    """`_prepare` (no slots) of the two parts a `Split` makes of ``sym`` under its rows ``row``, the high parts then
    the low bits: tables per split row over the base's ``cost``; ``ucost``, ``ustart``: the ``n_low`` uniform
    rows'. Low bits never escape; a bad row counts in each part it is bad in."""
    n = sym.size
    n_rows = low.size
    n_chunks = (n + _CHUNK - 1) // _CHUNK
    csum = np.zeros(n_chunks, np.int64)
    nbad = np.zeros(n_chunks, np.int64)
    nesc = np.zeros(n_chunks, np.int64)
    for k in prange(n_chunks):
        cs = 0
        bd = 0
        es = 0
        for i in range(k * _CHUNK, min(n, (k + 1) * _CHUNK)):
            r = np.int64(row[i])
            if r < 0 or r >= n_rows:
                bd += 1  # the high part's base row is -1
                if (r - last + octave - 1) // octave >= n_low:  # the low bits' row, as `Split.parts` counts it
                    bd += 1
                continue
            lw = low[r]
            v = np.int64(sym[i]) + ((np.int64(1) << lw) >> 1)
            s = (v >> lw) - vmin[r]
            if s < 0 or s >= nsym[r]:
                s = nsym[r]
                es += 1
            cs += cost[start[r] + s] + ucost[ustart[lw] + (v & ((np.int64(1) << lw) - 1))]
        csum[k] = cs
        nbad[k] = bd
        nesc[k] = es
    offs = np.zeros(n_chunks + 1, np.int64)
    for k in range(n_chunks):
        offs[k + 1] = offs[k] + nesc[k]
    escapes = np.empty(offs[n_chunks], np.int64)
    if offs[n_chunks]:
        for k in prange(n_chunks):
            if nesc[k] == 0:
                continue
            o = offs[k]
            for i in range(k * _CHUNK, min(n, (k + 1) * _CHUNK)):
                r = np.int64(row[i])
                if r < 0 or r >= n_rows:
                    continue
                lw = low[r]
                s = ((np.int64(sym[i]) + ((np.int64(1) << lw) >> 1)) >> lw) - vmin[r]
                if s < 0 or s >= nsym[r]:
                    escapes[o] = s if s < 0 else s - nsym[r]
                    o += 1
    return csum.sum(), nbad.sum(), escapes


_prepare_wide_par, _prepare_wide_ser = _variants(_prepare_wide)


def _pack_chunks(t, C):
    """`format._pack_escapes` of ``t`` by tasks of ``C`` offsets: each codes its offsets into
    a region of its own, from the bit where they start; regions are copied into place but for
    their end bytes, shared with the neighbours and merged last."""
    E = t.size
    nc = (E + C - 1) // C
    hist = np.zeros((nc, 33 * 33), np.int64)
    ok = np.zeros(nc, np.bool_)
    for c in prange(nc):
        ok[c] = _esc_hist(t, c * C, min(E, (c + 1) * C), hist[c])
    tot = np.zeros(33 * 33, np.int64)
    for c in range(nc):
        if not ok[c]:
            return np.zeros(0, np.uint8)
        tot += hist[c]
    used = np.flatnonzero(tot)
    costs = np.empty(MAX_K + 1, np.int64)
    for j in range(MAX_K + 1):
        costs[j] = _hist_bits(tot, used, j)
    k = _best_order(costs)
    start = np.empty(nc + 1, np.int64)  # bits, the order byte first
    roff = np.zeros(nc + 1, np.int64)  # regions, 16 bytes of room each
    start[0] = 8
    for c in range(nc):
        start[c + 1] = start[c] + _hist_bits(hist[c], np.flatnonzero(hist[c]), k)
        roff[c + 1] = roff[c] + (start[c + 1] - (start[c] & ~7) + 7) // 8 + 16
    size = (start[nc] + 7) // 8
    out = np.zeros(size, np.uint8)
    out[0] = k
    tmp = np.zeros(roff[nc], np.uint8)
    for c in prange(nc):
        o0, r = start[c] >> 3, roff[c]
        nb = _pack_run(t, c * C, min(E, (c + 1) * C), k, tmp, r, start[c] & 7) - r
        for j in range(1, nb - 1):
            out[o0 + j] = tmp[r + j]
    for c in range(nc):
        o0, r = start[c] >> 3, roff[c]
        nb = (start[c + 1] + 7) // 8 - o0
        out[o0] |= tmp[r]
        if nb > 1:
            out[o0 + nb - 1] |= tmp[r + nb - 1]
    return out


_pack_chunks_par, _pack_chunks_ser = _variants(_pack_chunks)


def pack_escapes(escapes) -> tuple[np.ndarray, int]:
    """`lcrans.format.pack_escapes`, threaded past ``_PACK_PAR`` offsets."""
    t = np.ascontiguousarray(escapes, np.int64).reshape(-1)
    if t.size < _PACK_PAR or threads() < 2:
        return _pack_serial(t)
    blob = _pack_chunks_par(t, _PACK_CHUNK)
    if not blob.size:
        raise ValueError("escape offsets must be in [-2**32, 2**32)")
    return blob, LOWER + zlib.crc32(blob)


def prepare(parts, n: int, slots: bool = True) -> tuple[int, int, np.ndarray, np.ndarray | None]:
    """``(cost_fp_sum, n_bad_rows, escapes, cf)`` over ``parts`` [(int32 sym, int32 row, model)].

    ``escapes``: int64 offsets (see `lcrans.format.read_stream`), global order; ``cf``: int64
    ``c | f << 32`` per symbol (undefined at bad rows), or None without ``slots``."""
    cf = np.empty(n if slots else 0, np.int64)
    cost = bad = o = 0
    escapes = []
    for sym, row, m in parts:
        k = sym.size
        kernel = _prepare_par if k >= _PREPARE_PAR else _prepare_ser
        cs, bd, esc = kernel(sym, row, m.cdf, m.cost, m.start, m.vmin, m.nsym, cf[o : o + k] if slots else cf)
        cost, bad, o = cost + int(cs), bad + int(bd), o + k
        escapes.append(esc)
    return cost, bad, np.concatenate(escapes), cf if slots else None


def prepare_split(parts, split) -> tuple[int, int, np.ndarray]:
    """`prepare`'s ``(cost_fp_sum, n_bad_rows, escapes)`` of host int32 ``parts`` under ``split.base`` or under
    ``split``, the latter standing for their high parts then their low bits (see `encode_split`)."""
    u = split.uniform
    cost = bad = 0
    escapes = []
    for sym, row, m in parts:
        if m is split:
            kernel = _prepare_wide_par if sym.size >= _PREPARE_PAR else _prepare_wide_ser
            cs, bd, esc = kernel(sym, row, split.cost, split.start, split.vmin, split.nsym, split.low, split.last,
                                 split.octave, u.cost, u.start, u.n_rows)
        else:
            cs, bd, esc, _ = prepare([(sym, row, m)], sym.size, slots=False)
        cost, bad = cost + int(cs), bad + int(bd)
        escapes.append(esc)
    return cost, bad, np.concatenate(escapes)


def _encode(cf, n_lanes, precision, per_task, W, x0):
    n = cf.size
    steps = (n + n_lanes - 1) // n_lanes
    n_blocks = (n_lanes + W - 1) // W
    buf = np.empty(n_lanes * steps, np.uint32)
    heads = np.empty(n_lanes, np.uint64)
    first = np.empty(n_blocks, np.int64)
    p_bits = np.uint64(precision)
    renorm = np.uint64(64 - precision)
    for k in prange((n_blocks + per_task - 1) // per_task):
        g0 = k * per_task
        g1 = min(n_blocks, g0 + per_task)
        j0 = g0 * W
        j1 = min(n_lanes, g1 * W)
        x = np.full(j1 - j0, _LOWER, np.uint64)
        if j0 == 0:
            x[0] = x0
        wp = np.empty(g1 - g0, np.int64)  # next free word, filling back to front
        for g in range(g0, g1):
            wp[g - g0] = min(n_lanes, (g + 1) * W) * steps
        for t in range(steps - 1, -1, -1):
            pb = t * n_lanes
            for j in range(min(j1, n - pb) - 1, j0 - 1, -1):
                v = np.uint64(cf[pb + j])
                c = v & _LO32
                f = v >> _U32
                xi = x[j - j0]
                if (xi >> renorm) >= f:  # x >= f << (64 - P), overflow-free
                    g = j // W - g0
                    w = wp[g] - 1
                    buf[w] = np.uint32(xi & _LO32)
                    wp[g] = w
                    xi = xi >> _U32
                q = xi // f
                x[j - j0] = (q << p_bits) + (xi - q * f) + c
        heads[j0:j1] = x
        first[g0:g1] = wp
    lens = np.empty(n_blocks, np.int64)
    dst = np.zeros(n_blocks + 1, np.int64)
    for g in range(n_blocks):
        lens[g] = min(n_lanes, (g + 1) * W) * steps - first[g]
        dst[g + 1] = dst[g] + lens[g]
    words = np.empty(dst[n_blocks], np.uint32)
    for g in prange(n_blocks):
        words[dst[g] : dst[g + 1]] = buf[first[g] : first[g] + lens[g]]
    return words, lens, heads


_encode_par, _encode_ser = _variants(_encode)


@intrinsic
def _i32_ptr(typingctx, addr):
    sig = nbtypes.CPointer(nbtypes.int32)(nbtypes.int64)

    def codegen(context, builder, signature, args):
        return builder.inttoptr(args[0], context.get_value_type(nbtypes.CPointer(nbtypes.int32)))

    return sig, codegen


def _encode_parts(sym_at, row_at, offs, cdf, start, vmin, nsym, n_lanes, precision, per_task, W, x0):
    """`_encode` over int32 parts at addresses ``sym_at``/``row_at`` (``[offs[q], offs[q+1])``).

    Must visit symbols in `_encode`'s order so the words are identical."""
    n = offs[-1]
    steps = (n + n_lanes - 1) // n_lanes
    n_blocks = (n_lanes + W - 1) // W
    buf = np.empty(n_lanes * steps, np.uint32)
    heads = np.empty(n_lanes, np.uint64)
    first = np.empty(n_blocks, np.int64)
    p_bits = np.uint64(precision)
    renorm = np.uint64(64 - precision)
    for k in prange((n_blocks + per_task - 1) // per_task):
        g0 = k * per_task
        g1 = min(n_blocks, g0 + per_task)
        j0 = g0 * W
        j1 = min(n_lanes, g1 * W)
        x = np.full(j1 - j0, _LOWER, np.uint64)
        if j0 == 0:
            x[0] = x0
        wp = np.empty(g1 - g0, np.int64)
        for g in range(g0, g1):
            wp[g - g0] = min(n_lanes, (g + 1) * W) * steps
        for q in range(offs.size - 2, -1, -1):
            a = offs[q]
            b = offs[q + 1]
            if a == b:
                continue
            sa = numba.carray(_i32_ptr(sym_at[q]), b - a)
            ra = numba.carray(_i32_ptr(row_at[q]), b - a)
            for t in range((b - 1) // n_lanes, a // n_lanes - 1, -1):
                pb = t * n_lanes
                for j in range(min(j1, b - pb) - 1, max(j0, a - pb) - 1, -1):
                    i = pb + j - a
                    r = ra[i]
                    st = start[r]
                    s = np.int64(sa[i]) - vmin[r]
                    if s < 0 or s >= nsym[r]:
                        s = nsym[r]
                    c = np.uint64(cdf[st + s])
                    f = np.uint64(cdf[st + s + 1]) - c
                    xi = x[j - j0]
                    if (xi >> renorm) >= f:
                        g = j // W - g0
                        w = wp[g] - 1
                        buf[w] = np.uint32(xi & _LO32)
                        wp[g] = w
                        xi = xi >> _U32
                    qq = xi // f
                    x[j - j0] = (qq << p_bits) + (xi - qq * f) + c
        heads[j0:j1] = x
        first[g0:g1] = wp
    lens = np.empty(n_blocks, np.int64)
    dst = np.zeros(n_blocks + 1, np.int64)
    for g in range(n_blocks):
        lens[g] = min(n_lanes, (g + 1) * W) * steps - first[g]
        dst[g + 1] = dst[g] + lens[g]
    words = np.empty(dst[n_blocks], np.uint32)
    for g in prange(n_blocks):
        words[dst[g] : dst[g + 1]] = buf[first[g] : first[g] + lens[g]]
    return words, lens, heads


_encode_parts_par, _encode_parts_ser = _variants(_encode_parts)


def _split(n: int, n_blocks: int, n_lanes: int):
    """(serial, blocks per task) for a call over ``n`` symbols."""
    if n < _SERIAL or n_blocks <= 1:
        return 1, n_blocks
    t = threads()
    if n_blocks == n_lanes:
        return 0, -(-n_lanes // t)
    return 0, -(-n_blocks // (4 * t))


def encode(cf: np.ndarray, N: int, precision: int, width: int = BLOCK,
           x0: int = LOWER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(words, block_words, heads)`` of ``cf`` (from `prepare`, rows in range) on ``N`` lanes,
    lane 0 starting at ``x0``.

    ``words``: uint32, blocks back to back; ``heads``: uint64 final lane states."""
    n, N = cf.size, int(N)
    if not 1 <= N <= n:
        raise ValueError("need 1 <= lanes <= symbols")
    W = int(width)
    serial, per = _split(n, -(-N // W), N)
    return (_encode_ser if serial else _encode_par)(cf, N, int(precision), per, W, np.uint64(x0))


def _addresses(arrays) -> np.ndarray:
    for a in arrays:
        if a.dtype != np.int32 or not a.flags.c_contiguous:
            raise ValueError("parts must be C-contiguous int32")
    return np.array([a.__array_interface__["data"][0] for a in arrays], np.int64)


def encode_parts(parts, N: int, precision: int, width: int = BLOCK,
                 x0: int = LOWER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`encode` of ``parts`` [(int32 sym, int32 row, model)] sharing one model, rows in range."""
    sizes = [int(sym.size) for sym, _, _ in parts]
    n, N = sum(sizes), int(N)
    if not 1 <= N <= n:
        raise ValueError("need 1 <= lanes <= symbols")
    offs = np.array([0, *itertools.accumulate(sizes)], np.int64)
    m = parts[0][2]
    W = int(width)
    serial, per = _split(n, -(-N // W), N)
    kernel = _encode_parts_ser if serial else _encode_parts_par
    # `parts` keeps the arrays alive through the call
    return kernel(_addresses([p[0] for p in parts]), _addresses([p[1] for p in parts]), offs,
                  m.cdf, m.start, m.vmin, m.nsym, N, int(precision), per, W, np.uint64(x0))


def _encode_split(sym_at, row_at, offs, lowbits, cdf, start, vmin, nsym, low, ucdf, ustart, n_lanes, precision,
                  per_task, W, x0):
    """`_encode_parts` under split rows (tables per split row over the base's ``cdf``): part ``q`` codes its
    symbols' high parts or, with ``lowbits[q]``, their low bits under the uniform rows of ``ucdf``, ``ustart``.

    Must visit symbols in `_encode`'s order so the words are identical."""
    n = offs[-1]
    steps = (n + n_lanes - 1) // n_lanes
    n_blocks = (n_lanes + W - 1) // W
    buf = np.empty(n_lanes * steps, np.uint32)
    heads = np.empty(n_lanes, np.uint64)
    first = np.empty(n_blocks, np.int64)
    p_bits = np.uint64(precision)
    renorm = np.uint64(64 - precision)
    for k in prange((n_blocks + per_task - 1) // per_task):
        g0 = k * per_task
        g1 = min(n_blocks, g0 + per_task)
        j0 = g0 * W
        j1 = min(n_lanes, g1 * W)
        x = np.full(j1 - j0, _LOWER, np.uint64)
        if j0 == 0:
            x[0] = x0
        wp = np.empty(g1 - g0, np.int64)
        for g in range(g0, g1):
            wp[g - g0] = min(n_lanes, (g + 1) * W) * steps
        for q in range(offs.size - 2, -1, -1):
            a = offs[q]
            b = offs[q + 1]
            if a == b:
                continue
            sa = numba.carray(_i32_ptr(sym_at[q]), b - a)
            ra = numba.carray(_i32_ptr(row_at[q]), b - a)
            lb = lowbits[q]
            for t in range((b - 1) // n_lanes, a // n_lanes - 1, -1):
                pb = t * n_lanes
                for j in range(min(j1, b - pb) - 1, max(j0, a - pb) - 1, -1):
                    i = pb + j - a
                    r = ra[i]
                    lw = low[r]
                    v = np.int64(sa[i]) + ((np.int64(1) << lw) >> 1)
                    if lb:
                        st = ustart[lw]
                        s = v & ((np.int64(1) << lw) - 1)
                        c = np.uint64(ucdf[st + s])
                        f = np.uint64(ucdf[st + s + 1]) - c
                    else:
                        st = start[r]
                        s = (v >> lw) - vmin[r]
                        if s < 0 or s >= nsym[r]:
                            s = nsym[r]
                        c = np.uint64(cdf[st + s])
                        f = np.uint64(cdf[st + s + 1]) - c
                    xi = x[j - j0]
                    if (xi >> renorm) >= f:
                        g = j // W - g0
                        w = wp[g] - 1
                        buf[w] = np.uint32(xi & _LO32)
                        wp[g] = w
                        xi = xi >> _U32
                    qq = xi // f
                    x[j - j0] = (qq << p_bits) + (xi - qq * f) + c
        heads[j0:j1] = x
        first[g0:g1] = wp
    lens = np.empty(n_blocks, np.int64)
    dst = np.zeros(n_blocks + 1, np.int64)
    for g in range(n_blocks):
        lens[g] = min(n_lanes, (g + 1) * W) * steps - first[g]
        dst[g + 1] = dst[g] + lens[g]
    words = np.empty(dst[n_blocks], np.uint32)
    for g in prange(n_blocks):
        words[dst[g] : dst[g + 1]] = buf[first[g] : first[g] + lens[g]]
    return words, lens, heads


_encode_split_par, _encode_split_ser = _variants(_encode_split)


def encode_split(parts, split, N: int, precision: int, width: int = BLOCK,
                 x0: int = LOWER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`encode` of ``parts`` [(int32 sym, int32 row, model)], rows in range: those under ``split.base`` as they
    are, those under ``split`` as their high parts then their low bits (`Split.split`), read in place."""
    syms, rows, sizes, lowbits = [], [], [], []
    for sym, row, m in parts:
        for lb in (0, 1) if m is split else (0,):
            syms.append(sym)
            rows.append(row)
            sizes.append(int(sym.size))
            lowbits.append(lb)
    n, N = sum(sizes), int(N)
    if not 1 <= N <= n:
        raise ValueError("need 1 <= lanes <= symbols")
    offs = np.array([0, *itertools.accumulate(sizes)], np.int64)
    u = split.uniform
    W = int(width)
    serial, per = _split(n, -(-N // W), N)
    kernel = _encode_split_ser if serial else _encode_split_par
    # `parts` keeps the arrays alive through the call
    return kernel(_addresses(syms), _addresses(rows), offs, np.array(lowbits, np.uint8), split.base.cdf, split.start,
                  split.vmin, split.nsym, split.low, u.cdf, u.start, N, int(precision), per, W, np.uint64(x0))


def _decode(words, gend, rpos, x, err, row, cdf, start, vmin, nsym, lut, precision, lut_bits, n_lanes, pos0, out, mark, per_task, W):
    """Escapes are marked in ``mark`` (0 in ``out``), or an error when ``mark`` is empty."""
    n = row.size
    n_rows = nsym.size
    n_blocks = gend.size
    end = pos0 + n
    t0 = pos0 // n_lanes
    t1 = (end - 1) // n_lanes
    has_esc = mark.size > 0
    p_bits = np.uint64(precision)
    slot_mask = (np.uint64(1) << p_bits) - np.uint64(1)
    lut_shift = np.uint64(precision - lut_bits)
    for k in prange((n_blocks + per_task - 1) // per_task):
        g0 = k * per_task
        g1 = min(n_blocks, g0 + per_task)
        j0 = g0 * W
        j1 = min(n_lanes, g1 * W)
        xs = x[j0:j1].copy()
        rp = rpos[g0:g1].copy()
        ge = gend[g0:g1]
        bad = err[g0:g1].copy()
        for t in range(t0, t1 + 1):
            pb = t * n_lanes
            for j in range(max(j0, pos0 - pb), min(j1, end - pb)):
                i = pb + j - pos0
                r = np.int64(row[i])
                if r < 0 or r >= n_rows:
                    bad[j // W - g0] = 1
                    r = 0 if r < 0 else n_rows - 1
                xi = xs[j - j0]
                slot = xi & slot_mask
                b = np.int64(slot >> lut_shift)
                lo = np.int64(lut[r, b])
                hi = np.int64(lut[r, b + 1])
                st = start[r]
                while lo < hi:
                    mid = (lo + hi + 1) >> 1
                    if np.uint64(cdf[st + mid]) <= slot:
                        lo = mid
                    else:
                        hi = mid - 1
                c = np.uint64(cdf[st + lo])
                f = np.uint64(cdf[st + lo + 1]) - c
                xi = f * (xi >> p_bits) + slot - c
                if xi < _LOWER:
                    g = j // W - g0
                    w = rp[g]
                    if w < ge[g]:
                        xi = (xi << _U32) | np.uint64(words[w])
                        rp[g] = w + 1
                    else:
                        bad[g] = 1
                xs[j - j0] = xi
                if lo == nsym[r]:
                    out[i] = 0
                    if has_esc:
                        mark[i] = 1
                    else:
                        bad[j // W - g0] = 1
                else:
                    out[i] = vmin[r] + lo
        x[j0:j1] = xs
        rpos[g0:g1] = rp
        err[g0:g1] = bad


_decode_par, _decode_ser = _variants(_decode)


@njit(cache=True, nogil=True)
def _escaped(e, r, vmin, nsym):
    """Value of escape offset ``e`` under row ``r``, or ``2**31`` (an error) outside int32."""
    v = vmin[r] + e + (nsym[r] if e >= 0 else 0)
    return v if -(1 << 31) <= v < 1 << 31 else 1 << 31


@njit(cache=True, nogil=True)
def _substitute(out, mark, row, vmin, nsym, escapes, cursor):
    """New escape cursor; -1 if the escapes run out, -2 if a value leaves int32."""
    n_rows = nsym.size
    for i in range(mark.size):
        if mark[i]:
            if cursor >= escapes.size:
                return -1
            r = min(max(np.int64(row[i]), 0), n_rows - 1)  # bad rows are flagged by `_decode`
            v = _escaped(escapes[cursor], r, vmin, nsym)
            if v == 1 << 31:
                return -2
            out[i] = v
            cursor += 1
    return cursor


@njit(cache=True, nogil=True)
def _open(words, bw, heads, N, W):
    """``(rpos, gend, x, status)``; status 1: bad block sizes, 2: a state below ``2**32``."""
    G = bw.size
    rpos = np.empty(G, np.int64)
    gend = np.empty(G, np.int64)
    x = np.empty(N, np.uint64)
    if G != (N + W - 1) // W or heads.size != N:
        return rpos, gend, x, 1
    base = 0
    for g in range(G):
        if bw[g] < 0 or bw[g] > words.size - base:
            return rpos, gend, x, 1
        rpos[g] = base
        base += bw[g]
        gend[g] = base
    if base != words.size:
        return rpos, gend, x, 1
    status = 0
    for j in range(N):
        x[j] = heads[j]
        if x[j] < _LOWER:
            status = 2
    return rpos, gend, x, status


@njit(cache=True, nogil=True)
def _check(x, rpos, gend, err, x0):
    if x[0] != x0:
        return False
    for j in range(1, x.size):
        if x[j] != _LOWER:
            return False
    for g in range(rpos.size):
        if rpos[g] != gend[g] or err[g]:
            return False
    return True


# One-lane fast path: same bytes and checks as the general path.
@njit(cache=True, nogil=True)
def _step(x, r, cdf, start, lut, p_bits, slot_mask, lut_shift):
    slot = x & slot_mask
    b = np.int64(slot >> lut_shift)
    lo = np.int64(lut[r, b])
    hi = np.int64(lut[r, b + 1])
    st = start[r]
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if np.uint64(cdf[st + mid]) <= slot:
            lo = mid
        else:
            hi = mid - 1
    c = np.uint64(cdf[st + lo])
    f = np.uint64(cdf[st + lo + 1]) - c
    return lo, f * (x >> p_bits) + slot - c


@njit(cache=True, nogil=True)
def _count_escapes(sym, row, vmin, nsym, end):
    """Escapes among the first ``end`` symbols, -1 on a bad row."""
    n_rows = nsym.size
    ne = 0
    for i in range(end):
        r = row[i]
        if r < 0 or r >= n_rows:
            return -1
        s = np.int64(sym[i]) - vmin[r]
        if s < 0 or s >= nsym[r]:
            ne += 1
    return ne


@njit(cache=True, nogil=True)
def _encode_lane(sym, row, cdf, start, vmin, nsym, precision, x, buf, stop):
    """``(final state, first word, escapes)`` of one lane from state ``x``, its words at the
    end of ``buf``; escapes -1 on a bad row. With ``stop``, escapes are only detected: coding
    stops at the first one met, with escapes 1 (also at a bad row it checks ahead). Coding goes
    backwards and, with each coded symbol, checks one from the front (almost free: the coding
    loop is latency-bound), so an escape stops it after at most ``n / 2`` coded symbols."""
    n = sym.size
    n_rows = nsym.size
    w = n
    ne = 0
    front = 0  # with stop: symbols before it are checked
    p_bits = np.uint64(precision)
    renorm = np.uint64(64 - precision)
    for i in range(n - 1, -1, -1):
        if stop and front < i:
            r = row[front]
            bad = np.uint32(r) >= np.uint32(n_rows)
            r = min(max(r, 0), n_rows - 1)
            if bad | (np.uint64(np.int64(sym[front]) - vmin[r]) >= np.uint64(nsym[r])):
                return x, w, 1
            front += 1
        r = row[i]
        if r < 0 or r >= n_rows:
            return x, w, -1
        st = start[r]
        s = np.int64(sym[i]) - vmin[r]
        if s < 0 or s >= nsym[r]:
            if stop:
                return x, w, 1
            s = nsym[r]
            ne += 1
        c = np.uint64(cdf[st + s])
        f = np.uint64(cdf[st + s + 1]) - c
        if (x >> renorm) >= f:
            w -= 1
            buf[w] = np.uint32(x & _LO32)
            x = x >> _U32
        q = x // f
        x = (q << p_bits) + (x - q * f) + c
    return x, w, ne


@njit(cache=True, nogil=True)
def encode_one(sym, row, cdf, start, vmin, nsym, precision):
    """uint8 stream of one part on one lane, as the general path writes it; empty on a bad row.

    The lane's initial state depends on the escapes: coding starts as if there were none
    and, once it detects an escape, collects them all and starts over."""
    n = sym.size
    buf = np.empty(n, np.uint32)
    x, w, ne = _encode_lane(sym, row, cdf, start, vmin, nsym, precision, _LOWER, buf, True)
    if ne < 0:
        return np.empty(0, np.uint8)
    blob = np.zeros(0, np.uint8)
    if ne:
        ne = _count_escapes(sym, row, vmin, nsym, n)
        if ne < 0:
            return np.empty(0, np.uint8)
        esc = np.empty(ne, np.int64)
        e = 0
        for i in range(n):
            r = row[i]
            s = np.int64(sym[i]) - vmin[r]
            if s < 0 or s >= nsym[r]:
                esc[e] = s if s < 0 else s - nsym[r]
                e += 1
        blob = _pack_escapes(esc)
        x0 = _LOWER + np.uint64(crc32(blob, 0, blob.size))
        x, w, ne = _encode_lane(sym, row, cdf, start, vmin, nsym, precision, x0, buf, False)
    k = head_len(x)
    nb = k + 4 * (n - w)
    out = np.empty(20 + blob.size + nb, np.uint8)
    o = put_varint(out, 0, (nb << 2) | (1 if ne else 0))
    if ne:
        o = put_varint(out, o, ne - 1)
        out[o : o + blob.size] = blob
        o += blob.size
    for b in range(k):
        out[o + b] = (x >> np.uint64(8 * b)) & np.uint64(0xFF)
    o += k
    for i in range(w, n):
        v = np.int64(buf[i])
        for b in range(4):
            out[o + b] = (v >> (8 * b)) & 0xFF
        o += 4
    return out[:o]


# One-lane decoder state, int64[7]: _X and _X0 hold uint64 bits; _WP, _WEND are byte offsets.
_X, _WP, _WEND, _X0, _EC, _NE, _ERR = range(7)


@njit(cache=True, nogil=True)
def _parse_one(buf, st):
    """``(status, end, escapes)``: status 1 one-lane stream, 0 another stream, -1 where
    `read_stream` raises."""
    size = buf.size
    esc = np.zeros(0, np.int64)
    h, pos = get_varint(buf, 0)
    if h < 0:
        return -1, 0, esc
    if h == 0 or h & 2:
        return 0, 0, esc
    nb = h >> 2
    if nb < 5:
        return -1, 0, esc
    x0 = _LOWER
    if h & 1:
        e1, pos = get_varint(buf, pos)
        if e1 < 0:
            return -1, 0, esc
        kpos = pos
        status, k, pos = _escapes_at(buf, pos, e1)
        if status:
            return -1, 0, esc
        status, esc, pos = _read_escapes(buf, pos, e1 + 1, k)
        if status:
            return -1, 0, esc
        x0 = _LOWER + np.uint64(crc32(buf, kpos, pos))  # order byte and payload are adjacent
    if nb > size - pos:
        return -1, 0, esc
    k = 5 + (nb - 5) % 4
    if buf[pos + k - 1] == 0:  # non-canonical state
        return -1, 0, esc
    x = np.uint64(0)
    for b in range(k):
        x |= np.uint64(buf[pos + b]) << np.uint64(8 * b)
    st[_X] = np.int64(x)
    st[_WP] = pos + k
    st[_WEND] = pos + nb
    st[_X0] = np.int64(x0)
    st[_EC] = 0
    st[_NE] = esc.size
    st[_ERR] = 0
    return 1, pos + nb, esc


@njit(cache=True, nogil=True)
def _run_one(buf, st, esc, row, cdf, start, vmin, nsym, lut, precision, lut_bits, out):
    n_rows = nsym.size
    p_bits = np.uint64(precision)
    slot_mask = (np.uint64(1) << p_bits) - np.uint64(1)
    lut_shift = np.uint64(precision - lut_bits)
    x = np.uint64(st[_X])
    wp = st[_WP]
    wend = st[_WEND]
    ec = st[_EC]
    ne = st[_NE]
    bad = st[_ERR]
    for i in range(row.size):
        r = np.int64(row[i])
        if r < 0 or r >= n_rows:
            bad = 1
            r = 0 if r < 0 else n_rows - 1
        lo, x = _step(x, r, cdf, start, lut, p_bits, slot_mask, lut_shift)
        if x < _LOWER:
            if wp < wend:
                v = np.uint64(buf[wp]) | (np.uint64(buf[wp + 1]) << np.uint64(8))
                v |= (np.uint64(buf[wp + 2]) << np.uint64(16)) | (np.uint64(buf[wp + 3]) << np.uint64(24))
                x = (x << _U32) | v
                wp += 4
            else:
                bad = 1
        if lo == nsym[r]:
            v = 1 << 31
            if ec < ne:
                v = _escaped(esc[ec], r, vmin, nsym)
                ec += 1
            if v == 1 << 31:
                out[i] = 0
                bad = 1
            else:
                out[i] = v
        else:
            out[i] = vmin[r] + lo
    st[_X] = np.int64(x)
    st[_WP] = wp
    st[_EC] = ec
    st[_ERR] = bad


@njit(cache=True, nogil=True)
def _done_one(st):
    return st[_X] == st[_X0] and st[_WP] == st[_WEND] and st[_EC] == st[_NE] and st[_ERR] == 0


@njit(cache=True, nogil=True)
def decode_one(buf, off, row, cdf, start, vmin, nsym, lut, precision, lut_bits):
    """``(values, status)``: 1 decoded exactly, 0 not a one-lane stream, -1 invalid."""
    if off < 0 or off > buf.size:
        return np.empty(0, np.int32), -1
    buf = buf[off:]
    st = np.empty(7, np.int64)
    status, _, esc = _parse_one(buf, st)
    if status != 1:
        return np.empty(0, np.int32), status
    out = np.empty(row.size, np.int32)
    _run_one(buf, st, esc, row, cdf, start, vmin, nsym, lut, precision, lut_bits, out)
    return out, 1 if _done_one(st) else -1


class Decode:
    """One stream's decoder state, carried across `decode` calls."""

    def __init__(self, words, block_words, escapes, heads, N: int, device=None, width: int = BLOCK,
                 x0: int = LOWER):
        self.words = np.ascontiguousarray(words, np.uint32)
        self.W = int(width)
        self.escapes = np.ascontiguousarray(escapes, np.int64)
        self.x0 = np.uint64(x0)
        self.N = N = int(N)
        if N < 1:
            raise ValueError("malformed lcrans stream (block sizes)")
        bw = np.ascontiguousarray(block_words, np.int64)
        heads = np.ascontiguousarray(heads, np.uint64)
        self.rpos, self.gend, self.x, status = _open(self.words, bw, heads, N, self.W)
        if status == 1:
            raise ValueError("malformed lcrans stream (block sizes)")
        if status == 2:
            raise ValueError("malformed lcrans stream (lane state below 2**32)")
        self.err = np.zeros(bw.size, np.uint8)
        self.cursor = 0
        self.esc_err = False
        self._no_mark = np.zeros(0, np.uint8)

    def decode(self, row: np.ndarray, tables, pos0: int, out: np.ndarray | None = None) -> np.ndarray:
        """int32 values of positions ``[pos0, pos0 + row.size)``, into ``out`` if given."""
        n = row.size
        out = np.empty(n, np.int32) if out is None else out
        if n == 0:
            return out
        E = self.escapes.size
        mark = np.zeros(n, np.uint8) if E else self._no_mark
        serial, per = _split(n, self.err.size, self.N)
        (_decode_ser if serial else _decode_par)(
            self.words, self.gend, self.rpos, self.x, self.err, row, tables.cdf, tables.start,
            tables.vmin, tables.nsym, tables.lut, int(tables.precision), int(tables.lut_bits),
            self.N, int(pos0), out, mark, per, self.W,
        )  # fmt: skip
        if E:
            self.cursor = _substitute(out, mark, row, tables.vmin, tables.nsym, self.escapes, self.cursor)
            if self.cursor < 0:
                self.esc_err = True
                self.cursor = E
        return out

    def ok(self) -> bool:
        return bool(
            self.cursor == self.escapes.size
            and not self.esc_err
            and _check(self.x, self.rpos, self.gend, self.err, self.x0)
        )

    check = ok


class DecodeOne:
    """`Decode` for a one-lane stream, over a private copy of its bytes."""

    def __init__(self, data: np.ndarray, st: np.ndarray, esc: np.ndarray):
        self.data, self.st, self.esc = data, st, esc

    @classmethod
    def open(cls, buf: np.ndarray, offset: int):
        """``(decoder, status)`` for ``buf[offset:]``; status as `_parse_one`."""
        if not 0 <= offset <= buf.size:
            return None, -1
        buf = buf[offset:]
        st = np.empty(7, np.int64)
        status, end, esc = _parse_one(buf, st)
        if status != 1:
            return None, status
        return cls(buf[:end].copy(), st, esc), 1

    def decode(self, row: np.ndarray, tables, pos0: int, out: np.ndarray | None = None) -> np.ndarray:
        """int32 values of the next ``row.size`` positions (``pos0`` ignored)."""
        out = np.empty(row.size, np.int32) if out is None else out
        _run_one(
            self.data, self.st, self.esc, row, tables.cdf, tables.start, tables.vmin, tables.nsym,
            tables.lut, tables.precision, tables.lut_bits, out,
        )  # fmt: skip
        return out

    def ok(self) -> bool:
        return bool(_done_one(self.st))

    check = ok
