"""The Triton backend against a pure-Python big-int reference of the README
coder (exact word order), on random `Model.from_pmf` tables. Runs in the Triton
interpreter without CUDA (see conftest.py), so sizes stay small."""

from math import log2

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from lcrans import Model, cpu, gpu  # noqa: E402
from lcrans.format import pack_escapes  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no Triton device")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BLOCK = 32
LOWER = 1 << 32
LOG2_LUT = [int(round(log2(1 + m / 256) * 65536)) for m in range(256)]


# ---------------------------------------------------------------- tables
def make_tables(seed: int, P: int, n_rows: int = 5, max_nsym: int = 12):
    """Random skewed `Model.from_pmf` rows; row 0 is escape-only (f == 2**P)."""
    rng = np.random.default_rng(seed)
    nsym = [0] + rng.integers(1, min(max_nsym, (1 << P) - 1) + 1, n_rows - 1).tolist()
    return Model.from_pmf(
        rng.random((n_rows, max_nsym)) ** 4 + 1e-3,
        rng.integers(-20, 20, n_rows),
        nsym=nsym,
        escape=rng.random(n_rows) ** 4 + 1e-3,
        precision=P,
    )


def make_symbols(seed: int, tables, n: int):
    """Values mostly in range, some escapes (outside the row range)."""
    rng = np.random.default_rng(seed)
    row = rng.integers(0, tables.n_rows, n).astype(np.int32)
    lo = tables.vmin[row].astype(np.int64)
    sym = lo + rng.integers(-2, tables.nsym[row].astype(np.int64) + 2)
    big = rng.random(n) < 0.03
    sym[big] = rng.integers(-(2**31), 2**31 - 1, int(big.sum()))
    return sym.astype(np.int32), row


# ---------------------------------------------------------------- reference
def ref_slots(sym, row, t):
    """[(c, f)], escape offsets, cost_fp_sum."""
    P = t.precision
    out, esc, cost = [], [], 0
    for v, r in zip(sym.tolist(), row.tolist()):
        st, ns = int(t.start[r]), int(t.nsym[r])
        s = v - int(t.vmin[r])
        if not 0 <= s < ns:
            esc.append(s if s < 0 else s - ns)
            s = ns
        c = int(t.cdf[st + s])
        f = int(t.cdf[st + s + 1]) - c
        e = f.bit_length() - 1
        m = ((f << 8) >> e) & 255
        cost += (P << 16) - ((e << 16) + LOG2_LUT[m])
        out.append((c, f))
    return out, esc, cost


def x0_of(escapes) -> int:
    """Lane 0's initial state: 2**32 plus the escapes' CRC."""
    return pack_escapes(np.asarray(escapes, np.int64))[1]


def ref_encode(cf, P, N, x0=LOWER):
    """README encoder, lane 0 from ``x0``: (words uint32, block_words int64, heads uint64)."""
    n = len(cf)
    T = -(-n // N)
    x = [x0] + [LOWER] * (N - 1)
    emitted = []  # (step, lane, word)
    for t in range(T - 1, -1, -1):
        for j in range(N):
            p = t * N + j
            if p >= n:
                continue
            c, f = cf[p]
            if x[j] >= f << (64 - P):
                emitted.append((t, j, x[j] & 0xFFFFFFFF))
                x[j] >>= 32
            x[j] = ((x[j] // f) << P) + (x[j] % f) + c
            assert LOWER <= x[j] < 1 << 64
    words, bw = [], []
    for g in range(-(-N // BLOCK)):
        lanes = range(g * BLOCK, min(N, (g + 1) * BLOCK))
        blk = [w for _t, _j, w in sorted(e for e in emitted if e[1] in lanes)]
        words += blk
        bw.append(len(blk))
    return np.asarray(words, np.uint32), np.asarray(bw, np.int64), np.asarray(x, np.uint64)


def ref_decode(words, bw, heads, parts, N, escapes, x0=LOWER):
    """README decoder over parts [(row, tables)]; returns concatenated values."""
    G = len(bw)
    base = np.concatenate([[0], np.cumsum(bw)[:-1]]).astype(int)
    rpos = [0] * G
    x = [int(h) for h in heads]
    ei = 0
    rows = [(int(r), t) for row, t in parts for r in row]
    T = -(-len(rows) // N)
    vals = [None] * len(rows)
    for t in range(T):
        for j in range(N):
            p = t * N + j
            if p >= len(rows):
                continue
            r, tb = rows[p]
            P, st, ns = tb.precision, int(tb.start[r]), int(tb.nsym[r])
            cdf = [int(v) for v in tb.cdf[st : st + ns + 2]]
            slot = x[j] & ((1 << P) - 1)
            s = max(i for i in range(ns + 1) if cdf[i] <= slot)
            c, f = cdf[s], cdf[s + 1] - cdf[s]
            x[j] = f * (x[j] >> P) + slot - c
            if x[j] < LOWER:
                g = j // BLOCK
                x[j] = (x[j] << 32) | int(words[base[g] + rpos[g]])
                rpos[g] += 1
            vals[p] = int(tb.vmin[r]) + s if s < ns else (r, tb)
    for p, v in enumerate(vals):
        if isinstance(v, tuple):
            r, tb = v
            e = int(escapes[ei])
            vals[p] = int(tb.vmin[r]) + e + (int(tb.nsym[r]) if e >= 0 else 0)
            ei += 1
    assert x[0] == x0 and all(v == LOWER for v in x[1:]) and rpos == list(bw) and ei == len(escapes)
    return np.asarray(vals, np.int32)


def dev(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def gpu_prepare(sym, row, t):
    return gpu.prepare([(dev(sym), dev(row), t)], len(sym))


def gpu_encode(sym, row, t, N):
    _, _, esc, cf = gpu_prepare(sym, row, t)
    return gpu.encode(cf, N, t.precision, x0=x0_of(esc))


def gpu_decode(words, bw, heads, escapes, N, parts, x0=None):
    """Decode parts [(row, tables)] in order (lane 0 to end at ``x0``, by default that of
    ``escapes``); (values, ok)."""
    x0 = x0_of(escapes) if x0 is None else x0
    d = gpu.Decode(words, bw, np.asarray(escapes, np.int64), heads, N, device=DEV, x0=x0)
    out, pos = [], 0
    for row, t in parts:
        out.append(d.decode(dev(row), t, pos).cpu().numpy())
        pos += len(row)
    return np.concatenate(out), d.ok()


# ---------------------------------------------------------------- tests
@pytest.mark.parametrize("P", [8, 16, 24])
def test_prepare_matches_reference(P):
    t = make_tables(P, P)
    sym, row = make_symbols(1, t, 300)
    cost, n_bad, esc, _ = gpu_prepare(sym, row, t)
    _, want_esc, want_cost = ref_slots(sym, row, t)
    assert n_bad == 0 and cost == want_cost
    assert esc.dtype == np.int64 and esc.tolist() == want_esc
    assert want_esc and (row == 0).any()  # escapes, and f == 2**P slots
    row[[5, 77, 78]] = [t.n_rows, -1, 2**31 - 1]
    assert gpu_prepare(sym, row, t)[1] == 3


class _Launches:
    """A kernel whose launches are counted."""

    def __init__(self, kernel):
        self.kernel, self.n = kernel, 0

    def __getitem__(self, grid):
        self.n += 1
        return self.kernel[grid]


def scattered_parts(sizes):
    """Device and host parts of ``sizes`` under two models, at device addresses in no
    particular order (later parts below earlier ones, strided sources copied)."""
    ts = [make_tables(3, 16), make_tables(4, 12)]
    pool = torch.empty(sum(sizes), dtype=torch.int32, device=DEV)  # sliced back to front
    parts, host, end = [], [], pool.numel()
    for k, size in enumerate(sizes):
        t = ts[k % 2]
        sym, row = make_symbols(10 + k, t, size)
        s = pool[end - size : end] if k % 3 else dev(np.repeat(sym, 2))[::2]
        end -= size if k % 3 else 0
        s.copy_(dev(sym))
        parts.append((s, dev(row), t))
        host.append((sym, row, t))
    return parts, host


@pytest.mark.parametrize(
    "sizes, limit, launches",
    [
        ([5, 0, 1024, 1, 1023, 1025, 0, 3000, 2048, 7, 2049, 600], None, 1),
        ([5, 0, 1024, 1, 1023, 1025, 0, 3000, 2048, 7, 2049, 600], 100, 10),
        ([0, 3000, 2049], None, 2),  # up to _ESC_PARTS: a launch per part
        ([0, 3000, 2049], 0, 1),
        ([4097], 0, 1),
        ([(k * 397) % 1500 for k in range(150)], None, 1),  # the part search loops 3 times
    ],
)
def test_prepare_many_parts_one_escape_launch(monkeypatch, sizes, limit, launches):
    """Parts of every size around the slot kernel's 1024-symbol programs
    (empty ones too), under two models, at addresses in no particular order
    (later parts below earlier ones, strided sources copied): past
    ``gpu._ESC_PARTS`` parts (or ``limit``) the escapes of all of them are
    compacted by one launch, else by one per part (their offsets computed on
    the device: low words only, all of them fit in int32); equal to the numba backend's either way. Past ``gpu._ESC_SPEC``
    escapes (0 here) only: up to it, none (see the next test)."""
    monkeypatch.setattr(gpu, "_ESC_SPEC", 0)
    if limit is not None:
        monkeypatch.setattr(gpu, "_ESC_PARTS", limit)
    parts, host = scattered_parts(sizes)
    n = sum(sizes)
    count = _Launches(gpu._esc_kernel)
    monkeypatch.setattr(gpu, "_esc_kernel", count)
    cost, bad, esc, cf = gpu.prepare(parts, n)
    want = cpu.prepare(host, n)
    assert count.n == launches and len(want[2]) > 3
    assert (cost, bad) == want[:2]
    assert esc.tolist() == want[2].tolist()
    assert np.array_equal(cf.cpu().numpy(), want[3])


@pytest.mark.parametrize("extra", [-1, 0, 1, 1000])
@pytest.mark.parametrize("sizes", [[5, 0, 1024, 1, 1023, 1025, 0, 3000, 2048, 7, 2049, 600], [4097], [70, 3]])
def test_prepare_claimed_escapes(monkeypatch, sizes, extra):
    """Up to ``gpu._ESC_SPEC`` escapes, the programs claim their offsets in no particular
    order and prepare's one copy fetches them with the sums: no compaction launch, the
    host restores the stream order; one past, the compaction. Equal to the numba
    backend's either way."""
    parts, host = scattered_parts(sizes)
    n = sum(sizes)
    want = cpu.prepare(host, n)
    E = len(want[2])
    assert E > 3
    monkeypatch.setattr(gpu, "_ESC_SPEC", E + extra)
    count = _Launches(gpu._esc_kernel)
    monkeypatch.setattr(gpu, "_esc_kernel", count)
    cost, bad, esc, cf = gpu.prepare(parts, n)
    assert (count.n == 0) == (extra >= 0)
    assert (cost, bad) == want[:2]
    assert esc.dtype == np.int64 and esc.tolist() == want[2].tolist()
    assert np.array_equal(cf.cpu().numpy(), want[3])


@pytest.mark.parametrize("spec", [0, None])
@pytest.mark.parametrize("sizes, launches", [([3000], 2), ([0, 3000, 2049], 4), ([700, 0, 1500, 90, 2049], 2)])
def test_prepare_wide_escape_offsets(monkeypatch, sizes, launches, spec):
    """Escape offsets past int32 (values at the int32 extremes, rows of either sign of
    ``vmin``): past ``gpu._ESC_SPEC`` (``spec`` 0) the compaction fetches their high words
    too, one more launch per part (or for all parts), and the offsets equal the numba
    backend's; up to it (``spec`` None: all claimed), no compaction."""
    parts, host = scattered_parts(sizes)
    for (s, r, t), (hs, hr, _) in zip(parts, host):
        if s.numel():
            k = np.arange(0, s.numel(), 97)
            hs[k] = np.where(t.vmin[hr[k]] < 0, 2**31 - 1, -(2**31))
            hs[k[1::2]] = np.where(t.vmin[hr[k[1::2]]] > 0, -(2**31), 2**31 - 1)
            s.copy_(dev(hs))
    n = sum(sizes)
    want = cpu.prepare(host, n)
    assert (np.abs(want[2]) >= 2**31).sum() > 4
    monkeypatch.setattr(gpu, "_ESC_SPEC", len(want[2]) if spec is None else spec)
    count = _Launches(gpu._esc_kernel)
    monkeypatch.setattr(gpu, "_esc_kernel", count)
    cost, bad, esc, cf = gpu.prepare(parts, n)
    assert count.n == (0 if spec is None else launches)
    assert (cost, bad) == want[:2]
    assert esc.dtype == np.int64 and esc.tolist() == want[2].tolist()
    assert np.array_equal(cf.cpu().numpy(), want[3])


@pytest.mark.parametrize("P", [8, 16, 24])
@pytest.mark.parametrize("N", [1, 5, 32, 33, 70])
def test_encode_bit_exact_and_round_trip(P, N):
    t = make_tables(P, P)
    n = N * 3 + 7 if N > 1 else 37  # partial last step
    sym, row = make_symbols(N + P, t, n)
    cf, esc, _ = ref_slots(sym, row, t)
    want_w, want_bw, want_h = ref_encode(cf, P, N, x0_of(esc))
    words, bw, heads = gpu_encode(sym, row, t, N)
    assert words.dtype == np.uint32 and bw.dtype == np.int64 and heads.dtype == np.uint64
    np.testing.assert_array_equal(bw, want_bw)
    np.testing.assert_array_equal(words, want_w)
    np.testing.assert_array_equal(heads, want_h)
    assert np.array_equal(ref_decode(words, bw, heads, [(row, t)], N, esc, x0_of(esc)), sym)
    got, ok = gpu_decode(words, bw, heads, esc, N, [(row, t)])
    assert ok
    np.testing.assert_array_equal(got, sym)


def test_encode_single_step_and_full_lanes():
    t = make_tables(3, 16)
    sym, row = make_symbols(4, t, 33)
    cf, esc, _ = ref_slots(sym, row, t)
    words, bw, heads = gpu_encode(sym, row, t, 33)  # N == n: one step
    want_w, want_bw, want_h = ref_encode(cf, 16, 33, x0_of(esc))
    np.testing.assert_array_equal(words, want_w)
    np.testing.assert_array_equal(bw, want_bw)
    np.testing.assert_array_equal(heads, want_h)


@pytest.mark.parametrize("P", [8, 16, 24])
@pytest.mark.parametrize("N", [1, 5, 33, 70])
def test_decode_reference_stream_multipart(P, N):
    ta, tb = make_tables(10 + P, P), make_tables(20 + P, P, n_rows=3)
    n = 4 * N + 11
    rng = np.random.default_rng(N)
    cut = sorted(rng.choice(np.arange(1, n), size=2, replace=False).tolist())
    if N > 5:  # a cut mid-step and mid-block
        cut[0] = N + 17
    sym_a, row_a = make_symbols(1, ta, cut[0])
    sym_b, row_b = make_symbols(2, tb, cut[1] - cut[0])
    sym_c, row_c = make_symbols(3, ta, n - cut[1])
    parts = [(row_a, ta), (row_b, tb), (row_c, ta)]
    cf, esc = [], []
    for s, (r, t) in zip((sym_a, sym_b, sym_c), parts):
        c, e, _ = ref_slots(s, r, t)
        cf += c
        esc += e
    assert esc, "the test wants escapes"
    words, bw, heads = ref_encode(cf, P, N, x0_of(esc))
    got, ok = gpu_decode(words, bw, heads, esc, N, parts)
    assert ok
    np.testing.assert_array_equal(got, np.concatenate([sym_a, sym_b, sym_c]))


def _stream(P=16, N=33, n=150, seed=7):
    t = make_tables(seed, P)
    sym, row = make_symbols(seed, t, n)
    cf, esc, _ = ref_slots(sym, row, t)
    words, bw, heads = ref_encode(cf, P, N, x0_of(esc))
    return t, sym, row, esc, words, bw, heads, N


def test_corrupt_words_flagged():
    t, sym, row, esc, words, bw, heads, N = _stream()
    base = np.concatenate([[0], np.cumsum(bw)[:-1]])
    for g in range(len(bw)):  # a renormalization word of every block
        bad = words.copy()
        bad[base[g] + bw[g] - 3] ^= 0x80000001
        _, ok = gpu_decode(bad, bw, heads, esc, N, [(row, t)])
        assert not ok
    for j in (0, 32):  # a lane state of every block
        bad = heads.copy()
        bad[j] ^= np.uint64(1 << 33)
        _, ok = gpu_decode(words, bw, bad, esc, N, [(row, t)])
        assert not ok
    rng = np.random.default_rng(0)  # garbage (states kept >= 2**32)
    bad = rng.integers(0, 2**32, words.size, dtype=np.uint64).astype(np.uint32)
    junk = rng.integers(1 << 32, 2**63, N, dtype=np.uint64)
    _, ok = gpu_decode(bad, bw, junk, esc, N, [(row, t)])
    assert not ok


def test_overrun_flagged_not_crash():
    t, sym, row, esc, words, bw, heads, N = _stream()
    # Decoding more symbols than were coded reads past the blocks' ends.
    more = np.concatenate([row, row, row])
    _, ok = gpu_decode(words, bw, heads, esc, N, [(more, t)])
    assert not ok
    # Fewer: words and escapes are left over.
    _, ok = gpu_decode(words, bw, heads, esc, N, [(row[:-40], t)])
    assert not ok


def test_bad_block_words_raise():
    t, sym, row, esc, words, bw, heads, N = _stream()
    for bad_bw in (bw[:-1], bw + 1, np.where(np.arange(bw.size) == 0, -1, bw)):
        for be in (gpu, cpu):
            with pytest.raises(ValueError):
                be.Decode(words, bad_bw, esc, heads, N, device=DEV, x0=x0_of(esc))
    low = heads.copy()
    low[5] = (1 << 32) - 1  # a lane state below 2**32
    for bad_heads in (heads[:-1], low):
        for be in (gpu, cpu):
            with pytest.raises(ValueError):
                be.Decode(words, bw, esc, bad_heads, N, device=DEV, x0=x0_of(esc))


@pytest.mark.parametrize("bad_row", [-1, 5, 2**31 - 1])
def test_out_of_range_row_flagged(bad_row):
    t, sym, row, esc, words, bw, heads, N = _stream()
    row = row.copy()
    row[40] = bad_row
    _, ok = gpu_decode(words, bw, heads, esc, N, [(row, t)])
    assert not ok


def _both_decode(words, bw, heads, escapes, N, parts, x0):
    """``ok`` of the numba and Triton decoders."""
    c = cpu.Decode(words, bw, np.asarray(escapes, np.int64), heads, N, x0=x0)
    pos = 0
    for row, t in parts:
        c.decode(row, t, pos)
        pos += len(row)
    return c.ok(), gpu_decode(words, bw, heads, escapes, N, parts, x0)[1]


def test_escape_mismatch_flagged():
    """Escapes run out or are left over, lane 0's end state differs from the CRC's (one
    value changed), or a value leaves int32: flagged by both backends."""
    t, sym, row, esc, words, bw, heads, N = _stream()
    assert esc
    x0 = x0_of(esc)
    got, ok = gpu_decode(words, bw, heads, esc, N, [(row, t)])
    assert ok and np.array_equal(got, sym)
    assert _both_decode(words, bw, heads, esc, N, [(row, t)], x0) == (True, True)
    for wrong in ([], esc[:-1], esc + [5]):
        assert _both_decode(words, bw, heads, wrong, N, [(row, t)], x0) == (False, False)
    assert _both_decode(words, bw, heads, esc, N, [(row, t)], x0 + 1) == (False, False)
    r = int(row[[i for i, v in enumerate(sym) if not 0 <= v - t.vmin[row[i]] < t.nsym[row[i]]][0]])
    lo, hi = int(t.vmin[r]), int(t.vmin[r] + t.nsym[r])
    # the first value leaves int32; x0 as coded, so the lanes end right and only the value fails
    for e in (2**33 - 2, -(2**33) + 1, 2**31 - hi, -(2**31) - lo - 1):
        assert _both_decode(words, bw, heads, [e] + esc[1:], N, [(row, t)], x0) == (False, False)
    for e in (2**31 - hi - 1, -(2**31) - lo):  # INT32_MAX, INT32_MIN: fine
        assert _both_decode(words, bw, heads, [e] + esc[1:], N, [(row, t)], x0) == (True, True)


@pytest.mark.parametrize("N", [1, 3, 33])
def test_escapes_at_the_int32_edges(N):
    """Every escaped value round-trips on both backends, INT32_MIN and INT32_MAX included,
    under rows at the edges of int32 and rows without regular symbols."""
    lo, hi = -(2**31), 2**31 - 1
    m = Model.from_pmf(
        np.ones((5, 4)), [lo, hi - 3, 0, lo, -7], nsym=[4, 4, 0, 0, 1], escape=[1e-3, 1e-3, 1.0, 1.0, 0.5], precision=16
    )
    vals = [lo, lo + 1, lo + 3, lo + 4, lo + 5, -1, 0, 1, hi - 4, hi - 3, hi - 1, hi]
    row = np.repeat(np.arange(5, dtype=np.int32), len(vals))
    sym = np.tile(np.array(vals, np.int32), 5)
    cf, esc, _ = ref_slots(sym, row, m)
    assert min(esc) == -(2**32) + 4 and max(esc) == 2**32 - 1  # row 2: vmin 0, nsym 0; row 3 at lo, nsym 0
    words, bw, heads = gpu_encode(sym, row, m, N)
    want = ref_encode(cf, 16, N, x0_of(esc))
    for a, b in zip((words, bw, heads), want):
        np.testing.assert_array_equal(a, b)
    got, ok = gpu_decode(words, bw, heads, esc, N, [(row, m)])
    assert ok and np.array_equal(got, sym)
    c = cpu.Decode(words, bw, np.asarray(esc, np.int64), heads, N, x0=x0_of(esc))
    assert np.array_equal(c.decode(row, m, 0), sym) and c.ok()


def test_empty_part_and_state_persistence():
    t, sym, row, esc, words, bw, heads, N = _stream()
    d = gpu.Decode(words, bw, np.asarray(esc, np.int64), heads, N, device=DEV, x0=x0_of(esc))
    out, pos = [], 0
    for k in (0, 1, 31, 0, 2, 45, len(sym)):  # one-symbol and empty calls
        k = min(k, len(sym) - pos)
        out.append(d.decode(dev(row[pos : pos + k]), t, pos).cpu().numpy())
        pos += k
    assert pos == len(sym) and d.ok()
    np.testing.assert_array_equal(np.concatenate(out), sym)


@pytest.mark.parametrize("N, n, pos0", [(1, 12, 2**31 - 12), (1, 12, 2**31 - 11), (1, 12, 2**31 - 4), (32, 256, 2**31 - 64)])
def test_decode_at_global_offset_past_int32(N, n, pos0):
    """A later part of a > 2**31-symbol stream: Triton passes runtime ints
    as i32 when they fit, so pos0 + n must not wrap. pos0 keeps every symbol
    on its pos0 = 0 lane (N divides it, or N = 1)."""
    t, sym, row, esc, words, bw, heads, _ = _stream(N=N, n=n)
    c = cpu.Decode(words, bw, np.asarray(esc, np.int64), heads, N, x0=x0_of(esc))
    want = c.decode(row, t, pos0)
    assert c.ok() and np.array_equal(want, sym)
    g = gpu.Decode(words, bw, np.asarray(esc, np.int64), heads, N, device=DEV, x0=x0_of(esc))
    got = g.decode(dev(row), t, pos0).cpu().numpy()
    assert g.ok()
    np.testing.assert_array_equal(got, sym)
