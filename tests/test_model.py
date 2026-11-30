import heapq
import math

import numpy as np
import pytest

from lcrans import Model, gaussian, laplace, scale_grid
from lcrans.format import cost_fp
from lcrans.model import _TAIL_MARGIN, _div, _quantize


def _rows_ok(m: Model) -> None:
    total = 1 << m.precision
    for r in range(m.n_rows):
        row = m.cdf[m.start[r] : m.start[r] + m.nsym[r] + 2].astype(np.int64)
        assert row[0] == 0 and row[-1] == total
        assert np.all(np.diff(row) >= 1)
        b = m.lut_bits
        marks = np.arange((1 << b) + 1) << (m.precision - b)
        want = np.minimum(np.searchsorted(row, marks, side="right") - 1, m.nsym[r])
        assert np.array_equal(m.lut[r], want)
        cost = m.cost[m.start[r] : m.start[r] + m.nsym[r] + 2]
        assert np.array_equal(cost, np.r_[cost_fp(np.diff(row), m.precision), 0])


def _lr(w: np.ndarray, total: int) -> np.ndarray:
    """LATEC-style floor + largest-remainder quantization of one row."""
    scaled = w / w.sum() * total
    floor = np.floor(scaled)
    f = np.maximum(floor.astype(np.int64), 1)
    frac = scaled - floor
    diff = total - int(f.sum())
    if diff > 0:
        bulk, rem = divmod(diff, len(w))
        f += bulk
        f[np.argsort(-frac, kind="stable")[:rem]] += 1
    elif diff < 0:
        need = -diff
        give = np.flatnonzero(f > 1)
        order = give[np.argsort(frac[give], kind="stable")]
        avail = f[order] - 1
        cum = np.cumsum(avail)
        f[order] -= np.clip(need - (cum - avail), 0, avail)
    return f


def _greedy(w: np.ndarray, total: int) -> np.ndarray:
    """Exact optimum: one unit at a time to the best marginal gain."""
    p = w / w.sum()
    f = np.ones(len(p), np.int64)
    heap = [(-pi * math.log(2.0), i) for i, pi in enumerate(p)]
    heapq.heapify(heap)
    for _ in range(total - len(p)):
        _, i = heapq.heappop(heap)
        f[i] += 1
        heapq.heappush(heap, (-p[i] * math.log1p(1 / f[i]), i))
    return f


def _kl(w, f, total):
    p = w / w.sum()
    m = p > 0
    return float(np.sum(p[m] * np.log2(p[m] * total / f[m])))


def test_quantizer_beats_largest_remainder_and_is_optimal():
    rng = np.random.default_rng(0)
    for trial in range(240):
        width = int(rng.integers(2, 80))
        total = 1 << int(rng.integers(7, 13))
        kind = trial % 4
        if kind == 0:
            w = rng.dirichlet(np.full(width, 0.3))
        elif kind == 1:  # peaked, geometric tail
            w = np.exp(-np.arange(width) * rng.uniform(0.2, 4.0))
        elif kind == 2:  # sparse with zeros
            w = rng.random(width) * (rng.random(width) < 0.3)
            w[0] += 1e-3
        else:  # one dominant symbol
            w = np.r_[1.0, rng.random(width - 1) * 1e-4]
        f = np.diff(_quantize(w, np.array([width - 1]), total))
        assert f.sum() == total and f.min() >= 1
        kl = _kl(w, f, total)
        assert kl <= _kl(w, _lr(w, total), total) + 1e-12
        assert kl <= _kl(w, _greedy(w, total), total) + 1e-12


def test_quantizer_rows_independent_and_deterministic():
    rng = np.random.default_rng(1)
    w = rng.random((5, 30))
    ns = np.array([30, 0, 7, 29, 1])
    pmf_model = Model.from_pmf(w, np.arange(5) - 3, nsym=ns, escape=0.01, precision=10)
    _rows_ok(pmf_model)
    assert pmf_model.nsym.tolist() == ns.tolist()
    assert pmf_model.vmin.tolist() == [-3, -2, -1, 0, 1]
    for r in range(5):
        alone = Model.from_pmf(w[r], r - 3, nsym=ns[r], escape=0.01, precision=10)
        a = pmf_model.cdf[pmf_model.start[r] : pmf_model.start[r] + ns[r] + 2]
        assert np.array_equal(a, alone.cdf)
    again = Model.from_pmf(w, np.arange(5) - 3, nsym=ns, escape=0.01, precision=10)
    assert np.array_equal(again.cdf, pmf_model.cdf)


def test_from_pmf_ignores_padding_and_validates():
    w = np.array([[1.0, 2.0, np.nan], [3.0, np.inf, -1.0]])
    m = Model.from_pmf(w, nsym=[2, 1], precision=8)
    _rows_ok(m)
    bad = [
        dict(pmf=[[1.0, -1.0]]),
        dict(pmf=[[1.0, np.nan]]),
        dict(pmf=[[0.0, 0.0]]),  # no weight at all (escape 0)
        dict(pmf=[[1.0, 1.0]], precision=0),
        dict(pmf=[[1.0, 1.0]], precision=31),
        dict(pmf=[[1.0] * 4], precision=2),  # 4 + 1 slots > 2**2
        dict(pmf=[[1.0]], nsym=[2]),
        dict(pmf=[[1.0, 1.0]], vmin=2**31 - 1),  # value 2**31 does not fit int32
        dict(pmf=[[1.0]], vmin=0.5),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            Model.from_pmf(**kw)
    m = Model.from_pmf([[1.0]], vmin=2**31 - 1, nsym=1)  # last int32 value fits
    assert m.vmin[0] == 2**31 - 1


def test_div_is_exact():
    """The quantizer's division (float estimate, integer fix-up) is ``//``
    over its whole domain: numerators to 2**31 * 2**31 + 2**30, any divisor."""
    rng = np.random.default_rng(0)
    top = 2**62 + 2**30
    nums = [0, 1, top, top - 1, 2**53, 2**53 + 1, 2**62] + [int(v) for v in rng.integers(0, top, 2000)]
    dens = [1, 2, 3, 2**31, 2**31 - 1, 2**53 + 1] + [int(v) for v in rng.integers(1, 2**31, 200)]
    dens += [int(v) for v in rng.integers(1, 2**62, 50)]
    for d in dens:
        inv = 1.0 / d
        for a in nums[:: 1 if d < 2**31 + 1 else 40]:
            assert _div(np.int64(a), np.int64(d), inv) == a // d, (a, d)


def test_from_pmf_full_rows_match_padded():
    """Full rows (every nsym = L) take a no-mask path: same tables as rows
    built with explicit padding."""
    w = np.random.default_rng(1).random((5, 37))
    full = Model.from_pmf(w, escape=0.01, precision=16)
    pad = np.concatenate([w, np.full((5, 3), 7.0)], 1)
    padded = Model.from_pmf(pad, nsym=37, escape=0.01, precision=16)
    assert np.array_equal(full.cdf, padded.cdf)


@pytest.mark.parametrize("family", [laplace, gaussian])
@pytest.mark.parametrize("precision", [1, 8, 16, 24, 30])
def test_families_tables_and_support(family, precision):
    scales = scale_grid()
    m = family(scales, precision=precision)
    _rows_ok(m)
    assert m.precision == precision and m.lut_bits == min(precision, 12)
    assert np.array_equal(m.vmin, -(m.nsym // 2)) and np.all(m.nsym % 2 == 1)
    big_q = (lambda x, s: 0.5 * math.erfc(x / (s * math.sqrt(2)))) if family is gaussian else (
        lambda x, s: 0.5 * math.exp(-x / s)
    )
    t = 2.0 ** -(precision + _TAIL_MARGIN)
    cap = ((1 << precision) - 2) // 2
    for s, R in zip(scales, m.nsym // 2):
        R = int(R)
        pr = big_q(R - 0.5, s) - big_q(R + 0.5, s) if R else 1 - 2 * big_q(0.5, s)
        assert R == 0 or pr >= t
        if R < cap:
            assert big_q(R + 0.5, s) - big_q(R + 1.5, s) < t * (1 + 1e-9)


def test_families_shape_and_cap():
    m = laplace([1e-3, 1.0, 1e6], precision=24, max_symbols=101)
    assert m.nsym.tolist()[0] == 1 and m.nsym[2] == 101
    # p(0) of a tiny scale is ~1: the escape still gets one unit
    assert m.cdf[m.start[0] + 1] == (1 << 24) - 1
    g = gaussian(np.array([2.0]), precision=16)
    probs = np.diff(g.cdf.astype(np.int64)) / 2**16
    center = probs[g.nsym[0] // 2]
    assert center == pytest.approx(math.erf(0.5 / (2 * math.sqrt(2))), rel=1e-3)
    for bad in ([0.0], [-1.0], [np.nan], []):
        with pytest.raises(ValueError):
            laplace(bad)
    with pytest.raises(ValueError):
        gaussian([1.0], max_symbols=0)
    assert np.allclose(scale_grid(), np.geomspace(0.11, 256.0, 64))


def test_index_nearest_in_log_scale_numpy_and_torch():
    grid = scale_grid()
    m = laplace(grid, precision=12)
    rng = np.random.default_rng(3)
    s = np.r_[np.exp(rng.uniform(-4, 7, 2000)), grid, m._bounds, 0.0, 1e30]
    idx = m.index(s)
    assert idx.dtype == np.int32
    ref = np.argmin(np.abs(np.log(np.maximum(s, 1e-300))[:, None] - np.log(grid)[None, :]), axis=1)
    near = np.abs(np.log(np.maximum(s, 1e-300))[:, None] - np.log(m._bounds)[None, :]).min(1) < 1e-6
    assert np.array_equal(idx[~near], ref[~near])
    assert np.array_equal(m.index(grid), np.arange(64))
    torch = pytest.importorskip("torch")
    for dt in (torch.float32, torch.float64):
        ti = m.index(torch.tensor(s, dtype=dt))
        assert ti.dtype == torch.int32
        assert np.array_equal(ti.numpy(), m.index(np.asarray(s, np.float32 if dt == torch.float32 else np.float64)))
    with pytest.raises(ValueError):
        Model.from_pmf([[1.0, 2.0]]).index([1.0])


def test_device_tables():
    torch = pytest.importorskip("torch")
    t = laplace(scale_grid(n=7), precision=16)
    d = t.device_tables("cpu")
    assert t.device_tables("cpu") is d
    assert d["lut"].shape == (7 * ((1 << 12) + 1),) and d["lut"].dtype == torch.int32
    assert d["start"].dtype == torch.int64 and np.array_equal(d["cdf"].numpy(), t.cdf)
    assert "cost" not in d  # decoder tables only: the cost table is the encoder's
    assert t.device_tables("cpu", encode=True) is d
    assert np.array_equal(d["cost"].numpy(), t.cost)


def test_serial_and_threaded_builders_agree():
    """Small tables (and single rows) build on the calling thread; the tables
    are the same either way, and a row does not depend on the others."""
    from lcrans import model as M

    rng = np.random.default_rng(3)
    w = rng.random((5, 300)) ** 4
    ns = np.full(5, 299)
    ends = np.cumsum(ns + 1)
    flat = np.concatenate([w[r, :300] for r in range(5)])
    starts = ends - (ns + 1)
    pi, ps = np.empty(len(flat), np.int64), np.empty(len(flat), np.int64)
    M._float_rows_par(flat, starts, ends, pi)
    M._float_rows_ser(flat, starts, ends, ps)
    assert np.array_equal(pi, ps)
    for total in (1 << 12, 1 << 24):
        a = np.empty(int(ends[-1]) + 5, np.int64)
        b = np.empty_like(a)
        assert M._quantize_rows_par(pi, starts, ends, total, M._L_TAB, a).all()
        assert M._quantize_rows_ser(pi, starts, ends, total, M._L_TAB, b).all()
        assert np.array_equal(a, b)
    full = Model.from_pmf(w, 0, precision=24)
    for r in range(5):
        one = Model.from_pmf(w[r : r + 1], 0, precision=24)
        assert np.array_equal(one.cdf, full.cdf[full.start[r] : full.start[r] + full.nsym[r] + 2])
        assert np.array_equal(one.lut[0], full.lut[r])


def test_constructor_validates_integer_tables():
    m = Model([0, 100, 256, 0, 256], [3, -7], [1, 0], 8)  # two rows, the second escape-only
    _rows_ok(m)
    assert m.vmin.tolist() == [3, -7] and m.nsym.tolist() == [1, 0]
    bad = [
        ([0, 100, 100, 256], [0], [2], 8),  # a zero-frequency slot
        ([0, 100, 200, 300], [0], [2], 8),  # ends above 2**P
        ([0, 200, 100, 256], [0], [2], 8),  # not increasing
        ([1, 100, 256], [0], [1], 8),  # does not start at 0
        ([0, 256, 0, 255], [0, 0], [0, 0], 8),  # second row ends short
        ([[0, 100, 256]], [0], [1], 8),  # 2-D
        ([0, 100, 256], [0], [2], 8),  # lengths inconsistent
        ([0, 100, 256], [0], [1], 31),  # precision out of range
        ([0, 100, 256], [2**31 - 1], [2], 8),
        ([0.0, 100.0, 256.0], [0], [1], 8),
    ]
    for args in bad:
        with pytest.raises(ValueError):
            Model(*args)


def test_quantize_huge_weights_fast_and_proportional():
    m = Model.from_pmf([1e308, 1e308, 1e307], precision=24)  # the row sum overflows float64
    f = np.diff(m.cdf.astype(np.int64))
    assert f[3] == 1 and f[0] == f[1] and abs(f[0] / f[2] - 10) < 1e-4
    # power-of-two row scaling is exact: tables are unchanged for ordinary weights
    w = np.random.default_rng(2).random(50)
    assert np.array_equal(Model.from_pmf(w * 2.0**600, precision=20).cdf, Model.from_pmf(w, precision=20).cdf)


def test_families_accept_huge_scales():
    for family in (laplace, gaussian):  # the support bound exceeds 2**63
        for scales in ([1.0, 1e19], [1e300]):
            m = family(scales, precision=16)
            _rows_ok(m)
            assert m.nsym[-1] == 1  # every bin is below the cut: all mass escapes


def _frozen_cases(precision: int):
    """Weight tables covering the quantizer's paths: random, peaked, sparse,
    dominant, tied and LATEC-like symmetric windows, ragged rows, escapes."""
    rng = np.random.default_rng(precision)
    width = min(300, (1 << precision) - 2)
    rows = 16
    ns = rng.integers(0, width + 1, rows)
    ns[:3] = (0, 1, width)
    esc = rng.random(rows) * (rng.random(rows) < 0.5)
    esc[ns == 0] = 1.0  # escape-only rows need some weight
    x = np.arange(width)
    lam = rng.uniform(0.01, 4.0, (rows, 1))
    yield dict(pmf=rng.random((rows, width)), nsym=ns, escape=esc)
    yield dict(pmf=np.exp(-x * lam), nsym=ns, escape=esc)
    sparse = rng.random((rows, width)) * (rng.random((rows, width)) < 0.2)
    sparse[:, 0] += 1e-3
    yield dict(pmf=sparse, nsym=ns, escape=esc)
    yield dict(pmf=np.c_[np.ones(rows), rng.random((rows, width - 1)) * 1e-6], escape=1e-9)
    yield dict(pmf=np.ones((rows, width)), nsym=ns, escape=esc)  # all ties
    yield dict(pmf=np.exp(-np.abs(x - width // 2) // 2 * lam), escape=1e-3)  # tied pairs
    # LATEC-like: Laplace bins on a symmetric window, a marker slot, mixtures.
    span = min(255, ((1 << precision) - 4) // 2)
    q = np.arange(-span, span + 1) * 2.0
    b = np.geomspace(0.05, 2000.0, 24)[:, None]
    tail = lambda t: 0.5 * np.exp(-np.abs(t) / b)  # noqa: E731
    cdf = lambda t: np.where(t < 0, tail(t), 1 - tail(t))  # noqa: E731
    lap = cdf(q + 1) - cdf(q - 1)
    for d, mix in ((0, 0.0), (8, 0.05), (16, 0.45)):
        w = (1 - mix) * lap + mix * lap[np.minimum(np.arange(len(b)) + d, len(b) - 1)]
        yield dict(pmf=np.c_[w.max(1) * 1e-9, w], vmin=-span - 1)
        yield dict(pmf=np.c_[np.full(len(b), 0.02), w * 0.98 / w.sum(1, keepdims=True)])
    yield dict(pmf=np.r_[1.0, np.zeros(width - 1)], escape=0.0)


_FROZEN = {  # integer-only builders: the same digests on every platform
    8: "4f49421187e1eeb7",
    16: "eee9831ca9838fc9",
    24: "b48f1b8cf1cd2528",
    30: "b4d9150e977cc9ba",
}


@pytest.mark.parametrize("precision", sorted(_FROZEN))
def test_from_pmf_tables_frozen(precision):
    """The quantizer's output is part of every stream: any change to it, even a
    tie broken differently, must be deliberate."""
    import hashlib

    h = hashlib.sha256()
    for kw in _frozen_cases(precision):
        m = Model.from_pmf(precision=precision, **kw)
        _rows_ok(m)
        h.update(m.nsym.tobytes() + m.vmin.tobytes() + m.cdf.tobytes())
    for family in (laplace, gaussian):
        h.update(family(scale_grid(0.05, 2000.0, 16), precision=precision).cdf.tobytes())
    assert h.hexdigest()[:16] == _FROZEN[precision]


def test_flat_laplace_support_and_floor():
    """flat_laplace: |v| <= floor(span b) + min_span (capped), the eps uniform
    part spread over every slot: the far tail keeps ~eps / (2R + 2)."""
    from lcrans import flat_laplace

    scales = np.array([0.03, 1.0, 7.5, 300.0])
    for eps, span, min_span, P in ((2.0**-16, 176, 16, 24), (2.0**-8, 3.5, 0, 20), (0.0, 0, 2, 12)):
        m = flat_laplace(scales, eps=eps, span=span, min_span=min_span, precision=P, max_symbols=1 << 14)
        _rows_ok(m)
        cap = min(((1 << 14) - 1) // 2, ((1 << P) - 2) // 2)
        R = np.minimum(cap, np.floor(span * scales).astype(np.int64) + min_span)
        assert np.array_equal(m.nsym, 2 * R + 1) and np.array_equal(m.vmin, -R)
        for r in range(len(scales)):
            f = np.diff(m.cdf[m.start[r] : m.start[r] + m.nsym[r] + 2].astype(np.int64))
            floor = eps / (2 * R[r] + 2) * 2**P
            assert f.min() >= max(1, int(floor * 0.99))
            assert abs(f[0] - f[-2]) <= 1  # symmetric up to the quantizer's tie breaks
    for bad in (dict(eps=1.0), dict(eps=-0.1), dict(span=-1), dict(min_span=0.5), dict(min_span=-1)):
        with pytest.raises(ValueError):
            flat_laplace([1.0], **bad)


def test_flat_laplace_codes_outliers_cheaply():
    """Laplace data with 1% far outliers (up to 100 b): the wide support codes
    them in far fewer bits than a plain laplace row's escapes."""
    from lcrans import encode, flat_laplace

    rng = np.random.default_rng(5)
    n, b = 200_000, 4.0
    sym = np.round(rng.laplace(0, b, n)).astype(np.int32)
    out = rng.random(n) < 0.01
    sym[out] = rng.integers(-100 * b, 100 * b, out.sum())
    idx = np.zeros(n, np.int32)
    plain = len(encode(sym, idx, laplace([b])))
    flat = len(encode(sym, idx, flat_laplace([b])))
    assert flat < 0.99 * plain  # measured 1.8% smaller (5.4% when escapes took 32 bits)
    clean = np.round(rng.laplace(0, b, n)).astype(np.int32)  # no outliers: eps costs ~1.44 eps bit/symbol
    assert len(encode(clean, idx, flat_laplace([b]))) <= len(encode(clean, idx, laplace([b]))) * 1.001


@pytest.mark.parametrize("precision", [16, 24])
def test_flat_laplace_tables_frozen(precision):
    import hashlib

    from lcrans import flat_laplace

    m = flat_laplace(scale_grid(0.05, 2000.0, 16), precision=precision)
    assert hashlib.sha256(m.cdf.tobytes() + m.nsym.tobytes()).hexdigest()[:16] == _FLAT_FROZEN[precision]


_FLAT_FROZEN = {16: "882da3047037d2e2", 24: "9f699b9e73e6f29f"}


@pytest.mark.parametrize("precision", [10, 12, 16, 20])
def test_flat_laplace_low_precision_rate(precision):
    """The slots' floor of 2**-P each must not swamp the row: on clean Laplace data a
    flat row costs at most ~0.3% more than the plain one (once +146% at P = 10)."""
    from lcrans import encode, flat_laplace

    rng = np.random.default_rng(precision)
    for b in (0.3, 4.0, 50.0, 200.0):
        sym = np.round(rng.laplace(0, b, 100_000)).astype(np.int32)
        idx = np.zeros(sym.size, np.int32)
        m = flat_laplace([b], precision=precision)
        assert int(m.nsym[0]) + 1 <= max(2.0**-16, 2.0**-8) * 2**precision or \
            m.nsym[0] == laplace([b], precision=precision).nsym[0]
        flat = len(encode(sym, idx, m))
        assert flat <= len(encode(sym, idx, laplace([b], precision=precision))) * 1.005


def test_index_kernel_matches_searchsorted_and_torch():
    """The numba `index` kernels (serial and threaded) equal np.searchsorted and
    torch.bucketize bit for bit, including NaN, infinities, zeros and the bounds."""
    from lcrans import model as M

    m = laplace(scale_grid(), precision=12)
    b = m._bounds
    rng = np.random.default_rng(11)
    special = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1e-45, 3.4e38], np.float32)
    for n in (1, 5, 3000, M._INDEX_PAR + 7):
        s = np.exp(rng.uniform(-4, 7, n)).astype(np.float32)
        if n > 200:
            s[: len(special)] = special
            s[10 : 10 + len(b)] = b
            s[100 : 100 + len(b)] = np.nextafter(b, np.float32(np.inf))
        ref = np.searchsorted(b, s, side="left").astype(np.int32)
        got = m.index(s.reshape(1, -1))
        assert got.dtype == np.int32 and got.shape == (1, n) and np.array_equal(got[0], ref)
        assert np.array_equal(m.index(s[::-1])[::-1], ref)  # strided input
    assert m.index(np.float32(1.0)) == np.searchsorted(b, np.float32(1.0))
    assert m.index(np.zeros((0, 3))).shape == (0, 3)
    torch = pytest.importorskip("torch")
    assert np.array_equal(m.index(torch.from_numpy(s)).numpy(), ref)


def test_from_pmf_accepts_torch():
    torch = pytest.importorskip("torch")
    w = torch.rand(4, 9, dtype=torch.float32, requires_grad=True)
    ref = Model.from_pmf(w.detach().numpy(), vmin=-4, nsym=[9, 8, 7, 9], escape=1e-3, precision=16)
    m = Model.from_pmf(w, vmin=torch.tensor(-4), nsym=torch.tensor([9, 8, 7, 9]), escape=torch.tensor(1e-3),
                       precision=16)
    assert np.array_equal(m.cdf, ref.cdf) and np.array_equal(m.vmin, ref.vmin)
    Model.from_pmf(w.to(torch.bfloat16), precision=12)


def test_from_cdf_compressai_layout():
    """Padded (rows, L) quantized CDFs with per-row lengths and offsets, as in
    CompressAI's ``_quantized_cdf``, ``_cdf_length``, ``_offset``."""
    ref = Model.from_pmf(np.random.default_rng(2).random((5, 20)), vmin=[-3, -9, 0, 2, -1],
                         nsym=[20, 3, 11, 1, 0], escape=1e-4, precision=16)
    lens = ref.nsym.astype(np.int64) + 2
    tab = np.zeros((5, 25), np.int32)
    for r in range(5):
        tab[r, : lens[r]] = ref.cdf[ref.start[r] : ref.start[r] + lens[r]]
    m = Model.from_cdf(tab, lens, ref.vmin)
    assert np.array_equal(m.cdf, ref.cdf) and np.array_equal(m.nsym, ref.nsym) and np.array_equal(m.vmin, ref.vmin)
    one = Model.from_cdf(tab[1, : lens[1]], offset=-9)
    assert one.n_rows == 1 and np.array_equal(one.cdf, ref.cdf[ref.start[1] : ref.start[1] + lens[1]])
    g = laplace(scale_grid(n=4), precision=14)
    rows = [g.cdf[g.start[r] : g.start[r] + g.nsym[r] + 2] for r in range(4)]
    tab2 = np.zeros((4, max(map(len, rows))), np.int64)
    for r, row in enumerate(rows):
        tab2[r, : len(row)] = row
    g2 = Model.from_cdf(tab2, [len(r) for r in rows], g.vmin, precision=14, scales=g.scales)
    assert np.array_equal(g2.cdf, g.cdf) and np.array_equal(g2.index(g.scales), np.arange(4))
    torch = pytest.importorskip("torch")
    mt = Model.from_cdf(torch.from_numpy(tab), torch.from_numpy(lens), torch.from_numpy(ref.vmin))
    assert np.array_equal(mt.cdf, ref.cdf)
    for bad in (dict(cdf=tab.astype(np.float64)), dict(lengths=np.full(5, 1)), dict(lengths=np.full(5, 26)),
                dict(precision=15)):
        args = dict(cdf=tab, lengths=lens, offset=ref.vmin, precision=16) | bad
        with pytest.raises(ValueError):
            Model.from_cdf(args.pop("cdf"), **args)


def test_bits_matches_stream_payload():
    """`Model.bits` is the exact information content: a one-lane stream is that plus
    its final state and header bytes."""
    from lcrans import encode

    m = laplace(scale_grid(), precision=24)
    rng = np.random.default_rng(4)
    s = np.exp(rng.uniform(np.log(0.11), np.log(64.0), 200_000))
    y = np.round(rng.laplace(0, s)).astype(np.int32)
    y[:300] = rng.integers(10**6, 10**8, 300)
    idx = m.index(s)
    bits = m.bits(y, idx)
    slot = y.astype(np.int64) - m.vmin[idx]
    slot = np.where((slot < 0) | (slot >= m.nsym[idx]), m.nsym[idx], slot) + m.start[idx]
    f = m.cdf[slot + 1].astype(np.int64) - m.cdf[slot]
    d = [int(v) - int(m.vmin[r] + m.nsym[r]) for v, r in zip(y[:300], idx[:300])]  # all above their rows
    esc_bits = min(sum(2 * (e + (1 << k)).bit_length() - k for e in d) for k in range(33))  # Exp-Golomb + side
    assert 300 * 17 < esc_bits < 300 * 32
    ideal = float(np.sum(24 - np.log2(f))) + esc_bits
    assert abs(bits - ideal) < 1e-6 * bits
    data = encode(y, idx, m, lanes=1)
    assert 0 <= len(data) * 8 - bits < 8 * 16
    assert m.bits(y[:0], idx[:0]) == 0.0
    assert m.bits(y.astype(np.int64), idx.astype(np.int64)) == bits
    with pytest.raises(ValueError):
        m.bits(y, np.full(y.size, 64))
    with pytest.raises(ValueError):
        m.bits(y[:5], idx[:4])
    torch = pytest.importorskip("torch")
    assert m.bits(torch.from_numpy(y), torch.from_numpy(idx)) == bits


def test_pickle_drops_device_tables():
    import pickle

    m = laplace(scale_grid(n=8), precision=16)
    torch = pytest.importorskip("torch")
    m.device_tables("cpu")
    m.index(torch.ones(3))
    assert m._dev
    m2 = pickle.loads(pickle.dumps(m))
    assert m2._dev == {} and m._dev
    assert not m2.cdf.flags.writeable and not m2.lut.flags.writeable
    assert np.array_equal(m2.cdf, m.cdf) and np.array_equal(m2.index(m.scales), np.arange(8))


def test_scales_must_match_rows():
    tab = np.array([[0, 30000, 65536, 0], [0, 1000, 64000, 65536]])
    for bad in ([1.0, 2.0, 4.0], [[1.0], [2.0]]):
        with pytest.raises(ValueError):
            Model.from_cdf(tab, [3, 4], [0, -1], scales=bad)
    assert Model.from_cdf(tab, [3, 4], [0, -1], scales=[1.0, 2.0]).index([1.0, 8.0]).tolist() == [0, 1]
