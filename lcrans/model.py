"""Integer coding models: quantized CDF rows plus the decoder's bucket LUT.

Row ``r`` codes ``vmin[r] ..`` in slots ``0 .. nsym[r] - 1`` plus escape slot ``nsym[r]``;
its cdf rises from 0 to ``2**precision``, every slot >= 1. Built with integer math only.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .cpu import _variants, prepare
from . import fixed as _fx
from .format import COST_FRAC, LOG2_LUT, MAX_PRECISION, escape_bits

LUT_BITS = 12
_SERIAL_ENTRIES = 1 << 16
_TAIL_MARGIN = 4
_FLAT_FLOOR = 2.0**-8  # flat_laplace: largest share of the mass its slots' floor may take
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1

class Model:
    """A stack of integer coding rows.

    Build with `Model.from_pmf`, `laplace`, `gaussian`, or ``Model(cdf, vmin, nsym,
    precision)`` (flat ``cdf``, rows back to back; validated). ``lut`` is int32
    ``[rows, 2**B + 1]`` (B = ``lut_bits``): ``lut[r, b]`` is the largest slot whose cdf
    is ``<= b << (P - B)``; ``cost`` is the fixed-point ``-log2`` of each slot's frequency.
    """

    def __init__(self, cdf, vmin, nsym, precision: int, scales=None):
        self.precision = p = _check_precision(precision)
        self.lut_bits = b = min(p, LUT_BITS)
        c, vm, ns = (np.asarray(a) for a in (cdf, vmin, nsym))
        if any(a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) for a in (c, vm, ns)):
            raise ValueError("cdf, vmin and nsym must be 1-D integer arrays")
        ns = ns.astype(np.int64)
        ends = np.cumsum(ns + 2)
        start = ends - (ns + 2)
        if not len(ns) or np.any(ns < 0) or len(vm) != len(ns) or ends[-1] != len(c):
            raise ValueError("inconsistent model tables")
        c = c.astype(np.int64, copy=False)
        lut = np.empty((len(ns), (1 << b) + 1), np.int32)
        cost = np.empty(len(c), np.int32)
        derive = _derive_ser if _serial(len(ns), len(c)) else _derive_par
        if not np.all(derive(c, start, ns, p, b, LOG2_LUT, lut, cost)):
            raise ValueError("every cdf row must rise from 0 to 2**precision, each slot >= 1")
        vm = vm.astype(np.int64)
        if np.any(vm < INT32_MIN) or np.any(vm + ns - 1 > INT32_MAX):
            raise ValueError("row values must fit in int32")
        self.nsym = ns.astype(np.int32)
        self.vmin = vm.astype(np.int32)
        self.cdf = c.astype(np.int32)
        self.n_rows = len(ns)
        self.start = start
        self.lut = lut
        self.cost = cost
        self.scales = None if scales is None else np.asarray(scales, np.float64)
        if self.scales is not None and self.scales.shape != (len(ns),):
            raise ValueError("scales must be 1-D with one scale per row")
        self._bounds = None
        if self.scales is not None and np.all(np.diff(self.scales) > 0):
            mid = np.sqrt(self.scales[1:] * self.scales[:-1])
            self._bounds = mid.astype(np.float32)
        self._dev: dict = {}
        for a in (self.nsym, self.vmin, self.cdf, self.start, self.lut, self.cost):
            a.flags.writeable = False

    @classmethod
    def from_pmf(cls, pmf, vmin=0, *, nsym=None, escape=0.0, precision: int = 24) -> Model:
        """Quantize rows of non-negative weights plus an escape weight to frequencies
        summing to ``2**precision`` (each >= 1), minimizing the KL loss.

        ``pmf`` is ``(rows, L)`` or ``(L,)``; row ``r`` uses its first ``nsym[r]``
        columns (default ``L``). ``vmin``, ``nsym``, ``escape`` broadcast over rows.
        """
        p = _check_precision(precision)
        pmf, vmin, nsym, escape = (_host(a) for a in (pmf, vmin, nsym, escape))
        w = np.asarray(pmf, np.float64)
        if w.ndim == 1:
            w = w[None, :]
        if w.ndim != 2 or w.shape[0] < 1:
            raise ValueError("pmf must be (rows, L) with at least one row")
        rows, width = w.shape
        ns = np.broadcast_to(np.asarray(width if nsym is None else nsym), (rows,))
        vm = np.broadcast_to(np.asarray(vmin), (rows,))
        if not (np.issubdtype(ns.dtype, np.integer) and np.issubdtype(vm.dtype, np.integer)):
            raise ValueError("nsym and vmin must be integers")
        ns, vm = ns.astype(np.int64), vm.astype(np.int64)
        if np.any(ns < 0) or np.any(ns > width):
            raise ValueError("nsym must be in [0, L]")
        k = int(ns.max()) + 1
        wk = np.empty((rows, k), np.float64)
        wk[:, : k - 1] = w[:, : k - 1]
        wk[np.arange(rows), ns] = np.broadcast_to(np.asarray(escape, np.float64), (rows,))
        if int(ns.min()) == k - 1:
            return _build(wk.reshape(-1), ns, vm, p)
        return _build(wk[np.arange(k)[None, :] <= ns[:, None]], ns, vm, p)

    @classmethod
    def from_cdf(cls, cdf, lengths=None, offset=0, *, precision: int = 16, scales=None) -> Model:
        """Rows from quantized CDFs, e.g. CompressAI's ``_quantized_cdf``, ``_cdf_length``,
        ``_offset`` (``precision=16``, its default).

        ``cdf`` is ``(rows, L)`` (or ``(L,)``), padded after each row's ``lengths[r]``
        entries (default ``L``): ``0 .. 2**precision``, one slot per value from ``offset[r]``
        then the escape slot, each >= 1. ``scales`` (increasing) enables `index`, which
        picks the nearest row in log scale, not CompressAI's ``build_indexes`` rule."""
        c = np.asarray(_host(cdf))
        if c.ndim == 1:
            c = c[None, :]
        if c.ndim != 2 or not c.shape[0] or not np.issubdtype(c.dtype, np.integer):
            raise ValueError("cdf must be integer (rows, L) with at least one row")
        rows, width = c.shape
        ln = np.broadcast_to(np.asarray(_host(width if lengths is None else lengths)), (rows,))
        off = np.broadcast_to(np.asarray(_host(offset)), (rows,))
        if not (np.issubdtype(ln.dtype, np.integer) and np.issubdtype(off.dtype, np.integer)):
            raise ValueError("lengths and offset must be integers")
        ln = ln.astype(np.int64)
        if np.any(ln < 2) or np.any(ln > width):
            raise ValueError("lengths must be in [2, L]")
        flat = c[np.arange(width)[None, :] < ln[:, None]]
        return cls(flat, off, ln - 2, precision, scales=None if scales is None else _host(scales))

    def bits(self, symbols, indexes) -> float:
        """Information content in bits of ``symbols`` under rows ``indexes``: the sum of
        ``-log2(f / 2**precision)`` of their slots (float64) plus the escaped values' codes as
        the encoder writes them, i.e. the payload of a stream, which adds about 5 to 7 bytes
        per lane (see FORMAT.md) and a few header bytes (with escapes: their count, order
        and padding).
        CUDA inputs are copied to the host."""
        from .coder import _int32

        sym = _int32(_host(symbols), "symbols", copy=False)
        idx = _int32(_host(indexes), "indexes", self.n_rows, copy=False)
        if sym.shape != idx.shape:
            raise ValueError("symbols and indexes must have the same number of elements")
        kernel = _bits_par if sym.size >= _INDEX_PAR else _bits_ser
        total, esc, bad = kernel(sym, idx, self.cdf, self.start, self.vmin, self.nsym, self.precision)
        if bad:
            raise ValueError(f"{bad} indexes are out of range of their model")
        if esc:  # the escape offsets, for their codes
            total += escape_bits(prepare([(sym, idx, self)], sym.size, slots=False)[2])
        return float(total)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_dev"] = {}  # device tables: rebuilt on demand
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        for a in (self.nsym, self.vmin, self.cdf, self.start, self.lut, self.cost):
            a.flags.writeable = False

    def index(self, scales):
        """Nearest row (log scale) of each scale: int32, same array type and device.

        Float32 comparisons only, so all devices agree."""
        if self._bounds is None:
            raise ValueError("index() needs a model built from increasing scales")
        if type(scales).__module__.startswith("torch"):
            import torch

            dev = scales.device
            key = ("bounds", str(dev))
            b = self._dev.get(key)
            if b is None:
                b = self._dev[key] = torch.from_numpy(self._bounds).to(dev)
            return torch.bucketize(scales.to(torch.float32), b).to(torch.int32)
        x = np.asarray(scales, np.float32)
        if x.ndim == 0:
            return np.searchsorted(self._bounds, x, side="left").astype(np.int32)
        out = np.empty(x.shape, np.int32)
        bucket = _bucket_par if x.size >= _INDEX_PAR else _bucket_ser
        bucket(np.ascontiguousarray(x).reshape(-1), self._bounds, out.reshape(-1))
        return out

    def device_tables(self, device, encode: bool = False) -> dict:
        """Flat torch tables on ``device``: ``{cdf, start, vmin, nsym, lut}`` for decode,
        or with ``encode`` ``{cdf, start, vmin, nsym, cost}``; cached per device, thread-safe.

        The first call per device and set blocks on the upload: call it ahead of a
        decode that must not sync."""
        import torch

        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        key = str(dev)
        t = self._dev.get(key)
        if t is None:
            t = self._dev.setdefault(key, {})
        for name in _ENCODE_TABLES if encode else _DECODE_TABLES:
            if name not in t:
                t.setdefault(name, torch.from_numpy(np.array(getattr(self, name)).reshape(-1)).to(dev))
        return t

    def __repr__(self) -> str:
        return f"Model(rows={self.n_rows}, precision={self.precision}, max_nsym={int(self.nsym.max())})"


_DECODE_TABLES = ("cdf", "start", "vmin", "nsym", "lut")
_ENCODE_TABLES = ("cdf", "start", "vmin", "nsym", "cost")


def _host(a):
    """Torch tensors (any device, with grad) as numpy; anything else unchanged."""
    if type(a).__module__.startswith("torch"):
        a = a.detach().cpu()
        return (a.double() if a.is_floating_point() else a).numpy()
    return a


_INDEX_PAR = 1 << 16  # scales from which `index` runs threaded


def _bucket(x, bounds, out):
    """``np.searchsorted(bounds, x, side="left")`` on float32 (NaN last, like numpy and torch)."""
    n = len(bounds)
    for i in prange(x.size):
        v = x[i]
        if v != v:
            out[i] = n
            continue
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) >> 1
            if bounds[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo


_bucket_par, _bucket_ser = _variants(_bucket)


_BITS_CHUNK = 1 << 14


def _bits(sym, row, cdf, start, vmin, nsym, precision):
    """``(sum of -log2 p over regular and escape slots, escapes, bad rows)``; chunked sums,
    so the result does not depend on the thread count."""
    n = sym.size
    n_rows = nsym.size
    k = (n + _BITS_CHUNK - 1) // _BITS_CHUNK
    part = np.zeros(k, np.float64)
    nesc = np.zeros(k, np.int64)
    nbad = np.zeros(k, np.int64)
    for c in prange(k):
        acc = 0.0
        for i in range(c * _BITS_CHUNK, min(n, (c + 1) * _BITS_CHUNK)):
            r = row[i]
            if r < 0 or r >= n_rows:
                nbad[c] += 1
                continue
            s = np.int64(sym[i]) - vmin[r]
            if s < 0 or s >= nsym[r]:
                s = nsym[r]
                nesc[c] += 1
            acc += precision - math.log2(cdf[start[r] + s + 1] - cdf[start[r] + s])
        part[c] = acc
    total = 0.0
    for c in range(k):
        total += part[c]
    return total, nesc.sum(), nbad.sum()


_bits_par, _bits_ser = _variants(_bits)


def _check_precision(precision) -> int:
    p = int(precision)
    if not 1 <= p <= MAX_PRECISION:
        raise ValueError(f"precision must be in [1, {MAX_PRECISION}]")
    return p


def _serial(rows: int, entries: int) -> bool:
    return rows == 1 or entries < _SERIAL_ENTRIES


def _derive(cdf, start, nsym, p, b, log2_lut, lut, cost):
    """Validate each cdf row and fill its ``lut`` and ``cost``; False per bad row."""
    ok = np.zeros(len(nsym), np.bool_)
    for r in prange(len(nsym)):
        row = cdf[start[r] : start[r] + nsym[r] + 2]
        if row[0] != 0 or row[-1] != 1 << p:
            continue
        valid = True
        for s in range(nsym[r] + 1):
            f = row[s + 1] - row[s]
            if f < 1:
                valid = False
                break
            e = math.frexp(f)[1] - 1
            cost[start[r] + s] = (p << COST_FRAC) - ((e << COST_FRAC) + log2_lut[((f << 8) >> e) & 255])
        if not valid:
            continue
        cost[start[r] + nsym[r] + 1] = 0
        s = 0
        for k in range((1 << b) + 1):
            while s < nsym[r] and row[s + 1] <= k << (p - b):
                s += 1
            lut[r, k] = s
        ok[r] = True
    return ok


_derive_par, _derive_ser = _variants(_derive)


def _build(w: np.ndarray, ns: np.ndarray, vm: np.ndarray, p: int, scales=None) -> Model:
    if np.any(ns + 1 > (1 << p)):
        raise ValueError("nsym + 1 slots do not fit in 2**precision")
    if np.any(vm < INT32_MIN) or np.any(vm + ns - 1 > INT32_MAX):
        raise ValueError("row values must fit in int32")
    exact = w.dtype == object or np.issubdtype(w.dtype, np.integer)
    if not exact and not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    if np.any(w < 0):
        raise ValueError("weights must be finite and non-negative")
    return Model(_quantize(w, ns, 1 << p), vm, ns, p, scales=scales)


# Weights enter the quantizer as int64 rows summing to <= 2**W_BITS; no float decides a frequency.
W_BITS = 31


def _quantize(w: np.ndarray, ns: np.ndarray, total: int) -> np.ndarray:
    """Flat cdf (``ns[r] + 2`` entries per row, 0 to ``total``) of flat weights ``w``."""
    ns = np.asarray(ns, np.int64)
    ends = np.cumsum(ns + 1)
    starts = ends - (ns + 1)
    serial = _serial(len(ns), int(ends[-1]))
    if w.dtype == object or np.issubdtype(w.dtype, np.integer):
        p = _int_rows_py(w, starts, ends)
    else:
        p = np.empty(len(w), np.int64)
        (_float_rows_ser if serial else _float_rows_par)(np.ascontiguousarray(w, np.float64), starts, ends, p)
    cdf = np.empty(int(ends[-1]) + len(ns), np.int64)
    rows = _quantize_rows_ser if serial else _quantize_rows_par
    if not np.all(rows(p, starts, ends, total, _L_TAB, cdf)):
        raise ValueError("every row needs a positive total weight")
    return cdf


def _int_rows_py(w, starts, ends) -> np.ndarray:
    out = np.empty(len(w), np.int64)
    w = np.asarray(w, dtype=object)
    for a, b in zip(starts.tolist(), ends.tolist()):
        row = w[a:b]
        sh = max(0, int(row.sum()).bit_length() - W_BITS)
        out[a:b] = (row >> sh).astype(np.int64)
    return out


def _float_rows(w, starts, ends, out):
    """Float weights to integers per row, exactly (power-of-two scaling, floor)."""
    for r in prange(len(starts)):
        a, b = starts[r], ends[r]
        wmax = 0.0
        for i in range(a, b):
            wmax = max(wmax, w[i])
        if wmax == 0.0:
            for i in range(a, b):
                out[i] = 0
            continue
        e = math.frexp(wmax)[1]
        pre = 0
        while (b - a) > (1 << pre):
            pre += 1
        tot = 0
        for i in range(a, b):
            out[i] = np.int64(math.floor(math.ldexp(w[i], 62 - e))) >> pre
            tot += out[i]
        sh = 0
        while (tot >> sh) > (1 << W_BITS):
            sh += 1
        for i in range(a, b):
            out[i] >>= sh


_float_rows_par, _float_rows_ser = _variants(_float_rows)


def _quantize_rows(p, start, end, total, l_tab, cdf):
    ok = np.zeros(len(start), np.bool_)
    for r in prange(len(start)):
        f = np.empty(end[r] - start[r], np.int64)
        ok[r] = _quantize_row(p[start[r] : end[r]], total, l_tab, f)
        out = cdf[start[r] + r : end[r] + r + 1]
        out[0] = 0
        for i in range(len(f)):
            out[i + 1] = out[i] + f[i]
    return ok


_quantize_rows_par, _quantize_rows_ser = _variants(_quantize_rows)

L_BITS = 61
_L_TAB = np.array([0] + [_fx.ln(f + 1, f) >> (_fx.Q - L_BITS) for f in range(1, 1 << 12)], np.int64)
_NO_LOSS = np.int64(2**63 - 1)


@njit(cache=True, nogil=True)
def _lf(f, l_tab):
    """``ln(1 + 1/f) * 2**L_BITS`` (integer)."""
    if f < len(l_tab):
        return l_tab[f]
    d = np.int64(2 * f + 1)
    v = (np.int64(1) << L_BITS) // d
    if d < (1 << 20):
        v += (np.int64(1) << L_BITS) // (3 * d * d * d)
    return 2 * v


@njit(cache=True, nogil=True)
def _gain(p, f, l_tab):
    """Integer ``p * ln(1 + 1/f)``: the gain of raising ``f`` to ``f + 1``."""
    lf = _lf(f, l_tab)
    return p * (lf >> 30) + ((p * (lf & ((1 << 30) - 1))) >> 30)


@njit(cache=True, nogil=True)
def _div(a, d, inv):
    """Exact ``a // d`` (``0 <= a < 2**63 - 2**33``), guided by the float ``inv = 1 / d``."""
    q = np.int64(a * inv)
    r = a - q * d
    while r < 0:
        q -= 1
        r += d
    while r >= d:
        q += 1
        r -= d
    return q


@njit(cache=True, nogil=True)
def _quantize_row(p, total, l_tab, f):
    """KL-optimal frequencies ``f >= 1`` summing to ``total``, deterministic; False if no weight."""
    n = len(p)
    psum = np.int64(0)
    for i in range(n):
        psum += p[i]
    if psum <= 0:
        return False
    half = psum >> 1
    inv = 1.0 / psum

    act = np.empty(n, np.int64)
    f_lo = np.empty(n, np.int64)
    f_hi = np.empty(n, np.int64)
    f_mid = np.empty(n, np.int64)
    fixed = 0
    na = 0
    hi_m = 2 * np.int64(total)
    for i in range(n):
        f[i] = 1
        f2 = max(np.int64(1), (p[i] * hi_m + half) // psum)
        if f2 == 1:
            fixed += 1
        else:
            act[na], f_lo[na], f_hi[na] = i, 1, f2
            na += 1
    lo, hi = np.int64(0), hi_m
    while na and hi - lo > 1:
        mid = (lo + hi) >> 1
        tot = fixed
        for j in range(na):
            f_mid[j] = max(np.int64(1), _div(p[act[j]] * mid + half, psum, inv))
            tot += f_mid[j]
        if tot <= total:
            lo = mid
            f_lo[:na] = f_mid[:na]
            if tot == total:
                break
        else:
            hi = mid
            f_hi[:na] = f_mid[:na]
        k = 0
        for j in range(na):
            if f_lo[j] == f_hi[j]:
                f[act[j]] = f_lo[j]
                fixed += f_lo[j]
            else:
                act[k], f_lo[k], f_hi[k] = act[j], f_lo[j], f_hi[j]
                k += 1
        na = k
    for j in range(na):
        f[act[j]] = f_lo[j]

    need = total - f.sum()
    while need >= n:
        f += 1
        need -= n
    up = np.empty(n, np.int64)
    down = np.empty(n, np.int64)
    for i in range(n):
        up[i] = _gain(p[i], f[i], l_tab)
    bumped = np.zeros(n, np.bool_)
    if need > 0:
        cut = np.partition(up, n - need)[n - need]
        ties = need
        for i in range(n):
            ties -= up[i] > cut
        for i in range(n):
            if up[i] > cut or (up[i] == cut and ties > 0):
                ties -= up[i] == cut
                bumped[i] = True
                f[i] += 1
                down[i] = up[i]
                up[i] = _gain(p[i], f[i], l_tab)
    for i in range(n):
        if not bumped[i]:
            down[i] = _gain(p[i], f[i] - 1, l_tab) if f[i] > 1 else _NO_LOSS

    gainers = np.empty(n, np.int64)
    losers = np.empty(n, np.int64)
    while True:
        dmin, umax = _NO_LOSS, np.int64(-1)
        for i in range(n):
            dmin = min(dmin, down[i])
            umax = max(umax, up[i])
        ng = nl = 0
        for i in range(n):
            if up[i] > dmin:
                gainers[ng] = i
                ng += 1
            if down[i] < umax:
                losers[nl] = i
                nl += 1
        o_up = gainers[:ng][np.argsort(-up[gainers[:ng]], kind="mergesort")]
        o_dn = losers[:nl][np.argsort(down[losers[:nl]], kind="mergesort")]
        m = 0
        while m < min(ng, nl) and up[o_up[m]] > down[o_dn[m]]:
            m += 1
        if m == 0:
            return True
        for k in range(m):
            f[o_up[k]] += 1
            f[o_dn[k]] -= 1
        for i in np.concatenate((o_up[:m], o_dn[:m])):
            up[i] = _gain(p[i], f[i], l_tab)
            down[i] = _gain(p[i], f[i] - 1, l_tab) if f[i] > 1 else _NO_LOSS


def scale_grid(lo: float = 0.11, hi: float = 256.0, n: int = 64) -> np.ndarray:
    """``n`` geometrically spaced float64 scales from ``lo`` to ``hi``, same on every platform."""
    n = int(n)
    if n < 1:
        return np.zeros(0)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0 or hi <= 0:
        raise ValueError("lo and hi must be finite and positive")
    if n == 1:
        return np.array([float(lo)])
    (ln_, ld), (hn, hd) = _fx.ratio(lo), _fx.ratio(hi)
    span = _fx.ln(hn * ld, hd * ln_)
    out = [float(lo)]
    for i in range(1, n - 1):
        e = _fx.exp(i * span // (n - 1))
        out.append((ln_ * e) / (ld * _fx.ONE))
    out.append(float(hi))
    return np.array(out)


def laplace(scales, *, precision: int = 24, max_symbols: int = 1 << 16) -> Model:
    """Zero-mean Laplace rows on unit bins, one per scale (the Laplace ``b``)."""
    return _discretized(scales, precision, max_symbols, gaussian=False)


def flat_laplace(scales, *, eps=2.0**-16, span=176, min_span: int = 16, precision: int = 24,
                 max_symbols: int = 1 << 16, octave: int | None = None):
    """Heavy-tailed rows, one per scale ``b``: ``(1 - eps) Laplace(b) + eps uniform``.

    Covers ``|v| <= R = floor(span b) + min_span`` (capped as in `laplace`) and the
    escape, which takes the Laplace tail. ``eps`` in [0, 1), ``span`` >= 0. Each slot
    takes at least ``2**-precision``, so ``R`` is also capped to ``2R + 2 <= max(eps, 2**-8)
    2**precision``, though never below the plain `laplace` row's support: at low precision
    (about P <= 12 with the default ``eps``) that is all it covers, and outliers take the escape.

    With ``octave`` (``scales`` a geometric grid of ``octave`` rows per doubling, e.g. from
    `scale_grid`), scales whose capped ``R`` would cover less than ``span b / 2`` are binned
    instead: a `Split` of the rows below them, so any scale costs ``log2 b + O(1)`` bits."""
    if octave is not None:
        return _flat_split(scales, int(octave), dict(eps=eps, span=span, min_span=min_span,
                                                     precision=precision, max_symbols=max_symbols))
    s = np.asarray(scales, np.float64).ravel()
    p = _check_precision(precision)
    if not len(s) or not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("scales must be finite and positive")
    if int(max_symbols) < 1:
        raise ValueError("max_symbols must be >= 1")
    if not (math.isfinite(eps) and 0 <= eps < 1):
        raise ValueError("eps must be in [0, 1)")
    if not (math.isfinite(span) and span >= 0) or int(min_span) != min_span or min_span < 0:
        raise ValueError("span must be >= 0 and min_span an integer >= 0")
    r_cap = min((int(max_symbols) - 1) // 2, ((1 << p) - 2) // 2)
    en, ed = _fx.ratio(eps)
    sn, sd = _fx.ratio(span)
    # Every slot costs >= 1 of 2**P: keep the slots' floor within max(eps, 2**-8) of the mass,
    # but never cover less than the plain `laplace` row would.
    fn, fd = _fx.ratio(max(eps, _FLAT_FLOOR))
    r_flat = max(0, ((fn << p) // fd - 2) // 2)
    thr = _fx.ONE >> (p + _TAIL_MARGIN)
    rows = []
    for sc in s.tolist():
        num, den = _fx.ratio(sc)
        r = min(r_cap, (sn * num) // (sd * den) + int(min_span))
        if r > r_flat:
            r = max(r_flat, min(r, (len(_laplace_row(num, den, thr, r_cap)) - 2) // 2))
        m = _laplace_row(num, den, -1, r)
        u = (_fx.ONE * en) // (ed * len(m))
        rows.append((m * (ed - en)) // ed + u)
    w = np.concatenate(rows)
    ns = np.array([len(m) - 1 for m in rows], np.int64)
    return _build(w, ns, -(ns // 2), p, scales=s)


def _flat_split(scales, octave: int, kw: dict):
    """`flat_laplace` with ``octave``: rows up to the cap, then a `Split` if scales go past it."""
    from .split import Split

    s = np.asarray(scales, np.float64).ravel()
    if not len(s) or not np.all(np.isfinite(s)) or np.any(s <= 0) or np.any(np.diff(s) <= 0):
        raise ValueError("with octave, scales must be finite, positive and increasing")
    p = _check_precision(kw["precision"])
    fn, fd = _fx.ratio(max(kw["eps"], _FLAT_FLOOR))
    cap = min((int(kw["max_symbols"]) - 1) // 2, ((1 << p) - 2) // 2, max(0, ((fn << p) // fd - 2) // 2))
    sn, sd = _fx.ratio(kw["span"])
    n = 0  # rows whose cap covers >= span b / 2
    while n < len(s):
        num, den = _fx.ratio(s[n])
        if sn * num > 2 * cap * sd * den:
            break
        n += 1
    if n == len(s):
        return flat_laplace(s, **kw)
    i = np.arange(n, len(s))
    r = (i - (n - 1) + octave - 1) // octave
    if octave < 1 or n < octave or not np.allclose(s[i], s[i - octave * r] * 2.0**r, rtol=1e-9, atol=0):
        raise ValueError(f"scales past row {n - 1} must continue a grid of 1 <= octave <= {n} rows per doubling")
    return Split(flat_laplace(s[:n], **kw), len(s), octave)


def gaussian(scales, *, precision: int = 24, max_symbols: int = 1 << 16) -> Model:
    """Zero-mean Gaussian rows on unit bins, one per scale (the std ``sigma``)."""
    return _discretized(scales, precision, max_symbols, gaussian=True)


def _discretized(scales, precision: int, max_symbols: int, *, gaussian: bool) -> Model:
    """Rows over ``|v| <= R`` (``p(v) >= 2**-(P + 4)``, ``2R + 1 <= max_symbols``); tail: escape."""
    s = np.asarray(scales, np.float64).ravel()
    p = _check_precision(precision)
    if not len(s) or not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError("scales must be finite and positive")
    if int(max_symbols) < 1:
        raise ValueError("max_symbols must be >= 1")
    r_cap = min((int(max_symbols) - 1) // 2, ((1 << p) - 2) // 2)
    thr = _fx.ONE >> (p + _TAIL_MARGIN)
    rows = [(_gaussian_row if gaussian else _laplace_row)(*_fx.ratio(sc), thr, r_cap) for sc in s.tolist()]
    w = np.concatenate(rows)
    ns = np.array([len(m) - 1 for m in rows], np.int64)
    return _build(w, ns, -(ns // 2), p, scales=s)


def _powers(t: int, n: int, a: int, thr: int) -> np.ndarray:
    """Fixed-point ``t^k`` for ``k = 0 ..`` while ``a t^k >= thr``, at most ``n``."""
    pw = np.array([_fx.ONE], dtype=object)
    while len(pw) < n and (a * pw[-1]) >> _fx.Q >= thr:
        step = (pw[-1] * t) >> _fx.Q
        pw = np.concatenate([pw, (pw * step) >> _fx.Q])
    return pw[:n]


def _laplace_row(num: int, den: int, thr: int, r_cap: int) -> np.ndarray:
    """Masses (2**-Q units) of ``-R .. R`` then the two-sided tail."""
    one = _fx.ONE
    x = (one * den) // (2 * num)
    h = _fx.exp_neg(x)
    p0 = _fx.expm1_neg(x)
    t = _fx.exp_neg(2 * x)
    a = (h * _fx.expm1_neg(2 * x)) >> (_fx.Q + 1)
    if r_cap <= 0 or a < thr:
        return np.array([p0, h], dtype=object)
    pw = _powers(t, r_cap + 1, a, thr)
    side = (a * pw[:-1]) >> _fx.Q if len(pw) > r_cap else (a * pw) >> _fx.Q
    keep = int(np.count_nonzero(side >= thr))
    side = side[:keep]
    tail = (h * ((pw[keep] if keep < len(pw) else (pw[-1] * t) >> _fx.Q))) >> _fx.Q
    return np.concatenate([side[::-1], [p0], side, [tail]])


_ERFC_ZERO = 16 * _fx.ONE


def _gaussian_row(num: int, den: int, thr: int, r_cap: int) -> list[int]:
    one = _fx.ONE
    c = (one * one * den) // (2 * _fx.SQRT2 * num)

    def tail2(v):
        u = (2 * v + 1) * c
        return 0 if u >= _ERFC_ZERO else _fx.erfc(u)

    e = tail2(0)
    side = []
    while len(side) < r_cap:
        e_next = tail2(len(side) + 1)
        a = (e - e_next) >> 1
        if a < thr:
            break
        side.append(a)
        e = e_next
    return np.array(side[::-1] + [one - tail2(0)] + side + [e], dtype=object)
