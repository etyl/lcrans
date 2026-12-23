"""`Split`: rows past a scale model coded as binned high parts plus uniform low bits."""

import numpy as np
import pytest

import lcrans
from lcrans import Decoder, Encoder, Split

try:
    import torch
except ImportError:
    torch = None

CUDA = torch is not None and torch.cuda.is_available()
OCT = 4


@pytest.fixture(scope="module")
def sp():
    m = lcrans.flat_laplace(lcrans.scale_grid(0.5, 2.0**9, 4 * 10 + 1), precision=20, max_symbols=1 << 10,
                            octave=OCT)
    assert isinstance(m, Split) and m.base.n_rows == 15  # 176 b / 2 <= 511 up to b = 0.5 2^(14/4)
    return m


def _data(sp, n, seed, wide=True):
    """Laplace symbols at their rows' scales (past base: up to 2^6 x its last), a few outliers."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, sp.n_rows if wide else sp.base.n_rows, n)
    k = np.round(rng.laplace(0, 1, n) * 0.5 * 2.0 ** (idx / OCT))
    k[rng.random(n) < 0.01] *= 1e4
    return np.clip(k, -(1 << 30), 1 << 30).astype(np.int32), idx.astype(np.int32)


def _manual(sp, groups, **kw):
    """The documented parts: high under base rows, then the low bits if any row is past base."""
    enc = Encoder(**kw)
    for k, idx in groups:
        r = np.asarray(sp.low)[idx]
        v = k.astype(np.int64) + ((1 << r) >> 1)
        enc.add(v >> r, idx - OCT * r, sp.base)
        if r.any():
            enc.add(v & ((1 << r) - 1), r, sp.uniform)
    return enc.finish()


def test_tables(sp):
    last = sp.base.n_rows - 1
    assert sp.low[: last + 1].tolist() == [0] * (last + 1)
    assert sp.low[last + 1 : last + OCT + 2].tolist() == [1] * OCT + [2]
    assert np.all(sp.row[last + 1 :] <= last) and np.all(sp.row[last + 1 :] > last - OCT)
    assert np.array_equal(sp.row[: last + 1], np.arange(last + 1))
    assert sp.uniform.n_rows == sp.low[-1] + 1 and np.array_equal(sp.uniform.nsym, 1 << np.arange(sp.uniform.n_rows))
    with pytest.raises(ValueError):
        Split(sp.base, sp.base.n_rows - 1, OCT)
    with pytest.raises(ValueError):
        Split(sp.base, sp.base.n_rows + 20 * OCT, OCT)  # 2^20 wide bins at precision 20


def test_roundtrip_and_bytes(sp):
    """Same bytes as the documented parts (narrow groups: no low part); exact decode, numpy and torch."""
    groups = [_data(sp, 3000, 0), _data(sp, 500, 1, wide=False), _data(sp, 0, 2), _data(sp, 1, 3)]
    enc = Encoder()
    for k, idx in groups:
        enc.add(k, idx, sp)
    data = enc.finish()
    assert data == _manual(sp, groups)
    ins = [lambda a: a] + ([torch.from_numpy] if torch is not None else [])
    ins += [lambda a: torch.from_numpy(a).cuda()] if CUDA else []
    for f in ins:
        enc = Encoder()
        for k, idx in groups:
            enc.add(f(k), f(idx.astype(np.int64)), sp)
        assert enc.finish() == data
        dec = Decoder(data)
        for k, idx in groups:
            out = dec.decode(f(idx), sp)
            assert type(out) is type(f(idx)) and out.shape == idx.shape
            np.testing.assert_array_equal(np.asarray(out.cpu() if torch is not None and torch.is_tensor(out) else out), k)
        dec.finish()
    if CUDA:
        dec = Decoder(data, device="cuda", backend="triton")
        for k, idx in groups:
            np.testing.assert_array_equal(dec.decode(idx, sp), k)
        dec.finish()


def test_prepare_split(sp):
    """`cpu.prepare_split` is `cpu.prepare` of the documented parts: serial and threaded, extreme symbols, bad
    rows (counted in each part they are bad in)."""
    from lcrans import cpu

    lim = np.iinfo(np.int32)
    past = sp.last + OCT * (sp.uniform.n_rows - 1)  # the last row with low bits a uniform row can hold
    for n in (1000, cpu._PREPARE_PAR + 3):
        for bad in ((), (-1, lim.min, sp.n_rows, past, past + 1, past + OCT, 1 << 20, lim.max)):
            k, idx = _data(sp, n, 6)
            k[:4] = lim.min, lim.max, lim.max, lim.min
            idx[:2] = sp.n_rows - 1  # the widest bins
            k[-1], idx[-1] = lim.max, sp.n_rows - 1  # the last symbol escapes
            idx[n // 2 : n // 2 + len(bad)] = bad
            cost, n_bad, esc = cpu.prepare_split([(k, idx, sp)], sp)
            t, r = sp.parts(idx)
            high, low = sp.split(k, r)
            parts = [(high.astype(np.int32), t.astype(np.int32), sp.base), (low.astype(np.int32), r.astype(np.int32), sp.uniform)]
            want = cpu.prepare(parts, 2 * n)
            assert n_bad == want[1] == (12 if bad else 0)
            if not bad:
                assert cost == want[0] and esc.size > 2 and np.array_equal(esc, want[2])


_KW = [{}, {"lanes": 1}, {"lanes": 7}, {"lanes": 96, "width": 1}, {"lanes": 96, "width": 32},
       pytest.param({"backend": "triton"}, marks=pytest.mark.skipif(not CUDA, reason="needs CUDA"))]


@pytest.mark.parametrize("kw", _KW)
def test_host_parts_bytes(sp, kw):
    """Host parts are coded in place (`cpu.encode_split`), past the threaded sizes too: the documented parts'
    bytes, alone, together, with another model's parts (then not in place) and from `StreamsEncoder`."""
    from lcrans import cpu

    P = cpu._PREPARE_PAR
    lim = np.iinfo(np.int32)
    groups = [_data(sp, P + 5, 7), _data(sp, 300, 8), _data(sp, P, 9, wide=False), _data(sp, 2000, 10), _data(sp, 9, 11)]
    groups[3] = tuple(a.astype(np.int16) for a in groups[3])
    groups += [(np.array([lim.min], np.int32), np.array([sp.n_rows - 1], np.int32))]  # escapes, alone and last
    as32 = [(k.astype(np.int32), idx.astype(np.int32)) for k, idx in groups]
    for sel in ([0, 1, 2, 3, 4, 5], [1], [4], [5], [2, 4]):
        enc = Encoder(**kw)
        for j in sel:
            enc.add(*groups[j], sp)
        data = enc.finish()
        assert data == _manual(sp, [as32[j] for j in sel], **kw)
        assert enc.finish() == data  # the parts are still there
        dec = Decoder(data)
        for j in sel:
            np.testing.assert_array_equal(dec.decode(groups[j][1], sp), groups[j][0])
        dec.finish()
    other = lcrans.laplace([1.0, 30.0], precision=sp.precision)
    enc, ref = Encoder(**kw), Encoder(**kw)
    enc.add(*groups[0], sp)
    enc.add(groups[1][0], groups[1][1] % 2, other)
    r = np.asarray(sp.low)[groups[0][1]]
    v = groups[0][0].astype(np.int64) + ((1 << r) >> 1)
    ref.add(v >> r, groups[0][1] - OCT * r, sp.base)
    ref.add(v & ((1 << r) - 1), r, sp.uniform)
    ref.add(groups[1][0], groups[1][1] % 2, other)
    assert enc.finish() == ref.finish()
    enc = lcrans.StreamsEncoder(syms=P, **kw)
    for k, idx in groups:
        enc.add(k, idx, sp)
    assert enc.finish() == [_manual(sp, g, **kw) for g in (as32[:1], as32[1:3], as32[3:])]


def test_in_place_or_not(sp, monkeypatch):
    """Which streams `cpu.encode_split` codes: host parts of one `Split` (and its base) with a row past base. Not
    another model's, not a subclass's (its own `split` holds), not torch parts."""
    from lcrans import cpu

    calls = []
    real = cpu.encode_split
    monkeypatch.setattr(cpu, "encode_split", lambda *a: calls.append(len(a[0])) or real(*a))

    def code(*parts):
        del calls[:]
        enc = Encoder()
        for part in parts:
            enc.add(*part)
        return enc.finish()

    k, idx = _data(sp, 4000, 13)
    narrow = np.minimum(idx, sp.last)
    data = code((k, idx, sp), (k, narrow, sp.base), (k, narrow, sp))
    assert calls == [3] and data == _manual(sp, [(k, idx), (k, narrow), (k, narrow)])
    assert code((k, narrow, sp), (k, narrow, sp.base)) == _manual(sp, [(k, narrow)] * 2) and not calls
    twin = Split(sp.base, sp.n_rows, OCT)
    assert code((k, idx, sp), (k, idx, twin)) == _manual(sp, [(k, idx)] * 2) and not calls
    if torch is not None:
        assert code((torch.from_numpy(k), torch.from_numpy(idx), sp)) == _manual(sp, [(k, idx)]) and not calls

    class Floor(Split):  # no rounding offset
        def split(self, symbols, r):
            v = np.asarray(symbols).astype(np.int64)
            return v >> r, v & ((1 << r) - 1)

        def join(self, high, low, r):
            return (np.asarray(high).astype(np.int64) << r) + (0 if low is None else low)

    fl = Floor(sp.base, sp.n_rows, OCT)
    data = code((k, idx, fl))
    r = np.asarray(fl.low)[idx]
    ref = Encoder()
    ref.add(k.astype(np.int64) >> r, idx - OCT * r, fl.base)
    ref.add(k & ((1 << r) - 1), r, fl.uniform)
    assert data == ref.finish() and not calls
    np.testing.assert_array_equal(lcrans.decode(data, idx, fl), k)


@pytest.mark.skipif(torch is None, reason="needs torch")
def test_host_parts_bad_rows(sp):
    """Bad rows are counted as for torch inputs (coded through `Split.parts`), whatever else the stream holds."""
    from lcrans import cpu

    for n in (500, cpu._PREPARE_PAR + 5):
        k, idx = _data(sp, n, 12)
        idx[5], idx[77], idx[-1] = -3, sp.n_rows, sp.n_rows + 50 * OCT  # the last one's low bits have no row either
        for wide in (True, False):
            i = idx if wide else np.minimum(idx, sp.last)
            errs = []
            for f in (lambda a: a, torch.from_numpy):
                enc = Encoder(backend="numba")
                enc.add(f(k), f(i), sp)
                enc.add(f(k[:9]), f(np.abs(i[:9])), sp)
                with pytest.raises(ValueError, match="out of range") as e:
                    enc.finish()
                errs.append(str(e.value))
            assert errs[0] == errs[1] and errs[0].startswith("4 " if wide else "1 ")


def test_bits(sp):
    k, idx = _data(sp, 1 << 14, 4)
    enc = Encoder()
    enc.add(k, idx, sp)
    nbytes = len(enc.finish())
    bits = sp.bits(k, idx)
    r = np.asarray(sp.low)[idx]
    v = k.astype(np.int64) + ((1 << r) >> 1)
    assert bits == pytest.approx(sp.base.bits(v >> r, idx - OCT * r) + r.sum())
    assert abs(8 * nbytes - bits) < 1e-3 * bits + 128


def test_bad_rows_and_corrupt(sp):
    k, idx = _data(sp, 100, 5)
    for bad in (-1, sp.n_rows):
        enc = Encoder()
        i = idx.copy()
        i[7] = bad
        with pytest.raises(ValueError, match="out of range"):
            enc.add(k, i, sp)
            enc.finish()
    # a high part decoding beyond int32 (an escape no encoder of int32 symbols writes): not exact
    enc = Encoder()
    top = np.array([sp.n_rows - 1], np.int32)
    enc.add(np.array([1 << 30]), top - OCT * int(sp.low[-1]), sp.base)
    enc.add(np.array([0]), np.array([sp.low[-1]]), sp.uniform)
    dec = Decoder(enc.finish())
    dec.decode(top, sp)
    with pytest.raises(ValueError, match="corrupt"):
        dec.finish()


@pytest.mark.skipif(torch is None, reason="needs torch")
def test_device_tables(sp):
    t = sp.device_tables("cpu", encode=True)
    assert t["cost"] is sp.base.device_tables("cpu", encode=True)["cost"]
    for n in ("start", "vmin", "nsym", "low", "row"):
        assert t[n].dtype == torch.int64 and t[n].tolist() == np.asarray(getattr(sp, n)).tolist()


def test_flat_laplace_octave():
    """flat_laplace(octave=): rows while the cap covers span b / 2, the same tables as without it,
    a plain Model when every scale fits, a ValueError off the grid."""
    kw = dict(precision=20, max_symbols=1 << 10)
    s = lcrans.scale_grid(0.5, 2.0**9, 4 * 10 + 1)
    m = lcrans.flat_laplace(s, octave=OCT, **kw)
    n = m.base.n_rows
    assert 176 * s[n - 1] / 2 <= 511 < 176 * s[n] / 2
    assert np.array_equal(m.base.cdf, lcrans.flat_laplace(s[:n], **kw).cdf)
    assert isinstance(lcrans.flat_laplace(s[:n], octave=OCT, **kw), lcrans.Model)
    bad = s.copy()
    bad[-1] *= 1.01
    for sc, o in ((bad, OCT), (s, OCT + 1)):  # off the grid, the wrong rows per doubling
        with pytest.raises(ValueError, match="grid"):
            lcrans.flat_laplace(sc, octave=o, **kw)
