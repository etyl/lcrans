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


def _manual(sp, groups):
    """The documented parts: high under base rows, then the low bits if any row is past base."""
    enc = Encoder()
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
