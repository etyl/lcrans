"""Random streams over every precision: the one-lane fast paths and the
general path write and accept the same bytes, the Triton backend writes them
too, and every stream decodes on every path. Without CUDA (Triton
interpreter) only a few short streams go through Triton."""

import os

import numpy as np
import pytest

import lcrans
from lcrans import Decoder, Encoder, Model, coder
from lcrans.format import as_buffer, read_stream_width, write_stream

I32_MIN, I32_MAX = -(2**31), 2**31 - 1

try:
    import torch

    from lcrans import gpu

    TRITON = gpu.available()
except ImportError:
    TRITON = False
INTERP = TRITON and not torch.cuda.is_available()
DEV = "cpu" if INTERP else "cuda"


def _model(rng, P: int) -> Model:
    """Up to 6 rows, one with no regular symbol (escape slot f = 2**P) and
    one with a single symbol; skewed weights."""
    rows = int(rng.integers(2, 7))
    width = min(12, (1 << P) - 1)
    nsym = rng.integers(0, width + 1, rows)
    nsym[0], nsym[1] = 0, 1
    pmf = rng.random((rows, width)) ** 4 + 1e-4
    esc = rng.random(rows) ** 4 + 1e-6
    return Model.from_pmf(pmf, rng.integers(-20, 20, rows), nsym=nsym, escape=esc, precision=P)


def _part(rng, m: Model, n: int):
    """In-range values (often the rows' first slot), escapes (next to either edge of the row
    or anywhere in int32; in some parts most symbols), int32 extremes."""
    idx = rng.integers(0, m.n_rows, n).astype(np.int32)
    lo = m.vmin[idx].astype(np.int64)
    ns = m.nsym[idx].astype(np.int64)
    y = lo + rng.integers(0, np.maximum(ns, 1))
    y = np.where(rng.random(n) < 0.3, lo, y)
    near = np.where(rng.random(n) < 0.5, lo + ns + rng.integers(0, 3, n), lo - 1 - rng.integers(0, 3, n))
    far = rng.integers(I32_MIN, I32_MAX, n, endpoint=True) >> rng.integers(0, 32, n)
    y = np.where(rng.random(n) < rng.choice([0.05, 0.05, 0.6]), np.where(rng.random(n) < 0.7, near, far), y)
    y[rng.random(n) < 0.01] = I32_MIN
    y[rng.random(n) < 0.01] = I32_MAX
    return np.clip(y, I32_MIN, I32_MAX).astype(np.int32), idx


def _cases(seed: int):
    """(parts, lanes): every precision 1..30, 0 to 3000 symbols in 1 to 3
    parts under 1 or 2 models, default lanes or 1 or 1..100 forced, and a
    few streams forced to more than 2**10 lanes."""
    rng = np.random.default_rng(seed)
    for P in range(1, 31):
        for k in range(6):
            models = [_model(rng, P) for _ in range(int(rng.integers(1, 3)))]
            n = int(rng.choice([0, 1, 2, 3, int(rng.integers(4, 64)), int(rng.integers(64, 3000))]))
            lanes = [None, 1, int(rng.integers(1, 101))][k % 3]
            if k == 5 and P % 6 == 0:
                n, lanes = int(rng.integers(1100, 5000)), int(rng.integers(1024, 1100))
            cuts = np.sort(rng.integers(0, n + 1, int(rng.integers(0, 3)))).tolist()
            bounds = [0, *cuts, n]
            ms = [models[i % len(models)] for i in range(len(bounds) - 1)]
            yield [(*_part(rng, m, b - a), m) for m, a, b in zip(ms, bounds, bounds[1:])], lanes


def _t(a):
    return torch.from_numpy(a).to(DEV)


def _encode(parts, lanes, backend="auto"):
    enc = Encoder(lanes=lanes, backend=backend)
    for y, idx, m in parts:
        enc.add(*((_t(y), _t(idx)) if backend == "triton" else (y, idx)), m)
    return enc.finish()


def _decode(data, parts, **kw):
    """Decoded parts and the end offset, or "error" (ValueError)."""
    try:
        dec = Decoder(data, **kw)
        outs = [dec.decode(_t(idx) if kw else idx, m) for _, idx, m in parts]
        end = dec.finish()
    except ValueError:
        return "error"
    return [o.cpu().numpy() if kw else o for o in outs], end


def _same(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return a[1] == b[1] and all(np.array_equal(x, y) for x, y in zip(a[0], b[0]))


@pytest.mark.parametrize("seed", [1, 2])
def test_fuzz(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    triton_left = 40  # streams coded through the Triton interpreter
    for parts, lanes in _cases(seed):
        n = sum(y.size for y, _, _ in parts)
        data = _encode(parts, lanes)
        want = ([y for y, _, _ in parts], len(data))
        with monkeypatch.context() as mp:
            mp.setattr(coder, "_FAST", False)
            assert _encode(parts, lanes) == data
            assert _same(_decode(data, parts), want)
        assert _same(_decode(data, parts), want)
        if len(parts) == 1:
            y, idx, m = parts[0]
            assert lcrans.encode(y, idx, m, lanes=lanes) == data
            np.testing.assert_array_equal(lcrans.decode(data, idx, m), y)
        N, bw, esc, words, heads, end, width, _ = read_stream_width(as_buffer(data))
        assert end == len(data) and write_stream(N, bw, esc, words, heads, width) == data
        assert width == (lcrans.format.default_width(N) if N > 1 else 32)
        assert N == 0 if n == 0 else N == min(lanes, n) if lanes else 1 <= N <= lcrans.default_lanes(n)
        if TRITON and (not INTERP or (n <= 40 * max(N, 1) and triton_left > 0)):
            triton_left -= 1
            assert _encode(parts, lanes, backend="triton") == data
            assert _same(_decode(data, parts, backend="triton", device=DEV), want)
        # A corrupted copy: both host paths agree (error, or the same values).
        if n:
            bad = bytearray(data)
            bad[int(rng.integers(len(bad)))] ^= 1 << int(rng.integers(8))
            fast = _decode(bytes(bad), parts)
            with monkeypatch.context() as mp:
                mp.setattr(coder, "_FAST", False)
                assert _same(_decode(bytes(bad), parts), fast)
            if len(parts) == 1:
                y, idx, m = parts[0]
                try:
                    one = ([lcrans.decode(bytes(bad), idx, m)], fast[1] if fast != "error" else 0)
                except ValueError:
                    one = "error"
                assert _same(one, fast)


@pytest.mark.skipif(os.environ.get("LCRANS_LONG") != "1", reason="set LCRANS_LONG=1")
@pytest.mark.parametrize("seed", range(3, 13))
def test_fuzz_long(seed, monkeypatch):
    test_fuzz(seed, monkeypatch)
