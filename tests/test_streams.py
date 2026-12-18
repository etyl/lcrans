"""`StreamsEncoder` / `StreamsDecoder`: the parts as ordinary streams back to back, each ending at the part that
brings it to ``syms`` symbols; full ones finish on a worker thread, one at a time; errors surface and stay."""

import os
import signal
import threading
import time

import numpy as np
import pytest

import lcrans
from lcrans import Encoder, StreamsDecoder, StreamsEncoder

try:
    import torch
except ImportError:  # the torch cases skip
    torch = None

CUDA = torch is not None and torch.cuda.is_available()
cuda_only = pytest.mark.skipif(not CUDA, reason="needs CUDA")
SLEEP = int(5e7)  # GPU cycles of torch.cuda._sleep: tens of ms
SIZES = [0, 3, 4, 0, 7, 1500, 6, 1, 0, 993, 7, 0, 0]  # empty parts, one over 1000, counts landing on 7 and 1000


def _model():
    return lcrans.laplace(lcrans.scale_grid(), precision=16)


def _parts(m, sizes, seed=0):
    """Symbols near their rows' centres, a few escapes."""
    rng = np.random.default_rng(seed)
    out = []
    for n in sizes:
        y = rng.integers(-3, 4, n).astype(np.int32)
        y[rng.random(n) < 0.01] = 2**31 - 1
        out.append((y, rng.integers(0, m.n_rows, n).astype(np.int32), m))
    return out


def _ref(parts, syms, lanes=None):
    """The rule by hand: one `Encoder` per group, a group ending at the part that brings it to ``syms``."""
    groups, cur, n = [], [], 0
    for p in parts:
        cur.append(p)
        n += p[0].size
        if n >= syms:
            groups.append(cur)
            cur, n = [], 0
    out = []
    for g in groups + ([cur] if cur else []):
        enc = Encoder(lanes=lanes, backend="numba")
        for p in g:
            enc.add(*p)
        out.append(enc.finish())
    return out


def _encode(parts, syms, **kw):
    enc = StreamsEncoder(syms=syms, **kw)
    for p in parts:
        enc.add(*p)
    return enc.finish()


@pytest.mark.parametrize("syms", [1, 7, 1000])
def test_bytes_are_hand_cut_streams(syms):
    m = _model()
    rng = np.random.default_rng(syms)
    for sizes in (SIZES, list(rng.integers(0, 3 * syms, 20) * (rng.random(20) < 0.8))):
        parts = _parts(m, sizes)
        assert _encode(parts, syms) == _ref(parts, syms)
        assert _encode(parts, syms, lanes=3) == _ref(parts, syms, lanes=3)


def test_tail():
    m = _model()
    assert _encode(_parts(m, [7, 2, 0, 0]), 9)[-1] == b"\x00"  # empty tail parts: the empty stream
    assert len(_encode(_parts(m, [7, 2]), 9)) == 1 and _encode([], 9) == []  # no tail, no parts


def test_round_trip_at_an_offset():
    m = _model()
    parts = _parts(m, SIZES)
    payload = b"".join(_encode(parts, 7))
    data = b"head" + payload + b"tail"
    ins = [lambda a: a] + ([torch.from_numpy] if torch is not None else [])
    for f in ins:
        dec = StreamsDecoder(data, 4, syms=7)
        for y, idx, _ in parts:
            out = dec.decode(f(idx), m)
            assert type(out) is type(f(idx))
            np.testing.assert_array_equal(np.asarray(out), y)
        assert dec.finish() == 4 + len(payload)
        with pytest.raises(ValueError, match="closed"):
            dec.decode(f(parts[0][1]), m)
    assert StreamsDecoder(data, 4, syms=7).finish() == 4


def test_split_rows():
    """flat_laplace's binned rows: `Encoder.add` of the `Split` per group, and back."""
    sp = lcrans.flat_laplace(lcrans.scale_grid(0.5, 2.0**9, 41), precision=20, max_symbols=1 << 10, octave=4)
    rng = np.random.default_rng(1)
    parts = []
    for n in (300, 0, 50, 700, 1, 400):
        idx = rng.integers(0, sp.n_rows, n)
        k = np.round(rng.laplace(0, 1, n) * 0.5 * 2.0 ** (idx / 4)).astype(np.int32)
        parts.append((k, idx.astype(np.int16), sp))
    data = _encode(parts, 500)
    assert len(data) == 2 and data == _ref(parts, 500)
    dec = StreamsDecoder(b"".join(data), syms=500)
    for k, idx, _ in parts:
        np.testing.assert_array_equal(dec.decode(idx, sp), k)
    assert dec.finish() == sum(map(len, data))


def _decode(data, parts, syms):
    dec = StreamsDecoder(data, syms=syms)
    for _, idx, m in parts:
        dec.decode(idx, m)
    return dec


def test_corrupt_truncated_or_cut_elsewhere():
    m = _model()
    parts = _parts(m, [3000, 2000, 2500, 100])
    streams = _encode(parts, 4000)
    bad = bytearray(b"".join(streams))
    bad[len(streams[0]) - 1] ^= 1  # a word of the first stream
    dec = _decode(bytes(bad), parts, 4000)
    assert dec.close() is False
    with pytest.raises(ValueError, match="corrupt"):
        dec.finish()
    for data, syms in ((b"".join(streams)[:-1], 4000), (b"".join(streams), 2000)):
        with pytest.raises(ValueError):
            _decode(data, parts, syms).finish()


def test_worker_errors_surface_and_stay():
    m = _model()
    (y, idx, _), = _parts(m, [10])
    enc = StreamsEncoder(syms=10)
    enc.add(y, np.full(10, m.n_rows, np.int32), m)  # rows out of range: fails on the worker
    with pytest.raises(ValueError, match="out of range"):
        enc.add(y, idx, m)  # ends the next stream: waits for the failed one
    for _ in range(2):
        with pytest.raises(ValueError, match="out of range"):
            enc.finish()
    with pytest.raises(TypeError):
        StreamsEncoder(syms=10).add(y, idx, None)
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError, match="syms"):
            StreamsEncoder(syms=bad)


def test_errors_stay():
    """A bad last stream (coded on the caller's thread) or held part (flushed before a copied one) poisons it."""
    m = _model()
    (y, idx, _), = _parts(m, [10])
    enc = StreamsEncoder(syms=20)
    for rows in (idx, idx, np.full(10, m.n_rows, np.int32)):
        enc.add(y, rows, m)
    for _ in range(2):
        with pytest.raises(ValueError, match="out of range"):
            enc.finish()
    enc = StreamsEncoder(syms=100)
    enc.add(y.astype(np.float32), idx, m)
    for f in (lambda: enc.add(y, idx, m, copy=True), lambda: enc.add(y, idx, m), enc.finish):
        with pytest.raises(ValueError, match="integers"):
            f()


def test_full_streams_finish_on_the_worker_one_at_a_time(monkeypatch):
    m = _model()
    parts = _parts(m, [500] * 9)
    ref = _ref(parts, 1000)
    seen, busy, lock, real = [], [0], threading.Lock(), Encoder.finish

    def finish(self):
        with lock:
            busy[0] += 1
            seen.append((threading.get_ident(), busy[0]))
        time.sleep(0.02)
        try:
            return real(self)
        finally:
            with lock:
                busy[0] -= 1

    monkeypatch.setattr(Encoder, "finish", finish)
    assert _encode(parts, 1000) == ref
    me = threading.get_ident()
    assert len(seen) == 5 and all(t != me for t, _ in seen[:-1]) and seen[-1][0] == me
    assert max(b for _, b in seen) == 1


def test_held_parts_keep_order_with_copied_ones():
    m = _model()
    parts = _parts(m, [40, 30, 50, 20, 60, 10])
    ref = _ref(parts, 100)
    enc = StreamsEncoder(syms=100)
    for j, (y, idx, mm) in enumerate(parts):
        if j % 3 == 1:
            y, idx = y.copy(), idx.copy()
            enc.add(y, idx, mm, copy=True)
            y[:], idx[:] = 0, m.n_rows + 5
        else:
            enc.add(y, idx, mm)
    assert enc.finish() == ref


@cuda_only
def test_cuda_parts_from_a_side_stream():
    m = _model()
    parts = _parts(m, [3000, 500, 4000, 2000, 100], seed=2)
    ref = _ref(parts, 4000)
    src = [(torch.from_numpy(y).cuda(), torch.from_numpy(idx).long().cuda()) for y, idx, _ in parts]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    for _ in range(2):  # the first one loads the kernels
        enc = StreamsEncoder(syms=4000)
        for j, (y, idx, mm) in enumerate(parts):
            if j % 2:
                enc.add(y, idx, mm)
                continue
            with torch.cuda.stream(side):
                ys, ii = (torch.zeros_like(a) for a in src[j])
                torch.cuda._sleep(SLEEP)  # the values land well after add returns
                ys.copy_(src[j][0])
                ii.copy_(src[j][1])
                enc.add(ys, ii, mm)
        assert enc.finish() == ref
    dec = StreamsDecoder(b"".join(ref), syms=4000, device="cuda", backend="triton")
    for y, idx, mm in parts:
        np.testing.assert_array_equal(dec.decode(torch.from_numpy(idx).cuda(), mm).cpu().numpy(), y)
    assert dec.finish() == sum(map(len, ref))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_encodes_in_a_forked_child():
    m = _model()
    parts = _parts(m, [500] * 7)
    ref = _encode(parts, 1000)
    assert len(ref) == 4
    pid = os.fork()
    if pid == 0:
        signal.alarm(60)  # a hung pool fails, not hangs
        os._exit(0 if _encode(parts, 1000) == ref else 1)
    assert os.waitpid(pid, 0)[1] == 0

