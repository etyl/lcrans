"""`Encoder` inputs: every input kind and backend writes the same bytes, ``copy``
snapshots inputs, `add` never syncs, CUDA inputs from side streams are ordered,
and the kernels release the GIL and run from several threads."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import lcrans
from lcrans import Encoder, encode

try:
    import torch
except ImportError:  # the CUDA cases skip
    torch = None

CUDA = torch is not None and torch.cuda.is_available()
cuda_only = pytest.mark.skipif(not CUDA, reason="needs CUDA")
BIG = (1 << 19) + 5  # threaded prepare; with lanes > 32 also the threaded encoder
SLEEP = int(5e7)  # GPU cycles of torch.cuda._sleep: tens of ms


def _model(precision: int = 16):
    return lcrans.laplace(lcrans.scale_grid(), precision=precision)


def _data(m, n: int, seed: int = 0):
    """``n`` symbols near their rows' centres, with a few escapes."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m.n_rows, n).astype(np.int32)
    y = rng.integers(-3, 4, n).astype(np.int32)
    y[rng.random(n) < 0.001] = 2**31 - 1
    return y, idx


def _stream(parts, lanes=None) -> bytes:
    """The reference: numpy inputs, numba encode."""
    enc = Encoder(lanes=lanes, backend="numba")
    for y, idx, m in parts:
        enc.add(y, idx, m)
    return enc.finish()


# ---------------------------------------------------------------- numpy
def test_finish_codes_every_part_so_far():
    m, g = _model(), lcrans.gaussian(lcrans.scale_grid(n=20), precision=16)
    parts = [(*_data(m, 3000, seed=1), m), (*_data(g, 50, seed=2), g), (*_data(m, BIG, seed=3), m)]
    enc = Encoder(lanes=40)
    for k, part in enumerate(parts):
        enc.add(*part)
        assert enc.finish() == _stream(parts[: k + 1], lanes=40)


def test_numpy_inputs_overwritten_after_add_with_copy():
    m = _model()
    y, idx = _data(m, BIG)
    ref = encode(y, idx, m, lanes=256)
    ys, ii = y.copy(), idx.copy()
    enc = Encoder(lanes=256)
    enc.add(ys, ii, m, copy=True)
    ys[:] = 0
    ii[:] = m.n_rows + 5
    assert enc.finish() == ref


def test_errors():
    """Input checks raise from `add`; data errors from `finish`."""
    m = _model()
    y, idx = _data(m, 100)
    for bad_call in (
        lambda: Encoder().add(y.astype(np.float32), idx, m),  # not integers
        lambda: Encoder().add(y[:50], idx, m),  # sizes differ
        lambda: Encoder().add(np.full(100, 2**40), idx, m),  # numpy symbols outside int32
        lambda: Encoder(backend="gpu"),
        lambda: Encoder(lanes=0),
    ):
        with pytest.raises(ValueError):
            bad_call()
    enc = Encoder()
    enc.add(y, idx, m)
    with pytest.raises(ValueError, match="precision"):
        enc.add(y, idx, _model(precision=12))
    enc = Encoder()
    enc.add(y, np.where(idx == idx[7], m.n_rows, idx), m)  # rows out of range
    with pytest.raises(ValueError, match="out of range"):
        enc.finish()
    if torch is not None:  # torch symbols are range-checked at finish
        big = torch.from_numpy(y.astype(np.int64))
        big[3] = 2**40
        enc = Encoder()
        enc.add(big, idx, m)
        with pytest.raises(ValueError, match="int32"):
            enc.finish()


def test_host_paths_never_import_torch():
    """numpy inputs never import torch or triton, on any path (one-call and
    general, `Encoder`, `Decoder`)."""
    code = """if True:
        import sys, numpy as np, lcrans
        m = lcrans.laplace(lcrans.scale_grid(), precision=16)
        y, i = np.zeros(40000, np.int32), np.zeros(40000, np.int64)
        for lanes in (None, 1, 2):
            d = lcrans.encode(y, i, m, lanes=lanes)
            assert (lcrans.decode(d, i, m) == y).all()
        enc = lcrans.Encoder()
        enc.add(y, i, m)
        enc.add(y[:5], i[:5].astype(np.int32), m)
        d = enc.finish()
        dec = lcrans.Decoder(d)
        dec.decode(i, m), dec.decode(i[:5], m), dec.finish()
        loaded = sorted(k for k in sys.modules if k.split(".")[0] in ("torch", "triton"))
        assert not loaded, loaded
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(lcrans.__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_triton_launches_from_two_threads():
    """Triton encodes from two threads at once: exact on CUDA, and under
    ``TRITON_INTERPRET=1``, whose interpreter breaks when two threads run
    kernels at once (lcrans serializes them)."""
    gpu = pytest.importorskip("lcrans.gpu")
    if not gpu.available():
        pytest.skip("no Triton device")
    m = _model(14)
    y, idx = _data(m, 20000)
    ref = _stream([(y, idx, m)], 256)

    def run():
        enc = Encoder(lanes=256, backend="triton")
        enc.add(y, idx, m)
        return enc.finish()

    with ThreadPoolExecutor(1) as pool:
        for _ in range(2):
            f = pool.submit(run)
            assert run() == ref
            assert f.result() == ref


def test_threaded_kernels_in_two_threads():
    """Threaded encodes in one thread and threaded decodes in another take
    turns (one process-wide lock: without it, numba's workqueue layer aborts
    the process here) and stay exact."""
    m = _model()
    y, idx = _data(m, 1 << 21)
    ref = encode(y, idx, m, lanes=256)
    with ThreadPoolExecutor(1) as pool:
        for _ in range(2):
            futs = [pool.submit(encode, y, idx, m, lanes=256) for _ in range(3)]
            for _ in range(3):
                np.testing.assert_array_equal(lcrans.decode(ref, idx, m), y)
            assert all(f.result() == ref for f in futs)


def test_host_encode_releases_the_gil():
    """While a 1-lane encode of millions of symbols (the one-lane kernel)
    runs in another thread, the calling thread keeps running Python: it sees
    the job run for most of the encode time, with its longest stall far
    below it (a GIL-holding kernel stalls it for nearly all of it, maybe
    before it even starts watching)."""
    m = _model()
    y, idx = _data(m, 1 << 23)
    encode(y[:BIG], idx[:BIG], m, lanes=1)  # compiled (or loaded) before timing
    t_sync = np.inf
    for _ in range(2):
        t = time.perf_counter()
        ref = encode(y, idx, m, lanes=1)
        t_sync = min(t_sync, time.perf_counter() - t)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-3)
    try:
        seen = []  # (longest stall, time watched)
        with ThreadPoolExecutor(1) as pool:
            for _ in range(3):  # a loaded machine may preempt the thread once
                f = pool.submit(encode, y, idx, m, lanes=1)
                first = last = time.perf_counter()
                gap = 0.0
                while not f.done():
                    now = time.perf_counter()
                    gap, last = max(gap, now - last), now
                assert f.result() == ref
                seen.append((gap, last - first))
                if gap < t_sync / 4 and last - first > t_sync / 2:
                    break
    finally:
        sys.setswitchinterval(interval)
    assert any(gap < t_sync / 4 and span > t_sync / 2 for gap, span in seen), (seen, t_sync)


# ---------------------------------------------------------------- CUDA
def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a)).cuda()


_KINDS = {  # (symbols, indexes) from numpy ones
    "cuda int32": lambda y, i: (_t(y), _t(i)),
    "cuda int64": lambda y, i: (_t(y).long(), _t(i).long()),
    "numpy sym, cuda idx": lambda y, i: (y, _t(i)),
    "cuda sym, numpy int64 idx": lambda y, i: (_t(y), i.astype(np.int64)),
    "cuda int64 sym, cpu tensor idx": lambda y, i: (_t(y).long(), torch.from_numpy(i)),
}


@cuda_only
@pytest.mark.parametrize("backend", ["auto", "numba", "triton"])
@pytest.mark.parametrize("kind", list(_KINDS))
@pytest.mark.parametrize("big", [False, True])
def test_cuda_inputs_match_encode(kind, backend, big):
    m, g = _model(), lcrans.gaussian(lcrans.scale_grid(n=20), precision=16)
    if big:
        parts, lanes = [(*_data(m, BIG), m)], 256
    else:
        parts, lanes = [(*_data(m, 1000, 1), m), (*_data(g, 0, 2), g), (*_data(g, 70, 3), g)], None
    ref = _stream(parts, lanes)
    enc = Encoder(lanes=lanes, backend=backend)
    for y, idx, mm in parts:
        enc.add(*_KINDS[kind](y, idx), mm)
    assert enc.finish() == ref
    if big:
        y, idx, _ = parts[0]
        assert encode(*_KINDS[kind](y, idx), m, lanes=lanes, backend=backend) == ref


@cuda_only
@pytest.mark.parametrize("backend", ["auto", "numba", "triton"])
def test_cuda_input_kinds_mixed_across_parts(backend):
    """Under "auto" the first part is staged for the host, then the second
    sends the stream to Triton: the staged copies are uploaded again."""
    m = _model()
    kinds = ["numpy sym, cuda idx", "cuda int32", "cuda sym, numpy int64 idx", "cuda int64"]
    parts = [(*_data(m, 500 + 300 * k, k), m) for k in range(len(kinds))]
    ref = _stream(parts, 40)
    enc = Encoder(lanes=40, backend=backend)
    for kind, (y, idx, mm) in zip(kinds, parts):
        enc.add(*_KINDS[kind](y, idx), mm)
    assert enc.finish() == ref


@cuda_only
@pytest.mark.parametrize("backend", ["auto", "numba", "triton"])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_cuda_inputs_from_a_side_stream_then_overwritten(backend, dtype):
    """Inputs written on a busy side stream, `add(copy=True)` called there, the
    inputs overwritten right after, `finish` on the default stream: the
    values as of `add` are coded (staged or device copies ordered on the
    side stream)."""
    m = _model()
    y, idx = _data(m, BIG)
    ref = encode(y, idx, m)
    dt = getattr(torch, dtype)
    src_y, src_i = _t(y).to(dt), _t(idx).to(dt)
    assert encode(src_y, src_i, m, backend=backend) == ref  # warm the kernels
    side = torch.cuda.Stream()
    torch.cuda.synchronize()
    for _ in range(2):
        enc = Encoder(backend=backend)
        with torch.cuda.stream(side):
            ys = torch.zeros_like(src_y)
            ii = torch.full_like(src_i, 10**6)
            torch.cuda._sleep(SLEEP)
            ys.copy_(src_y)
            ii.copy_(src_i)
            enc.add(ys, ii, m, copy=True)
            ys.fill_(0)
            ii.fill_(10**6)
        assert enc.finish() == ref
        torch.cuda.synchronize()


@cuda_only
@pytest.mark.parametrize("backend", ["auto", "numba"])
def test_cuda_data_errors_from_finish(backend):
    m = _model()
    y, idx = _data(m, 5000)
    sym = _t(y).long()
    sym[17] = -(2**40)
    with pytest.raises(ValueError, match="int32"):
        encode(sym, _t(idx), m, backend=backend)
    rows = _t(idx).long()
    rows[5] = 2**40
    with pytest.raises(ValueError, match="out of range"):
        encode(_t(y), rows, m, backend=backend)


@cuda_only
@pytest.mark.parametrize("backend", ["auto", "numba"])
def test_cuda_add_never_syncs(backend):
    m = _model()
    y, idx = _data(m, 5000)
    sym, rows = _t(y).long(), _t(idx).long()
    ref = encode(y, idx, m)
    Encoder(backend=backend).add(sym, rows, m)  # pinned memory and kernels warm
    torch.cuda.synchronize()
    enc = Encoder(backend=backend)
    torch.cuda.set_sync_debug_mode("error")
    try:
        torch.cuda._sleep(SLEEP)
        enc.add(sym, rows, m)
        busy = not torch.cuda.current_stream().query()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert busy  # add returned while the device was still working
    assert enc.finish() == ref


@cuda_only
@pytest.mark.parametrize("backend", ["auto", "numba"])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_cuda_inputs_freed_after_add(backend, dtype):
    """Inputs made on a side stream (and waited for, on the current one),
    freed right after `add` while the current stream is still busy: the
    side stream reuses their blocks at once, which must wait for the copies
    `add` queued on the current stream."""
    m = _model()
    y, idx = _data(m, 1 << 20)
    ref = encode(y, idx, m)
    dt = getattr(torch, dtype)
    side, cur = torch.cuda.Stream(), torch.cuda.current_stream()
    encode(_t(y).to(dt), _t(idx).to(dt), m, backend=backend)  # kernels warm
    for _ in range(2):
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            ys, ii = _t(y).to(dt), _t(idx).to(dt)
        cur.wait_stream(side)
        torch.cuda._sleep(SLEEP)  # the copies `add` queues wait behind this
        enc = Encoder(backend=backend)
        enc.add(ys, ii, m)
        del ys, ii
        with torch.cuda.stream(side):  # served from the freed blocks unless still in use
            junk = [torch.full((len(y),), 3, dtype=dt, device="cuda") for _ in range(2)]
        assert enc.finish() == ref
        del junk


@cuda_only
def test_cuda_encode_from_a_user_thread():
    """The README's background pattern: `encode` of CUDA tensors (default
    stream) submitted to a thread pool while the caller keeps working."""
    m = _model()
    y, idx = _data(m, BIG)
    ref = encode(y, idx, m)
    with ThreadPoolExecutor(1) as pool:
        for backend in ("auto", "triton"):
            f = pool.submit(encode, _t(y), _t(idx), m, backend=backend)
            junk = torch.randn(1 << 22, device="cuda").sum()  # the caller keeps the device busy
            assert f.result() == ref
            del junk
