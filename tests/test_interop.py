"""Cross-backend interoperability through the public coder: the numba and
Triton encoders write byte-identical streams, every encoder x decoder pair
round-trips, and the Triton decoder never waits for the host.

Without CUDA the Triton kernels run in the interpreter on CPU tensors (see
conftest.py), at about 5 ms per encoder step and 10 ms per decoder step, so
streams stay small (1-lane streams have at most ~60 symbols).
"""

import contextlib
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

import lcrans  # noqa: E402
from lcrans import Decoder, Encoder, Model, gaussian, gpu, laplace, scale_grid  # noqa: E402

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no Triton device")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
INTERPRET_ON_CUDA = INTERPRET and DEV == "cuda"  # e.g. CUDA_VISIBLE_DEVICES="" on Windows
I32_MIN, I32_MAX = -(2**31), 2**31 - 1
LANES = [None, 1, 33, 64]


def _models(precision: int) -> dict:
    """Laplace, Gaussian and ragged from_pmf rows (nsym 0 .. 40, escape weight)."""
    rng = np.random.default_rng(precision)
    pmf = Model.from_pmf(
        rng.random((6, 40)) ** 3,
        rng.integers(-30, 30, 6),
        nsym=[0, 1, 5, 17, 40, 3],
        escape=0.05,
        precision=precision,
    )
    return {
        "laplace": laplace(scale_grid(), precision=precision),
        "gaussian": gaussian(scale_grid(n=20), precision=precision),
        "pmf": pmf,
    }


def _part(m: Model, n: int, seed: int):
    """``n`` symbols over random rows: half near the row centre, half uniform
    over the row range widened by 2 (escapes), plus int32 extremes."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m.n_rows, n).astype(np.int32)
    lo = m.vmin[idx].astype(np.int64)
    ns = m.nsym[idx].astype(np.int64)
    wide = rng.integers(lo - 2, lo + ns + 2)
    near = lo + ns // 2 + rng.integers(-2, 3, n)
    y = np.where(rng.random(n) < 0.5, wide, near)
    y[rng.random(n) < 0.03] = I32_MIN
    y[rng.random(n) < 0.03] = I32_MAX
    return y.astype(np.int32), idx


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def _encode_both(parts, lanes, numpy_parts=(), width=None):
    """(numba stream, Triton stream). Parts listed in ``numpy_parts`` are fed
    to the Triton encoder as numpy arrays (mixed input types)."""
    cpu_enc = Encoder(lanes=lanes, width=width)
    gpu_enc = Encoder(lanes=lanes, backend="triton", width=width)
    for k, (y, idx, m) in enumerate(parts):
        cpu_enc.add(y, idx, m)
        gpu_enc.add(*((y, idx) if k in numpy_parts else (_t(y), _t(idx))), m)
    return cpu_enc.finish(), gpu_enc.finish()


def _decode_numba(data, parts):
    dec = Decoder(data)
    for y, idx, m in parts:
        out = dec.decode(idx, m)
        assert isinstance(out, np.ndarray) and out.dtype == np.int32
        np.testing.assert_array_equal(out, y)
    assert dec.finish() == len(data)


def _decode_triton(data, parts, numpy_parts=()):
    dec = Decoder(data, backend="triton", device=DEV)
    for k, (y, idx, m) in enumerate(parts):
        if k in numpy_parts:  # numpy indexes: numpy out, decoded on the device
            out = dec.decode(idx, m)
            assert isinstance(out, np.ndarray)
        else:
            out = dec.decode(_t(idx), m)
            assert isinstance(out, torch.Tensor) and out.device.type == torch.device(DEV).type
            out = out.cpu().numpy()
        assert out.dtype == np.int32
        np.testing.assert_array_equal(out, y)
    assert dec.finish() == len(data)


def _check(parts, lanes, numpy_parts=(), width=None):
    """Every encoder x decoder pair round-trips, then the streams are equal."""
    a, b = _encode_both(parts, lanes, numpy_parts, width)
    for data in dict.fromkeys((a, b)):  # identical streams are decoded once
        _decode_numba(data, parts)
        _decode_triton(data, parts, numpy_parts)
    assert a == b, "numba and Triton streams differ"
    return a


@pytest.mark.parametrize("lanes", LANES)
@pytest.mark.parametrize("family", ["laplace", "gaussian", "pmf"])
@pytest.mark.parametrize("precision", [8, 16, 24])
def test_single_part(precision, family, lanes):
    m = _models(precision)[family]
    n = 40 if lanes in (None, 1) else 3 * lanes + 11  # partial last step
    y, idx = _part(m, n, seed=precision * 7 + n)
    data = _check([(y, idx, m)], lanes)
    if lanes is None:
        assert Decoder(data).lanes == 1  # the policy's answer at this size


def _layout(models: dict, lanes):
    """Five parts, three models, one reused; for ``N >= 33`` the boundaries
    fall mid-step and mid-block (lanes 17, 18, 38 and 51 of their step)."""
    N = lanes or 1
    sizes = [17, 1, 20, 13, 9] if N == 1 else [N + 17, 1, N + 20, 13, N - 5]
    names = ["laplace", "pmf", "gaussian", "laplace", "pmf"]
    return [(*_part(models[k], n, seed=31 * i + n), models[k]) for i, (k, n) in enumerate(zip(names, sizes))]


@pytest.mark.parametrize("lanes", LANES + [100])  # 100 lanes: 4 blocks, the last partial
@pytest.mark.parametrize("precision", [8, 16, 24])
def test_multi_part(precision, lanes):
    parts = _layout(_models(precision), lanes)
    data = _check(parts, lanes, numpy_parts=(1,))
    if lanes == 100:  # width 1 by default: one block per lane
        assert len(lcrans.format.read_stream(memoryview(data))[1]) == 100
        data = _check(parts, lanes, numpy_parts=(1,), width=32)
        assert len(lcrans.format.read_stream(memoryview(data))[1]) == 4


@pytest.mark.parametrize("lanes, width", [(None, None), (1, None), (5, 1), (33, 32), (64, 1)])
def test_heavy_escapes(lanes, width):
    """Most symbols escaped, far or next to the rows, under rows at the ends of int32 and
    rows with no regular symbol, in three parts (the third on a reused model): equal
    streams, decoded on both backends."""
    rng = np.random.default_rng(lanes or 0)
    edge = Model.from_pmf(np.ones((5, 3)), [I32_MIN, I32_MAX - 2, 0, I32_MIN, -4], nsym=[3, 3, 0, 0, 2],
                          escape=[0.5, 0.5, 1.0, 1.0, 0.3], precision=16)
    m = _models(16)["pmf"]
    parts = []
    for k, mm in enumerate((edge, m, edge)):
        n = 40 if lanes in (None, 1) else 3 * lanes + 7
        idx = rng.integers(0, mm.n_rows, n).astype(np.int32)
        far = rng.integers(I32_MIN, I32_MAX, n, endpoint=True) >> rng.integers(0, 32, n)
        near = mm.vmin[idx].astype(np.int64) + rng.integers(-3, mm.nsym[idx] + 3)
        y = np.where(rng.random(n) < 0.5, far, near)
        y[:4] = [I32_MIN, I32_MAX, I32_MIN + 1, I32_MAX - 1]
        parts.append((np.clip(y, I32_MIN, I32_MAX).astype(np.int32), idx, mm))
    data = _check(parts, lanes, width=width)
    assert lcrans.format.read_stream(memoryview(data))[2].size > sum(y.size for y, _, _ in parts) // 2


def test_default_policy_matches_estimate():
    """Both encoders pick the lane count from the same exact cost estimate."""
    m = _models(16)["pmf"]
    y, idx = _part(m, 50, seed=3)
    cost, bad, esc, cf = lcrans.cpu.prepare([(y, idx, m)], 50)
    gcost, gbad, gesc, gcf = gpu.prepare([(_t(y), _t(idx), m)], 50)
    assert (cost, bad, esc.tolist()) == (gcost, gbad, gesc.tolist())
    assert np.array_equal(cf, gcf.cpu().numpy())
    a, b = _encode_both([(y, idx, m)], None)
    est = (cost >> 16) + 8 * lcrans.format.pack_escapes(esc)[0].size
    assert a == b and Decoder(a).lanes == lcrans.default_lanes(50, est)


# ---------------------------------------------------------------- host sync
_LCRANS_DIR = os.path.dirname(os.path.abspath(lcrans.__file__))
_TORCH_DIR = os.path.dirname(os.path.abspath(torch.__file__))
_SYNC_METHODS = ("item", "tolist", "cpu", "numpy", "nonzero", "__bool__", "__int__", "__float__", "__index__")
_SYNC_FUNCS = ("nonzero", "masked_select", "unique")


def _called_from_lcrans() -> bool:
    """Whether the first caller frame outside torch (and this guard) is lcrans."""
    f = sys._getframe(2)
    while f is not None and f.f_code.co_filename.startswith(_TORCH_DIR):
        f = f.f_back
    return f is not None and f.f_code.co_filename.startswith(_LCRANS_DIR)


def _on_device(*args, **kwargs) -> bool:
    """On CUDA only CUDA tensors can make the host wait (host and pinned
    staging tensors are plain memory); in interpreter mode every tensor
    stands in for a device one."""
    t = args[0] if args else None
    return DEV == "cpu" or (isinstance(t, torch.Tensor) and t.is_cuda)


def _guard(name, orig, when=_on_device):
    def wrapped(*args, **kwargs):
        if when(*args, **kwargs) and _called_from_lcrans():
            raise AssertionError(f"lcrans synchronised with the host via {name}")
        return orig(*args, **kwargs)

    return wrapped


@contextlib.contextmanager
def _no_host_sync(monkeypatch):
    """Fail if lcrans code synchronises with the host.

    On CUDA, torch's sync debug mode turns every device sync into an error.
    In interpreter mode there is no device to wait for, so the check is
    structural: the Tensor methods and torch functions that force a sync on
    CUDA (``.item()``, ``.tolist()``, ``.cpu()``, ``bool(t)``, ``nonzero``,
    boolean-mask indexing, ...) raise when called from lcrans code. The
    Triton interpreter's own host copies (from triton frames) are allowed:
    on CUDA they are asynchronous kernel launches."""
    with monkeypatch.context() as mp:
        for name in _SYNC_METHODS:
            mp.setattr(torch.Tensor, name, _guard(f"Tensor.{name}", getattr(torch.Tensor, name)))
        for name in _SYNC_FUNCS:
            mp.setattr(torch, name, _guard(f"torch.{name}", getattr(torch, name)))
        mp.setattr(
            torch.Tensor,
            "__getitem__",
            _guard(
                "boolean-mask indexing",
                torch.Tensor.__getitem__,
                when=lambda t, i: isinstance(i, torch.Tensor) and i.dtype == torch.bool and _on_device(t),
            ),
        )
        if torch.cuda.is_available():
            torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.set_sync_debug_mode(0)


@pytest.mark.skipif(INTERPRET_ON_CUDA, reason="the interpreter's own copies of CUDA tensors sync")
@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("with_escapes", [False, True])
def test_triton_decode_never_syncs(with_escapes, fresh, monkeypatch):
    """``fresh``: the models' tables were never on the device (numba encode)
    before ``device_tables(DEV)``, with DEV an unindexed "cuda" on CUDA."""
    models = _models(16)
    parts = _layout(models, 100)  # 4 blocks, mid-step boundaries, several models
    if not with_escapes:  # the escape-free decode kernel variant
        g = models["gaussian"]
        parts = [(*_in_range(idx, g), g) for _, idx, _ in parts]
    if fresh:
        enc = Encoder(lanes=100, backend="numba")
        for y, idx, m in parts:
            enc.add(y, idx, m)
        data = enc.finish()
        assert not any(m._dev for m in models.values())
    else:
        data, _ = _encode_both(parts, 100)
    assert (len(lcrans.format.read_stream(memoryview(data))[2]) > 0) == with_escapes
    for m in models.values():  # one-time table upload (a blocking copy) outside the check
        m.device_tables(DEV)
    rows = [_t(idx) for _, idx, _ in parts]
    rows[2] = rows[2].to(torch.int16)  # narrow indexes convert on the device
    dec = Decoder(data, backend="triton", device=DEV)
    if DEV == "cpu":
        # Opening the decoder (first decode) fills host staging tensors, which
        # the structural check cannot tell from device ones; on CUDA the
        # opening stays inside the check, where the sync debug mode judges it.
        dec._open(rows[0])
    with _no_host_sync(monkeypatch):
        outs = [dec.decode(r, m) for r, (_, _, m) in zip(rows, parts)]
        with pytest.raises((AssertionError, RuntimeError)):  # the guard works: ok() syncs once
            dec._dec.ok()
        verdict = dec.close()  # the same check, left on the device
    for out, (y, _, _) in zip(outs, parts):
        np.testing.assert_array_equal(out.cpu().numpy(), y)
    assert isinstance(verdict, torch.Tensor) and bool(verdict)
    assert dec.finish() == len(data)


def _in_range(idx, m: Model):
    """Escape-free symbols for rows ``idx`` of ``m`` (and ``idx`` itself)."""
    rng = np.random.default_rng(len(idx))
    idx = np.clip(idx, 0, m.n_rows - 1).astype(np.int32)
    y = m.vmin[idx] + rng.integers(0, m.nsym[idx])
    return y.astype(np.int32), idx


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_tensors_on_a_non_current_gpu():
    """Triton launches on the current device; lcrans must switch to the
    tensors' device for every launch."""
    models = _models(16)
    parts = _layout(models, 100)
    want = _encode_both(parts, 100)[0]
    torch.cuda.set_device(0)
    enc = Encoder(lanes=100)
    for y, idx, m in parts:
        enc.add(torch.from_numpy(y).to("cuda:1"), torch.from_numpy(idx).to("cuda:1"), m)
    assert enc.finish() == want
    dec = Decoder(want)
    for y, idx, m in parts:
        out = dec.decode(torch.from_numpy(idx).to("cuda:1"), m)
        assert out.device == torch.device("cuda:1")
        np.testing.assert_array_equal(out.cpu().numpy(), y)
    assert dec.finish() == len(want)


# ---------------------------------------------------------------- CUDA streams
SLEEP = int(5e7)  # GPU cycles of torch.cuda._sleep: tens of ms
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _stream_case(n: int = 1 << 18):
    m = _models(16)["laplace"]
    rng = np.random.default_rng(5)
    idx = rng.integers(0, m.n_rows, n).astype(np.int32)
    y = rng.integers(-3, 4, n).astype(np.int32)
    y[::997] = I32_MAX  # escapes
    return m, y, idx


@cuda_only
@pytest.mark.parametrize("backend", ["auto", "numba"])
def test_encoder_add_and_finish_on_other_streams(backend):
    """Parts written and added on busy side streams (int64 symbols: their
    range count is device work too), `finish` on the default stream: it
    waits for each `add` without a host sync. Warm kernels: a cold load
    would hide a race."""
    m, y, idx = _stream_case()
    h = len(y) // 3
    enc = Encoder()
    enc.add(y[:h], idx[:h], m)
    enc.add(y[h:], idx[h:], m)
    ref = enc.finish()
    src = [(_t(y[:h]).long(), _t(idx[:h])), (_t(y[h:]), _t(idx[h:]).long())]

    def run(streams):
        enc = Encoder(backend=backend)
        for (sy, si), s in zip(src, streams):
            with torch.cuda.stream(s):
                ys, ii = torch.zeros_like(sy), torch.full_like(si, 10**6)
                torch.cuda._sleep(SLEEP)
                ys.copy_(sy)
                ii.copy_(si)
                enc.add(ys, ii, m)
        return enc.finish()

    cur = torch.cuda.current_stream()
    assert run([cur, cur]) == ref  # warm-up
    for _ in range(2):
        assert run([torch.cuda.Stream(), torch.cuda.Stream()]) == ref
        torch.cuda.synchronize()


@cuda_only
@pytest.mark.parametrize("close_only", [False, True])
def test_decoder_parts_on_other_streams(close_only):
    """Each part decoded (or `close` called) on another stream: every launch
    waits for the previous one's lane states, and the first for the upload."""
    m, y, idx = _stream_case()
    data = lcrans.encode(y, idx, m)
    rows = _t(idx)
    m.device_tables(DEV)
    np.testing.assert_array_equal(lcrans.decode(data, rows, m).cpu().numpy(), y)  # warm-up
    cuts = [0, len(y)] if close_only else [0, len(y) // 3, len(y) // 2, len(y)]
    for _ in range(2):
        dec = Decoder(data, device=DEV)
        outs = []
        for a, b in zip(cuts, cuts[1:]):
            with torch.cuda.stream(torch.cuda.Stream()):
                torch.cuda._sleep(SLEEP)
                outs.append(dec.decode(rows[a:b], m))
        with torch.cuda.stream(torch.cuda.Stream()):
            verdict = dec.close()
        torch.cuda.synchronize()
        assert bool(verdict)
        np.testing.assert_array_equal(torch.cat(outs).cpu().numpy(), y)


@pytest.mark.skipif(DEV != "cuda" or INTERPRET, reason="needs CUDA, compiled kernels")
@pytest.mark.parametrize(
    "parts, escapes, lanes",
    [(1, 0.0, None), (4, 0.0, None), (1, 1.0, None), (4, 1.0, None), (1, 0.01, "half-1"), (1, 0.0, "all")],
)
def test_device_memory_within_the_readme_estimate(parts, escapes, lanes):
    """README: `finish()` adds at most 12 B/symbol plus 13.25 B per lane plus
    4 B per output word and per escaped value, with several parts too, and
    with lanes forced high (n / 2 - 1 lanes take 3 steps: 6 B/symbol of
    regions). A decode holds the words, the escape offsets (8 B each), 9 B
    per lane and its outputs, plus 1 B/symbol of a part with escapes and 1 B
    per lane at the end. (Measured, B/symbol: finish 14.0007 at W = n / 2
    and no escape, 16.0006 with every symbol escaped, 20.59 at n / 2 - 1
    lanes and 1% escapes (estimate 20.63), 20.50 at n lanes (25.25); decode
    6.002, 9.005, 11.48 and 13.88 (estimate 14.0). Without the per-lane terms the
    estimates were exceeded by up to 6.6 B/symbol in finish and 9.9 in
    decode. The margin is allocator rounding.)"""
    n = {None: 1 << 22, "half-1": 1 << 21, "all": 1 << 20}[lanes]  # lanes <= 2**20
    N = {None: None, "half-1": n // 2 - 1, "all": n}[lanes]
    m = Model.from_pmf([[1.0, 1.0]], escape=1e6, precision=16)
    m.device_tables(DEV)
    m.device_tables(DEV, encode=True)
    y = np.where(np.random.default_rng(0).random(n) < escapes, 1000, 0).astype(np.int32)
    ys, rows = torch.from_numpy(y).to(DEV), torch.zeros(n, dtype=torch.int32, device=DEV)
    cuts = [k * n // parts for k in range(parts + 1)]
    enc = Encoder(lanes=N)
    for a, b in zip(cuts, cuts[1:]):
        enc.add(ys[a:b], rows[a:b], m)
    del ys
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    data = enc.finish()
    peak = torch.cuda.max_memory_allocated() - base
    L, _, esc, words, _, _, _ = lcrans.format.read_stream(memoryview(data))
    assert esc.size == int((y != 0).sum()) and L == (N or L)
    W, E = words.size, esc.size
    assert peak <= 12 * n + 13.25 * L + 4 * W + 4 * E + (1 << 20)
    del enc
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    dec = Decoder(data, device=DEV)
    outs = [dec.decode(rows[a:b], m) for a, b in zip(cuts, cuts[1:])]
    assert dec.finish() == len(data)
    peak = torch.cuda.max_memory_allocated() - base
    np.testing.assert_array_equal(torch.cat(outs).cpu().numpy(), y)
    part = max(np.diff(cuts)) if E else 0
    assert peak <= 4 * W + 8 * E + 9 * L + 4 * n + max(part, L) + (1 << 20)
