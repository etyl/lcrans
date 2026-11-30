"""lcrans.tune: per-machine GPU steps for backend="auto" routing."""

import json
import warnings

import numpy as np
import pytest

import lcrans
from lcrans import Decoder, Encoder, laplace, scale_grid, tune

torch = pytest.importorskip("torch")
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV = torch.device("cuda", 0)
STEPS = {(False, 1): 500.0, (False, 32): 510.0, (True, 1): 600.0, (True, 32): 800.0}
KEY = {"tune": 1, "gpu": "GPU", "sms": 4, "cpu": "CPU", "cpus": 8, "threads": 8, "triton": "3"}


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """Tuning on, an empty cache in ``tmp_path``, a fake device, key and
    probe (``calls`` counts the probes)."""
    pytest.importorskip("triton")  # steps() skips the probe without it
    calls = []
    monkeypatch.setenv("LCRANS_TUNE", "1")
    monkeypatch.setenv("LCRANS_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tune, "_mem", {})
    monkeypatch.setattr(tune, "_device", lambda d: DEV)
    monkeypatch.setattr(tune, "key", lambda d: dict(KEY))
    monkeypatch.setattr(tune, "default", lambda d: {k: 1000.0 for k in STEPS})
    monkeypatch.setattr(tune, "probe", lambda d=None: calls.append(d) or (dict(STEPS), True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return calls


def test_probe_once_then_memory_then_disk(fresh):
    assert tune.steps() == STEPS and tune.steps() == STEPS and len(fresh) == 1
    rec = json.loads(open(tune._path(KEY)).read())
    assert rec["key"] == KEY and rec["steps"]["dec32"] == 800.0
    tune._mem.clear()
    assert tune.steps() == STEPS and len(fresh) == 1  # from the file


def test_key_change_probes_again(fresh, monkeypatch):
    tune.steps()
    tune._mem.clear()
    monkeypatch.setattr(tune, "key", lambda d: {**KEY, "gpu": "other"})
    tune.steps()
    assert len(fresh) == 2


@pytest.mark.parametrize("text", ["{", '{"key": {}, "steps": {}}', "nan"])
def test_bad_cache_file_probes_again(fresh, text):
    path = tune._path(KEY)
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)
    assert tune.steps() == STEPS and len(fresh) == 1


def test_failed_probe_warns_once_and_uses_the_defaults(fresh, monkeypatch):
    monkeypatch.setattr(tune, "probe", lambda d=None: fresh.append(d) or 1 / 0)
    with pytest.warns(UserWarning, match="probe failed"):
        assert tune.steps() == {k: 1000.0 for k in STEPS}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tune.steps()
    assert len(fresh) == 1


def test_clamped_probe_is_used_but_not_saved(fresh, monkeypatch):
    monkeypatch.setattr(tune, "probe", lambda d=None: fresh.append(d) or (dict(STEPS), False))
    with pytest.warns(UserWarning, match="bounds"):
        assert tune.steps() == STEPS
    tune._mem.clear()
    with pytest.warns(UserWarning, match="bounds"):
        tune.steps()
    assert len(fresh) == 2


def test_tune_off(fresh, monkeypatch):
    monkeypatch.setenv("LCRANS_TUNE", "0")
    assert tune.steps() == {k: 1000.0 for k in STEPS} and not fresh


def test_on_host_follows_the_steps():
    slow_gpu = {k: 1e9 for k in STEPS}
    fast_gpu = {k: 1e-9 for k in STEPS}
    for lanes, w in ((32, 1), (256, 32), (4096, 32)):
        assert lcrans.coder.on_host(lanes, w, True, threads=8, steps=slow_gpu)
        assert not lcrans.coder.on_host(lanes, w, True, threads=8, steps=fast_gpu)
    assert tune._crossover(slow_gpu, True, 32, 8) == 1 << 16
    assert tune._crossover(fast_gpu, True, 32, 8) == 32


@cuda_only
def test_routes_are_byte_identical(monkeypatch):
    """The forced host route and Triton write the same bytes and decode the
    same values, whatever the steps."""
    m = laplace(scale_grid(), precision=24)
    rng = np.random.default_rng(1)
    s = np.exp(rng.uniform(np.log(0.11), np.log(64.0), 50_000))
    y = torch.from_numpy(np.round(rng.laplace(0, s)).astype(np.int32)).cuda()
    idx = torch.from_numpy(m.index(s)).cuda()
    from lcrans import cpu, gpu

    calls = []
    for be in (cpu, gpu):
        monkeypatch.setattr(be, "encode", (lambda f, tag: lambda *a: calls.append(tag) or f(*a))(be.encode, be))
    for width in (1, 32):
        out = []
        for st, route in (({k: np.inf for k in STEPS}, cpu), ({k: 0.0 for k in STEPS}, gpu)):
            monkeypatch.setattr(tune._forced, "steps", st, raising=False)
            e = Encoder(lanes=256, width=width)
            e.add(y, idx, m)
            data = e.finish()
            assert calls.pop() is route
            d = Decoder(data, device="cuda")
            got = d.decode(idx, m)
            assert d._gpu == (st[True, width] == 0.0)
            d.finish()
            out.append((data, got))
        assert out[0][0] == out[1][0] and torch.equal(out[0][1], y) and torch.equal(out[1][1], y)


@cuda_only
@pytest.mark.slow
def test_real_probe():
    st, _ = tune.probe()
    base = tune.default(DEV)
    assert set(st) == set(STEPS)
    for k, v in st.items():
        assert tune._CLAMP[0] * base[k] <= v <= tune._CLAMP[1] * base[k]
