"""Per-machine GPU step costs for ``backend="auto"`` routing (`coder.on_host`).

Probed once per machine, cached under ``LCRANS_CACHE_DIR`` (default ``~/.cache/lcrans``);
``LCRANS_TUNE=0`` uses the built-in table. Routing never changes the bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import threading
import time
import warnings

from . import cpu

TUNE_VERSION = 1  # bump when kernel speed changes
_N = 1 << 20  # symbols per probe run
_LANES = 256  # probe lanes
_CLAMP = (0.25, 4.0)  # bounds of measured / built-in step
_KEYS = ((False, 1), (False, 32), (True, 1), (True, 32))  # (decode, width)
_lock = threading.Lock()
_mem: dict = {}  # device -> steps
_forced = threading.local()  # .steps overrides `steps` on this thread


def _name(k) -> str:
    return f"{'dec' if k[0] else 'enc'}{k[1]}"


def _torch():
    import torch

    return torch


def _device(device):
    torch = _torch()
    dev = torch.device(device) if device is not None else torch.device("cuda")
    return torch.device("cuda", torch.cuda.current_device()) if dev.index is None else dev


def default(device) -> dict:
    from .coder import GPU_STEP_NS

    arch = _torch().cuda.get_device_capability(device)[0]
    return dict(GPU_STEP_NS[min(max(int(arch), 7), 8)])


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def key(device) -> dict:
    import triton

    p = _torch().cuda.get_device_properties(device)
    return {"tune": TUNE_VERSION, "gpu": p.name, "sms": p.multi_processor_count,
            "cpu": _cpu_name(), "cpus": os.cpu_count(), "threads": cpu.THREADS,
            "triton": triton.__version__}


def _path(k: dict) -> str:
    h = hashlib.sha1(json.dumps(k, sort_keys=True).encode()).hexdigest()[:16]
    d = os.environ.get("LCRANS_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "lcrans")
    return os.path.join(d, f"tune-{h}.json")


def _load(k: dict):
    try:
        with open(_path(k)) as f:
            rec = json.load(f)
        if rec["key"] != k:
            return None
        st = {kk: float(rec["steps"][_name(kk)]) for kk in _KEYS}
        return st if all(math.isfinite(v) and v > 0 for v in st.values()) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save(k: dict, st: dict, seconds: float) -> None:
    path = _path(k)
    rec = {"key": k, "steps": {_name(kk): st[kk] for kk in _KEYS},
           "probe": {"symbols": _N, "lanes": _LANES, "seconds": round(seconds, 2)}}
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, path)
    except OSError as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        warnings.warn(f"lcrans: could not save the GPU probe to {path} ({e}); set LCRANS_CACHE_DIR "
                      "to a writable directory, or every process probes again", stacklevel=3)


def probe(device=None) -> tuple[dict, bool]:
    """Measure ``device``'s ``{(decode, width): ns}`` steps (uncached).

    Returns ``(steps, ok)``; ``ok`` is False if a step was clamped to ``_CLAMP``."""
    import numba
    import numpy as np

    from .coder import HOST_NS, HOST_THREAD_NS, Decoder, Encoder
    from .model import laplace, scale_grid

    torch = _torch()
    dev = _device(device)
    rng = np.random.default_rng(0)
    model = laplace(scale_grid(), precision=24)
    s = np.exp(rng.uniform(np.log(0.11), np.log(64.0), _N))
    y = torch.from_numpy(np.round(rng.laplace(0, s)).astype(np.int32)).to(dev)
    idx = torch.from_numpy(model.index(s)).to(dev)
    model.device_tables(dev)
    model.device_tables(dev, encode=True)
    host = {kk: math.inf for kk in _KEYS}  # makes auto pick the host route

    def best(fn) -> float:
        t = math.inf
        for _ in range(4):
            torch.cuda.synchronize(dev)
            a = time.perf_counter()
            fn()
            torch.cuda.synchronize(dev)
            t = min(t, time.perf_counter() - a)
        return t

    def enc(width, backend):
        e = Encoder(lanes=_LANES, width=width, backend=backend)
        e.add(y, idx, model)
        return e.finish()

    def dec(data, backend):
        d = Decoder(data, device=dev, backend=backend)
        d.decode(idx, model)
        d.finish()

    base, out, ok = default(dev), {}, True
    t, n0 = cpu.THREADS, numba.get_num_threads()
    numba.set_num_threads(t)
    _forced.steps = None
    try:
        with torch.cuda.device(dev):
            for decode, width in _KEYS:
                data = enc(width, "triton")
                run = (lambda be: dec(data, be)) if decode else (lambda be: enc(width, be))
                _forced.steps = host
                t_host = best(lambda: run("auto"))
                _forced.steps = None
                t_gpu = best(lambda: run("triton"))
                blocks = -(-_LANES // width)
                busy = blocks / -(-blocks // t)
                st = _LANES * (HOST_NS + HOST_THREAD_NS / busy) * t_gpu / t_host
                b = base[decode, width]
                out[decode, width] = min(max(st, _CLAMP[0] * b), _CLAMP[1] * b)
                ok = ok and out[decode, width] == st
    finally:
        _forced.steps = None
        numba.set_num_threads(n0)
    return out, ok


def steps(device=None) -> dict:
    """The ``{(decode, width): ns}`` steps `on_host` uses for ``device`` (default: current CUDA).

    Probed once per machine; built-in with ``LCRANS_TUNE=0``, without Triton, while another
    thread probes, or if the probe fails."""
    forced = getattr(_forced, "steps", None)
    if forced is not None:
        return forced
    dev = _device(device)
    st = _mem.get(dev)
    if st is not None:
        return st
    if (os.environ.get("LCRANS_TUNE", "1") == "0" or importlib.util.find_spec("triton") is None
            or _torch().cuda.is_current_stream_capturing()):
        return default(dev)
    if not _lock.acquire(blocking=False):
        return default(dev)
    try:
        if dev not in _mem:
            try:
                k = key(dev)
                st = _load(k)
                if st is None:
                    a = time.perf_counter()
                    st, ok = probe(dev)
                    if ok:
                        _save(k, st, time.perf_counter() - a)
                    else:
                        warnings.warn("lcrans: the GPU probe hit its bounds (a busy machine?); not "
                                      "saved, run `python -m lcrans.tune --force` when idle", stacklevel=2)
            except Exception as e:
                warnings.warn(f"lcrans: GPU probe failed ({e!r}); using the built-in routing costs",
                              stacklevel=2)
                st = default(dev)
            _mem[dev] = st
        return _mem[dev]
    finally:
        _lock.release()


def _crossover(st: dict, decode: bool, width: int, threads: int) -> int:
    """Fewest lanes (a multiple of ``width``) that `on_host` sends to the GPU."""
    from .coder import on_host

    lanes = width
    while lanes < 1 << 16 and on_host(lanes, width, decode, threads=threads, steps=st):
        lanes += width
    return lanes


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m lcrans.tune", description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default=None, help="CUDA device (default: the current one)")
    ap.add_argument("--force", action="store_true", help="probe again even if cached")
    args = ap.parse_args(argv)
    os.environ["LCRANS_TUNE"] = "1"
    dev = _device(args.device)
    k = key(dev)
    if args.force:
        _mem.pop(dev, None)
        try:
            os.remove(_path(k))
        except OSError:
            pass
    st = steps(dev)
    base, t = default(dev), cpu.threads()
    print(f"{_path(k)}\n{json.dumps(k)}")
    print(f"{'':6}{'step ns':>9}{'built-in':>10}{'GPU from lanes':>16}  ({t} host threads)")
    for kk in _KEYS:
        print(f"{_name(kk):6}{st[kk]:9.0f}{base[kk]:10.0f}{_crossover(st, *kk, t):16}")


if __name__ == "__main__":
    main()
