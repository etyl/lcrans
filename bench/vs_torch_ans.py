"""lcrans vs torch_ans (https://github.com/worldlife123/torch_ans): size and speed.

torch_ans runs its README config on lcrans' tables (same probabilities as ``lcrans 16``).
``tensor`` rows skip byte serialization. ``states``: independent rANS states.

    pip install torch_ans
    python bench/vs_torch_ans.py --shape 192x16x16 320x32x32 320x64x64
"""

from __future__ import annotations

import argparse
import time

import numba
import numpy as np
import torch
from torch_ans.utils import TorchANSInterface

import lcrans

CPU_TA = dict(impl="rans64", freq_precision=16, num_interleaves=4)
GPU_TA = dict(impl="rans32_16", freq_precision=15, num_interleaves=32)


def best(fn, repeat, sync=None):
    out = fn()
    t = float("inf")
    for _ in range(repeat):
        if sync:
            sync()
        t0 = time.perf_counter()
        out = fn()
        if sync:
            sync()
        t = min(t, time.perf_counter() - t0)
    return t, out


def cdf_rows(m):
    w = int(m.nsym.max()) + 2
    cdf = np.zeros((m.n_rows, w), np.int32)
    for r in range(m.n_rows):
        k = m.nsym[r] + 2
        cdf[r, :k] = m.cdf[m.start[r] : m.start[r] + k]
        cdf[r, k:] = 1 << m.precision
    return cdf, m.nsym + 2, m.vmin.copy()


def ta_coder(m, device, cfg, rows):
    # init_params(pmf) overflows int32 on p~1 rows and hangs: configure it on a flat pmf,
    # then set_cdfs lcrans' cdfs with the inverse-CDF table appended at each row's size.
    assert m.precision == cfg["freq_precision"]
    c = TorchANSInterface(device=device, num_parallel_states=rows, inverse_cdf_precision="auto", bypass_coding=True,
                          **cfg)
    w = int(m.nsym.max())
    c.init_params(*(t.to(device) for t in (torch.ones(m.n_rows, w), torch.full((m.n_rows,), w, dtype=torch.int32),
                                            torch.zeros(m.n_rows, dtype=torch.int32))))
    t0 = time.perf_counter()
    cdf, sizes, offsets = cdf_rows(m)
    q = c.inverse_cdf_precision if c.impl_use_inverse_cdf else None
    tab = 0 if q is None else 1 << q
    full = np.zeros((m.n_rows, cdf.shape[1] + tab), np.int32)
    for r in range(m.n_rows):
        k = sizes[r]
        full[r, :k] = cdf[r, :k]
        if q is not None:
            starts = np.arange(tab, dtype=np.int64) << (m.precision - q)
            full[r, k : k + tab] = np.searchsorted(cdf[r, :k], starts, side="right") - 1
    c.set_cdfs(torch.from_numpy(full), torch.from_numpy(sizes.astype(np.int32)), torch.from_numpy(offsets))
    return c, time.perf_counter() - t0


def rows_for(n, spr, cap):
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0 and n // (b * 2) >= spr:
        b *= 2
    return b


def lc_run(y, idx, m, repeat, sync, **kw):
    be = kw.get("backend", "auto")

    def dec(data):
        d = lcrans.Decoder(data, backend=be)
        out = d.decode(idx, m)
        d.finish()
        return out

    te, data = best(lambda: lcrans.encode(y, idx, m, **kw), repeat, sync)
    td, out = best(lambda: dec(data) if kw else lcrans.decode(data, idx, m), repeat, sync)
    assert np.array_equal(out.cpu().numpy() if hasattr(out, "cpu") else out, y if isinstance(y, np.ndarray)
                          else y.cpu().numpy())
    return lcrans.Decoder(data).lanes, len(data), te, td


def ta_run(y, idx, m, dev, cfg, rows, repeat, sync):
    c, tb = ta_coder(m, dev, cfg, rows)
    ys = torch.from_numpy(y).to(dev).reshape(rows, -1)
    xs = torch.from_numpy(idx).to(dev).reshape(rows, -1)
    te, enc = best(lambda: c.encode_with_indexes(ys, xs), repeat, sync)
    td, out = best(lambda: c.decode_with_indexes(enc, xs), repeat, sync)
    assert torch.equal(out.cpu(), ys.cpu())
    tte, st = best(lambda: c.encode(ys, dist_indexes=xs), repeat, sync)
    ttd, out = best(lambda: c.decode(st.clone(), dist_indexes=xs), repeat, sync)
    assert torch.equal(out.cpu(), ys.cpu())
    return tb, len(enc), te, td, tte, ttd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", nargs="+", default=["192x16x16", "320x32x32", "320x64x64"])
    ap.add_argument("--family", nargs="+", default=["laplace", "gaussian"], choices=["laplace", "gaussian"])
    ap.add_argument("--precision", type=int, default=24, help="lcrans' own precision")
    ap.add_argument("--threads", type=int, default=numba.get_num_threads())
    ap.add_argument("--cpu-spr", type=int, default=8192, help="torch_ans CPU: min symbols per row (rows <= threads)")
    ap.add_argument("--gpu-spr", type=int, nargs="+", default=[16384, 4096], help="CUDA: symbols per 32 states")
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()

    numba.set_num_threads(a.threads)
    torch.set_num_threads(a.threads)
    gpu = not a.no_gpu and torch.cuda.is_available()
    ta_cuda = gpu
    rng = np.random.default_rng(0)
    grid = lcrans.scale_grid()
    lcrans.laplace(grid)
    print(f"# threads {a.threads}, torch {torch.__version__}, "
          + (torch.cuda.get_device_name() if gpu else "no CUDA"))
    print(f"{'family':9}{'shape':>11}{'n':>9} {'dev':5}{'coder':21}{'states':>7}{'tables ms':>10}{'bytes':>9}"
          f"{'bits/sym':>9}{'ideal':>8}{'over %':>7}{'enc Ms/s':>9}{'dec Ms/s':>9}")
    for family in a.family:
        build = getattr(lcrans, family)
        ref = build(grid, precision=24)
        for shape in a.shape:
            n = int(np.prod([int(d) for d in shape.lower().split("x")]))
            s = np.exp(rng.uniform(np.log(0.11), np.log(64.0), n))
            y = np.round(rng.laplace(0, s) if family == "laplace" else rng.normal(0, s)).astype(np.int32)
            idx = ref.index(s)
            ideal = ref.bits(y, idx)
            out = []

            def tables(p):
                t0 = time.perf_counter()
                m = build(grid, precision=p)
                return m, time.perf_counter() - t0

            pc = CPU_TA["freq_precision"]
            for p in dict.fromkeys([a.precision, pc]):
                m, tb = tables(p)
                lanes, nb, te, td = lc_run(y, idx, m, a.repeat, None)
                out.append(("cpu", f"lcrans {p}", lanes, tb, nb, te, td))
            rows = rows_for(n, a.cpu_spr, a.threads)
            tb, nb, te, td, tte, ttd = ta_run(y, idx, tables(pc)[0], "cpu", CPU_TA, rows, a.repeat, None)
            k = rows * CPU_TA["num_interleaves"]
            out.append(("cpu", f"ta r64x4 {pc}", k, tb, nb, te, td))
            out.append(("cpu", f"ta r64x4 {pc} tensor", k, tb, nb, tte, ttd))
            if gpu:
                sync = torch.cuda.synchronize
                yc, ic = torch.from_numpy(y).cuda(), torch.from_numpy(idx).cuda()
                m, tb = tables(a.precision)
                lanes, nb, te, td = lc_run(yc, ic, m, a.repeat, sync)
                out.append(("cuda", f"lcrans {a.precision} auto", lanes, tb, nb, te, td))
                pg = GPU_TA["freq_precision"]
                for spr in a.gpu_spr:
                    rows = rows_for(n, spr, 1 << 16)
                    k = rows * GPU_TA["num_interleaves"]
                    lanes, nb, te, td = lc_run(yc, ic, m, a.repeat, sync, lanes=k, backend="triton")
                    out.append(("cuda", f"lcrans {a.precision} triton", lanes, tb, nb, te, td))
                    if not ta_cuda:
                        continue
                    try:
                        tb2, nb, te, td, tte, ttd = ta_run(y, idx, tables(pg)[0], "cuda", GPU_TA, rows, a.repeat, sync)
                    except RuntimeError as e:  # torch_ans has no CUDA build and cannot compile one
                        ta_cuda = False
                        print(f"# skipping torch_ans on CUDA: {str(e).splitlines()[0]}")
                        continue
                    out.append(("cuda", f"ta r3216x32 {pg}", k, tb2, nb, te, td))
                    out.append(("cuda", f"ta r3216x32 {pg} tensor", k, tb2, nb, tte, ttd))
            for dev, name, k, tb, nb, te, td in out:
                print(f"{family:9}{shape:>11}{n:>9} {dev:5}{name:21}{k:>7}{tb * 1e3:>10.1f}{nb:>9}"
                      f"{8 * nb / n:>9.4f}{ideal / n:>8.4f}{100 * (8 * nb / ideal - 1):>7.2f}"
                      f"{n / te / 1e6:>9.1f}{n / td / 1e6:>9.1f}")


if __name__ == "__main__":
    main()
