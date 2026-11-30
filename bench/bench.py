"""lcrans throughput and bits/sym vs ideal and entropy, numba and Triton.

    python bench/bench.py --log2n 20 22 24 --family laplace gaussian
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

import lcrans


def _entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _stats(y: np.ndarray, idx: np.ndarray, m: lcrans.Model) -> dict:
    r = idx.astype(np.int64)
    s = y.astype(np.int64) - m.vmin[r]
    esc = (s < 0) | (s >= m.nsym[r])
    ideal = m.bits(y, idx)
    _, counts = np.unique(y, return_counts=True)
    _, joint = np.unique(np.stack([r, y]), axis=1, return_counts=True)
    _, rows = np.unique(r, return_counts=True)
    n = len(y)
    h_cond = _entropy(joint) - _entropy(rows)  # H(y, row) - H(row)
    return {"ideal": ideal / n, "H(y)": _entropy(counts), "H(y|row)": h_cond, "escapes": int(esc.sum())}


def _time(fn, repeat: int, sync=None) -> tuple[float, object]:
    out = fn()  # warm-up (and numba / Triton compilation)
    best = float("inf")
    for _ in range(repeat):
        if sync:
            sync()
        t = time.perf_counter()
        out = fn()
        if sync:
            sync()
        best = min(best, time.perf_counter() - t)
    return best, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log2n", type=int, nargs="+", default=[20, 22, 24], help="symbol counts (powers of 2)")
    ap.add_argument("--family", nargs="+", default=["laplace", "gaussian"], choices=["laplace", "gaussian"])
    ap.add_argument("--precision", type=int, default=24)
    ap.add_argument("--scale-range", type=float, nargs=2, default=[0.11, 64.0], help="per-symbol scales, log-uniform")
    ap.add_argument("--lanes", type=int, default=None, help="force a lane count (default: the lane policy)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    gpu = not args.no_gpu and torch.cuda.is_available()
    rng = np.random.default_rng(args.seed)
    head = f"{'family':9}{'n':>10}{'backend':>9}{'lanes':>7}{'bits/sym':>10}{'ideal':>8}{'H(y|r)':>8}{'H(y)':>7}"
    head += f"{'enc Msym/s':>12}{'dec Msym/s':>12}{'enc MB/s':>10}{'dec MB/s':>10}"
    print(head)
    for family in args.family:
        model = getattr(lcrans, family)(lcrans.scale_grid(), precision=args.precision)
        for log2n in args.log2n:
            n = 1 << log2n
            lo, hi = np.log(args.scale_range[0]), np.log(args.scale_range[1])
            s = np.exp(rng.uniform(lo, hi, n))
            y = np.round(rng.laplace(0, s) if family == "laplace" else rng.normal(0, s)).astype(np.int32)
            idx = model.index(s)
            st = _stats(y, idx, model)
            runs = [("numba", y, idx, None)]
            if gpu:
                runs.append(("triton", torch.from_numpy(y).cuda(), torch.from_numpy(idx).cuda(), torch.cuda.synchronize))
            for name, yy, ii, sync in runs:
                t_enc, data = _time(lambda: lcrans.encode(yy, ii, model, lanes=args.lanes), args.repeat, sync)
                t_dec, out = _time(lambda: lcrans.decode(data, ii, model), args.repeat, sync)
                assert np.array_equal(out.cpu().numpy() if name == "triton" else out, y)
                lanes = lcrans.Decoder(data).lanes
                mb = len(data) / 1e6
                print(
                    f"{family:9}{n:>10}{name:>9}{lanes:>7}{8 * len(data) / n:>10.4f}{st['ideal']:>8.4f}"
                    f"{st['H(y|row)']:>8.4f}{st['H(y)']:>7.3f}{n / t_enc / 1e6:>12.1f}{n / t_dec / 1e6:>12.1f}"
                    f"{mb / t_enc:>10.1f}{mb / t_dec:>10.1f}"
                )


if __name__ == "__main__":
    main()
