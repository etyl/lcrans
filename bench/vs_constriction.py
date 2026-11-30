"""lcrans vs constriction: size and speed.

c-param: constriction's QuantizedLaplace/Gaussian. c-table: constriction Categorical on
lcrans' tables (same probabilities, escapes counted as lcrans codes them).

    python bench/vs_constriction.py --log2n 0 4 8 12 16 20 22
"""

from __future__ import annotations

import argparse
import time

import constriction
import numba
import numpy as np

import lcrans

RADIUS = 4096  # c-param support


def best(fn, repeat):
    out = fn()
    t = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        t = min(t, time.perf_counter() - t0)
    return t, out


def escape_bytes(y, idx, m):
    r = idx.astype(np.int64)
    s = y.astype(np.int64) - m.vmin[r]
    esc = (s < 0) | (s >= m.nsym[r])
    return lcrans.format.pack_escapes(np.where(s < 0, s, s - m.nsym[r])[esc])[0].size


def table_models(m):
    out = []
    for r in range(len(m.nsym)):
        c = m.cdf[m.start[r] : m.start[r] + m.nsym[r] + 2].astype(np.int64)
        out.append(constriction.stream.model.Categorical(np.diff(c).astype(np.float32), perfect=False))
    return out


def c_table(y, idx, m, models):
    order = np.argsort(idx, kind="stable")
    rows, starts = np.unique(idx[order], return_index=True)
    bounds = list(zip(rows, starts, list(starts[1:]) + [len(y)]))
    r = idx[order]
    s = y[order].astype(np.int64) - m.vmin[r]
    sym = np.where((s < 0) | (s >= m.nsym[r]), m.nsym[r], s).astype(np.int32)

    def enc():
        e = constriction.stream.stack.AnsCoder()
        for r, a, b in reversed(bounds):
            e.encode_reverse(sym[a:b], models[r])
        return e.get_compressed()

    def dec(words):
        d = constriction.stream.stack.AnsCoder(words)
        out = np.empty(len(y), np.int32)
        for r, a, b in bounds:
            out[a:b] = d.decode(models[r], b - a)
        return out

    return enc, dec, sym


def c_param(y, scale, family):
    cls = constriction.stream.model.QuantizedLaplace if family == "laplace" else constriction.stream.model.QuantizedGaussian
    model = cls(-RADIUS, RADIUS + 1)
    mean = np.zeros(len(y))

    def enc():
        e = constriction.stream.stack.AnsCoder()
        e.encode_reverse(y, model, mean, scale)
        return e.get_compressed()

    def dec(words):
        return constriction.stream.stack.AnsCoder(words).decode(model, mean, scale)

    return enc, dec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log2n", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 22])
    ap.add_argument("--family", nargs="+", default=["laplace", "gaussian"])
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    grid = lcrans.scale_grid()
    threads = numba.get_num_threads()
    print(f"{'family':9}{'n':>9} {'coder':12}{'bytes':>10}{'bits/sym':>10}{'ideal':>9}{'over %':>8}"
          f"{'enc us':>11}{'dec us':>11}{'enc Ms/s':>10}{'dec Ms/s':>10}")
    for family in a.family:
        m = getattr(lcrans, family)(grid)
        models = table_models(m)
        for log2n in a.log2n:
            n = 1 << log2n
            s = np.exp(rng.uniform(np.log(0.11), np.log(64.0), n))
            y = np.round(rng.laplace(0, s) if family == "laplace" else rng.normal(0, s)).astype(np.int32)
            idx = m.index(s)
            ideal = m.bits(y, idx)
            rep = a.repeat if n >= 1 << 16 else 50
            rows = []
            for nt in (threads, 1):
                numba.set_num_threads(nt)
                te, data = best(lambda: lcrans.encode(y, idx, m), rep)
                td, out = best(lambda: lcrans.decode(data, idx, m), rep)
                assert np.array_equal(out, y)
                rows.append((f"lcrans x{nt}", len(data), te, td))
            numba.set_num_threads(threads)
            enc, dec, sym = c_table(y, idx, m, models)
            te, w = best(enc, rep)
            td, out = best(lambda: dec(w), rep)
            assert np.array_equal(out, sym)
            rows.append(("c-table", 4 * len(w) + escape_bytes(y, idx, m), te, td))
            enc, dec = c_param(y, grid[idx], family)
            te, w = best(enc, rep)
            td, out = best(lambda: dec(w), rep)
            assert np.array_equal(out, y)
            rows.append(("c-param", 4 * len(w), te, td))
            for name, nb, te, td in rows:
                print(f"{family:9}{n:>9} {name:12}{nb:>10}{8 * nb / n:>10.4f}{ideal / n:>9.4f}"
                      f"{100 * (8 * nb / ideal - 1):>8.2f}{te * 1e6:>11.1f}{td * 1e6:>11.1f}"
                      f"{n / te / 1e6:>10.1f}{n / td / 1e6:>10.1f}")


if __name__ == "__main__":
    main()
