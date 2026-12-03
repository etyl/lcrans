"""Rows past a scale model's last one: ``Split(base, rows, octave)``.

Row ``i`` of a split model with ``i > L = base.n_rows - 1`` stands for ``base``'s scale grid
continued ``i - L`` steps (``octave`` steps per doubling of the scale). Such a symbol ``k`` is
coded as two parts of the stream: ``q = (k + 2**r // 2) >> r`` under base row ``i - octave r``,
``r = ceil((i - L) / octave)``, then (if any of the part's rows has ``r > 0``) its low bits
``(k + 2**r // 2) & (2**r - 1)`` under a uniform ``r``-bit row: a Laplace at scale ``b``
binned in ``2**r`` wide bins, ``b / 2**r`` within base's last octave. Rows ``<= L`` code as
``base``.
"""

from __future__ import annotations

import numpy as np

from .model import Model, _host


def _is_torch(a) -> bool:
    return type(a).__module__.startswith("torch")


def _where(c, a, b):
    if _is_torch(c):
        import torch

        return torch.where(c, a, b)
    return np.where(c, a, b)


def _i64(a):
    if _is_torch(a):
        import torch

        return a.detach().reshape(-1).to(torch.int64)
    return np.asarray(a).reshape(-1).astype(np.int64)


class Split:
    """``base`` (a `Model` on an increasing scale grid) extended to ``rows`` rows by
    binning (see module doc). Encoder.add / Decoder.decode take it like a `Model`."""

    def __init__(self, base: Model, rows: int, octave: int):
        if not isinstance(base, Model):
            raise TypeError("base must be an lcrans.Model")
        rows, octave = int(rows), int(octave)
        self.last = base.n_rows - 1
        if rows < base.n_rows or octave < 1 or self.last + 1 < octave:
            raise ValueError("need rows >= base.n_rows and 1 <= octave <= base.n_rows")
        self.base, self.n_rows, self.octave, self.precision = base, rows, octave, base.precision
        i = np.arange(rows)
        self.low = (np.maximum(i - self.last, 0) + octave - 1) // octave
        if self.low[-1] >= self.precision:
            raise ValueError("rows past base reach 2**precision wide bins")
        self.row = i - octave * self.low  # base row of the high part
        self.start, self.vmin, self.nsym = base.start[self.row], base.vmin[self.row], base.nsym[self.row]
        self.cost = base.cost
        c = np.arange(int(self.low[-1]) + 1)
        self.uniform = Model.from_pmf(np.ones((c.size, 1 << int(c[-1]))), nsym=1 << c, precision=self.precision)
        for a in (self.low, self.row, self.start, self.vmin, self.nsym):
            a.flags.writeable = False
        self._dev: dict = {}

    def parts(self, indexes):
        """int64 ``(base rows, low bits)`` of flat ``indexes`` (base row -1 if out of range)."""
        i = _i64(indexes)
        d = i - self.last
        r = (d * (d > 0) + self.octave - 1) // self.octave
        t = i - self.octave * r
        return _where((i < 0) | (i >= self.n_rows), t * 0 - 1, t), r

    def split(self, symbols, r):
        """int64 ``(high, low)`` parts of flat ``symbols`` at low bits ``r``."""
        v = _i64(symbols) + ((1 << r) >> 1)
        return v >> r, v & ((1 << r) - 1)

    def join(self, high, low, r):
        """int64 symbols from their parts (``low`` None: all ``r`` are 0)."""
        k = _i64(high) << r
        return k if low is None else k + _i64(low) - ((1 << r) >> 1)

    def bits(self, symbols, indexes) -> float:
        """As `Model.bits`: the high parts' payload plus ``r`` bits per low part."""
        t, r = self.parts(_host(indexes))
        high, _ = self.split(_host(symbols), r)
        return self.base.bits(high, t) + float(r.sum())

    def device_tables(self, device, encode: bool = False) -> dict:
        """`Model.device_tables` of base, with ``start, vmin, nsym, low, row`` per split row
        (``start`` indexes base's ``cost`` / ``cdf``)."""
        import torch

        t = dict(self.base.device_tables(device, encode))
        key = str(t["start"].device)
        cols = self._dev.get(key)
        if cols is None:
            cols = self._dev.setdefault(key, {n: torch.from_numpy(np.array(getattr(self, n), np.int64)).to(key)
                                              for n in ("start", "vmin", "nsym", "low", "row")})
        t.update(cols)
        return t

    def __repr__(self) -> str:
        return f"Split({self.base!r}, rows={self.n_rows}, octave={self.octave})"
