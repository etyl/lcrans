"""Public encoder/decoder: input checks, lane policy, backend dispatch.

Host inputs run on numba (`lcrans.cpu`), CUDA inputs or ``backend="triton"`` on Triton.
"""

from __future__ import annotations

import math
import operator

import numpy as np

from . import cpu
from .format import (BLOCK, COST_FRAC, MAX_LANES, as_buffer, check_width, default_lanes, default_width,
                     read_stream_width, write_stream)
from .model import INT32_MAX, INT32_MIN, Model
from .split import Split

_BACKENDS = ("auto", "numba", "triton")
_I32 = np.dtype(np.int32)
_FAST = True  # one-lane fast path
# backend="auto" cost model: host HOST_NS + HOST_THREAD_NS / t ns per symbol on t busy threads vs.
# GPU_STEP_NS[cc major][decode, width] ns per lane step (`lcrans.tune` measures the latter).
HOST_NS = 1.2
HOST_THREAD_NS = 12.0
GPU_STEP_NS = {
    7: {(False, 1): 700.0, (False, BLOCK): 700.0, (True, 1): 1000.0, (True, BLOCK): 1250.0},
    8: {(False, 1): 700.0, (False, BLOCK): 700.0, (True, 1): 650.0, (True, BLOCK): 900.0},
}
STAGE_CHUNK = 1 << 21  # symbols per pinned chunk when host-decoding CUDA indexes


def _is_torch(a) -> bool:
    return type(a).__module__.startswith("torch")


def _on_cuda(a) -> bool:
    return _is_torch(a) and a.is_cuda


def _check_backend(backend: str) -> str:
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}")
    return backend


def _check_lanes(lanes) -> int | None:
    if lanes is None:
        return None
    try:
        k = operator.index(lanes)
    except TypeError:
        k = 0
    if isinstance(lanes, bool) or not 1 <= k <= MAX_LANES:
        raise ValueError(f"lanes must be None or an integer in [1, {MAX_LANES}]")
    return k


def _int32(a, what: str, rows: int | None = None, copy: bool = True, oob: list | None = None):
    """Flat int32 copy (maybe a view if not ``copy``). Wide indexes clamp to ``[-1, rows]``;
    wide torch symbols append their 0-d out-of-int32 count to ``oob`` (checked later)."""
    if _is_torch(a):
        import torch

        if a.dtype.is_floating_point or a.dtype.is_complex or a.dtype == torch.bool:
            raise ValueError(f"{what} must be integers")
        a = a.detach().reshape(-1)
        if a.dtype == torch.int32:
            return a.clone() if copy else a.contiguous()
        if torch.iinfo(a.dtype).bits < 32:
            return a.to(torch.int32)
        if rows is not None:
            if a.dtype != torch.int64:
                return a.to(torch.int64).clamp_(-1, rows).to(torch.int32)
            if a.is_cuda:
                from . import gpu

                if gpu._HAVE_TRITON:
                    return gpu.rows_int32(a, rows)
            out = a.to(torch.int32)  # never write ``a``: it may be the caller's
            out.masked_fill_(a < -1, -1)
            out.masked_fill_(a > rows, rows)
            return out
        oob.append(((a < INT32_MIN) | (a > INT32_MAX)).sum())
        return a.to(torch.int32)
    a = np.asarray(a)
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{what} must be integers")
    a = a.reshape(-1)
    if a.dtype == np.int32:
        return a.copy() if copy else np.ascontiguousarray(a)
    if a.dtype.itemsize < 4:
        return a.astype(np.int32)
    if rows is not None:
        lo = 0 if np.issubdtype(a.dtype, np.unsignedinteger) else -1
        out = np.empty(a.shape, np.int32)
        np.clip(a, lo, rows, out=out, casting="unsafe")
        return out
    if a.size and (int(a.min()) < INT32_MIN or int(a.max()) > INT32_MAX):
        raise ValueError(f"{what} must fit in int32")
    return a.astype(np.int32)


def _rows(idx, model: Model):
    """Flat int32 rows, no copy if already int32."""
    if _is_torch(idx):
        import torch

        if idx.dtype == torch.int32:
            return idx.reshape(-1)
    elif isinstance(idx, np.ndarray) and idx.dtype == np.int32:
        return idx.reshape(-1)
    return _int32(idx, "indexes", model.n_rows)


def _stage(a):
    """Async snapshot of CUDA ``a`` into pinned memory on its current stream."""
    h = _torch().empty(a.shape, dtype=a.dtype, pin_memory=True)
    h.copy_(a, non_blocking=True)
    return h


def on_host(lanes: int, width: int, decode: bool, threads: int | None = None, arch: int | None = None,
            device=None, steps: dict | None = None) -> bool:
    """Whether backend="auto" codes this CUDA stream on the host. GPU steps: ``steps``, else
    ``GPU_STEP_NS[arch]``, else `lcrans.tune.steps(device)`. The bytes do not depend on it."""
    t = cpu.threads() if threads is None else max(1, int(threads))
    if steps is None:
        if arch is not None:
            steps = GPU_STEP_NS[min(max(int(arch), 7), 8)]
        else:
            from . import tune

            steps = tune.steps(device)
    step = steps[bool(decode), int(width)]
    blocks = -(-int(lanes) // int(width))
    busy = blocks / -(-blocks // t)  # threads' worth of work per round
    return lanes * (HOST_NS + HOST_THREAD_NS / busy) <= step


def _fetch(a):
    """CUDA ``a`` as numpy via pinned memory (syncs)."""
    torch = _torch()
    h = _stage(a)
    ev = torch.cuda.Event()
    ev.record(torch.cuda.current_stream(a.device))
    ev.synchronize()
    return h.numpy()


def _one_lane(n: int, lanes) -> bool:
    return lanes == 1 or (lanes is None and n < cpu._SERIAL)


def _encode_one(sym, idx, model: Model):
    """One-lane stream in one numba call, or None if a row is out of range."""
    out = cpu.encode_one(sym, idx, model.cdf, model.start, model.vmin, model.nsym, model.precision)
    return out.tobytes() if out.size else None


def _mark(tensors, into: dict) -> None:
    """Record into ``into`` an event per current stream of the CUDA tensors' devices."""
    torch = _torch()
    for dev in {t.device for t in tensors if _on_cuda(t)}:
        stream = torch.cuda.current_stream(dev)
        ev = into[stream] = torch.cuda.Event()
        ev.record(stream)


class Encoder:
    """Codes added parts (symbols, indexes, model) as one stream.

    ``backend="auto"`` codes on Triton when some part's symbols are on CUDA, else on the host.
    `add` never waits for the device."""

    def __init__(self, *, lanes: int | None = None, backend: str = "auto", width: int | None = None):
        self.lanes = _check_lanes(lanes)
        self.backend = _check_backend(backend)
        self.width = check_width(width)  # 32, 1, or None (the policy)
        self._parts: list = []
        self._oob: list = []  # 0-d out-of-int32 counts
        self._staged: dict = {}  # stream -> event after its host copies
        self._after: dict = {}  # stream -> event after its device copies

    def add(self, symbols, indexes, model: Model, *, copy: bool = False) -> None:
        """Queue ``symbols[i]`` coded under row ``indexes[i]`` of ``model``.

        Without ``copy``, int32 inputs are not copied: leave them unchanged until the last
        `finish` coding them returns, or the stream is silently wrong.
        With ``copy``, they may be overwritten once this returns (on device: from the current
        stream). All models of a stream must share one precision.
        A `Split` part is held as is and coded at `finish` as its high parts, then its low bits
        unless no row needs any."""
        if not isinstance(model, (Model, Split)):
            raise TypeError("model must be an lcrans.Model")
        if self._parts and model.precision != self._parts[0][2].precision:
            raise ValueError("all models of a stream must share one precision")
        cs, ci = _on_cuda(symbols), _on_cuda(indexes)
        host = self.backend == "numba" or (self.backend == "auto" and not cs)
        if cs or ci:
            torch = _torch()
            for a, c in ((symbols, cs), (indexes, ci)):
                if c:
                    a.record_stream(torch.cuda.current_stream(a.device))
        oob: list = []
        sym = _int32(symbols, "symbols", copy=copy and not (host and cs), oob=oob)
        idx = _int32(indexes, "indexes", model.n_rows, copy=copy and not (host and ci))
        if sym.shape != idx.shape:
            raise ValueError("symbols and indexes must have the same number of elements")
        if host and (cs or ci):
            cuda = [sym, idx, *oob]
            oob = [_stage(c) if c.is_cuda else c for c in oob]
            sym, idx = (_stage(a).numpy() if _on_cuda(a) else a for a in (sym, idx))
            _mark(cuda, self._staged)
        elif cs or ci:
            _mark([sym, idx, *oob], self._after)
        self._oob += oob
        self._parts.append((sym, idx, model))

    def finish(self) -> bytes:
        """The stream of all parts added so far; device work is queued on the current stream,
        after every `add`'s."""
        for ev in self._staged.values():
            ev.synchronize()
        if self._after:
            torch = _torch()
            for stream, ev in self._after.items():
                torch.cuda.current_stream(stream.device).wait_event(ev)
            for s, i, _ in self._parts:
                for a in (s, i):
                    if _on_cuda(a):
                        a.record_stream(torch.cuda.current_stream(a.device))
        split = None  # the `Split` whose parts the host codes in place
        if any(isinstance(m, Split) for _, _, m in self._parts):
            if self.backend != "triton":
                split = _in_place(self._parts)
            self._parts = _expand(self._parts, split)
            if not any(m is split for _, _, m in self._parts):
                split = None
        parts = self._parts
        n = sum(int(s.shape[0]) * (2 if m is split else 1) for s, _, m in parts)
        if n == 0:
            return write_stream(0, None, None, None, None)
        if self._oob:
            by_dev: dict = {}
            for c in self._oob:
                by_dev.setdefault(c.device, []).append(c)
            if any(int(_torch().stack(cs).sum()) for cs in by_dev.values()):
                raise ValueError("symbols must fit in int32")
        gpu_dev = next((s.device for s, _, _ in parts if _on_cuda(s)), None)
        if self.backend == "numba":
            gpu_dev = None
        elif self.backend == "triton" and gpu_dev is None:
            gpu_dev = _triton_device()
        if _FAST and gpu_dev is None and split is None and len(parts) == 1 and _one_lane(n, self.lanes):
            sym, idx, m = parts[0]
            if not _is_torch(sym) and not _is_torch(idx):
                data = _encode_one(sym, idx, m)
                if data is not None:
                    return data
        if gpu_dev is not None:
            from . import gpu as be

            torch = _torch()

            def conv(a):
                return a.to(gpu_dev) if _is_torch(a) else torch.from_numpy(a).to(gpu_dev)
        else:
            be = cpu

            def conv(a):
                return a.cpu().numpy() if _is_torch(a) else a

        parts = [(conv(s), conv(i), m) for s, i, m in parts]
        fused = be is cpu and all(m is parts[0][2] for _, _, m in parts)
        if split is not None:
            cost, bad, esc = cpu.prepare_split(parts, split)
        else:
            cost, bad, esc, cf = be.prepare(parts, n, slots=not fused) if be is cpu else be.prepare(parts, n)
        if bad:
            raise ValueError(f"{bad} indexes are out of range of their model")
        blob, x0 = cpu.pack_escapes(esc)  # lane 0 starts at x0: its CRC
        esc = range(len(esc))  # write_stream reads the count only
        if self.lanes is None:
            lanes = default_lanes(n, (cost >> COST_FRAC) + 8 * blob.size)
        else:
            lanes = max(1, min(self.lanes, n, MAX_LANES))
        width = BLOCK if lanes == 1 else self.width or default_width(lanes)
        if gpu_dev is not None and self.backend == "auto" and on_host(lanes, width, False, device=gpu_dev):
            be, cf = cpu, _fetch(cf)
        if split is not None:
            words, block_words, heads = cpu.encode_split(parts, split, lanes, split.precision, width, x0)
        elif fused:
            words, block_words, heads = cpu.encode_parts(parts, lanes, parts[0][2].precision, width, x0)
        else:
            words, block_words, heads = be.encode(cf, lanes, parts[0][2].precision, width, x0)
        return write_stream(lanes, block_words, esc, words, heads, width, blob)


def _base_rows(idx, model: Split) -> bool:
    return not math.prod(idx.shape) or int(idx.max()) <= model.last


def _in_place(parts: list) -> Split | None:
    """The `Split` that all ``parts``, host int32, are coded under (it or its base), if any."""
    split = next(m for _, _, m in parts if isinstance(m, Split))
    if type(split) is Split and all((m is split or m is split.base) and _host32(s) and _host32(i) for s, i, m in parts):
        return split
    return None


def _expand(parts: list, keep: Split | None = None) -> list:
    """`Split` parts as their high parts and (if any row needs them) low bits: one host sync
    per device of the low bits' flags. Parts of ``keep`` with low bits stay as they are."""
    out, wide = [], []
    for j in range(len(parts)):
        s, i, m = parts[j]
        parts[j] = None
        if not isinstance(m, Split) or (not _is_torch(i) and _base_rows(i, m)):
            out.append((s, i, m if isinstance(m, Model) else m.base))
            continue
        if m is keep:
            out.append((s, i, m))
            continue
        t, r = m.parts(i)
        del i
        high, low = m.split(s, r)
        del s
        out.append((_as32(high), _as32(t), m.base))
        del high, t
        if r.shape[0]:
            out.append((_as32(low), _as32(r), m.uniform))
            if _is_torch(r):
                wide.append((len(out) - 1, r.max() > 0))
        del low, r
    by_dev: dict = {}
    for j, w in wide:
        by_dev.setdefault(w.device, []).append((j, w))
    drop = set()
    for dev, jw in by_dev.items():
        ws = _torch().stack([w for _, w in jw]).tolist()
        drop.update(j for (j, _), w in zip(jw, ws) if not w)
    return [p for j, p in enumerate(out) if j not in drop] if drop else out


def _as32(a):
    return a.to(_torch().int32) if _is_torch(a) else a.astype(np.int32)


def _host32(a) -> bool:
    return type(a) is np.ndarray and a.dtype == np.int32 and a.ndim == 1 and a.flags.c_contiguous


class Decoder:
    """Decodes a stream part by part, in the order the parts were added."""

    def __init__(self, data, offset: int = 0, *, device=None, backend: str = "auto", _one: bool = True):
        self.backend = _check_backend(backend)
        self.device = device
        buf, offset = as_buffer(data), int(offset)
        self._one = None  # one-lane host decoder
        if _FAST and _one:
            self._one, _ = cpu.DecodeOne.open(np.frombuffer(buf, np.uint8), offset)
        self.width = BLOCK
        if self._one is not None:
            self.lanes, self.end = 1, offset + self._one.data.size
        else:
            (self.lanes, self._bw, self._esc, self._words, self._heads, self.end,
             self.width, self._x0) = read_stream_width(buf, offset)
        self.pos = 0
        self._dec = None
        self._gpu = False
        self._precision = None
        self._ok = None
        self._bad: list = []  # out-of-int32 counts of Split parts

    @property
    def on_gpu(self) -> bool:
        """Whether parts decode on Triton: the backend in use once a part is
        decoded, else the pick for ``device`` (False without one)."""
        return self._gpu if self._dec is not None else self._on_gpu(None)

    def _on_gpu(self, idx) -> bool:
        if self.backend == "triton":
            return True
        dev = self.device
        return (self.backend == "auto" and _cuda(dev, idx)
                and not on_host(self.lanes, self.width, True,
                                device=dev if dev is not None else idx.device))

    def _open(self, idx) -> None:
        dev = self.device
        if self._on_gpu(idx):
            from . import gpu

            if dev is None:
                dev = idx.device if _is_torch(idx) and idx.is_cuda else _triton_device()
            if self._one is not None:
                (_, self._bw, self._esc, self._words, self._heads, _, _,
                 self._x0) = read_stream_width(memoryview(self._one.data))
                self._one = None
            self._dec = gpu.Decode(self._words, self._bw, self._esc, self._heads, self.lanes, dev, self.width,
                                   self._x0)
            self._gpu = True
        elif self._one is not None:
            self._dec = self._one
        else:
            self._dec = cpu.Decode(self._words, self._bw, self._esc, self._heads, self.lanes, width=self.width,
                                   x0=self._x0)

    def decode(self, indexes, model: Model):
        """Next part's values under rows ``indexes`` of ``model``: int32, like ``indexes``."""
        if isinstance(model, Split):
            if not _is_torch(indexes):
                indexes = np.asarray(indexes)
            if _base_rows(indexes, model):
                return self.decode(indexes, model.base)
            shape = tuple(indexes.shape)
            t, r = model.parts(indexes)
            high = self.decode(t, model.base)
            k = model.join(high, self.decode(r, model.uniform) if bool(r.any()) else None, r)
            self._bad.append(((k < INT32_MIN) | (k > INT32_MAX)).sum())  # an escaped high part: corrupt
            return (k.to(_torch().int32) if _is_torch(k) else k.astype(np.int32)).reshape(shape)
        if not isinstance(model, Model):
            raise TypeError("model must be an lcrans.Model")
        if self._ok is not None:
            raise ValueError("the decoder is closed")
        if self._precision is None:
            self._precision = model.precision
        elif model.precision != self._precision:
            raise ValueError("all models of a stream must share one precision")
        if type(indexes) is np.ndarray and indexes.dtype is _I32 and indexes.size:
            if self._dec is None and self._one is not None:
                self._open(indexes)
            if type(self._dec) is cpu.DecodeOne:
                out = self._dec.decode(indexes.reshape(-1), model, self.pos)
                self.pos += out.size
                return out.reshape(indexes.shape)
        torch_in = _is_torch(indexes)
        if not torch_in:
            indexes = np.asarray(indexes)
        shape = tuple(indexes.shape)
        n = math.prod(shape)
        if n and not self.lanes:
            raise ValueError("the stream holds no symbols")
        if n and self._dec is None:
            self._open(indexes)
        row = _rows(indexes, model)
        if not n:
            out = np.zeros(0, np.int32)
        elif self._gpu:
            dev = self._dec.device
            row = row.to(dev) if torch_in else _torch().from_numpy(np.ascontiguousarray(row)).to(dev)
            out = self._dec.decode(row, model, self.pos)
        elif torch_in and row.is_cuda:
            out = self._decode_staged(row, model)
        else:
            if torch_in:
                row = row.cpu().numpy()
            out = self._dec.decode(np.ascontiguousarray(row), model, self.pos)
        self.pos += n
        if torch_in:
            torch = _torch()
            out = out if _is_torch(out) else torch.from_numpy(out)
            return out.to(indexes.device).reshape(shape)
        if _is_torch(out):
            out = out.cpu().numpy()
        return out.reshape(shape)

    def _decode_staged(self, row, model: Model):
        """Host decode of flat int32 CUDA ``row``; values ready in current-stream order."""
        torch = _torch()
        n, dev = row.numel(), row.device
        stream = torch.cuda.current_stream(dev)
        h_row = torch.empty(n, dtype=torch.int32, pin_memory=True)
        h_out = torch.empty(n, dtype=torch.int32, pin_memory=True)
        out = torch.empty(n, dtype=torch.int32, device=dev)
        r_np, o_np = h_row.numpy(), h_out.numpy()
        spans = [(a, min(a + STAGE_CHUNK, n)) for a in range(0, n, STAGE_CHUNK)]
        ready = []
        for a, b in spans:
            h_row[a:b].copy_(row[a:b], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(stream)
            ready.append(ev)
        for (a, b), ev in zip(spans, ready):
            ev.synchronize()
            self._dec.decode(r_np[a:b], model, self.pos + a, o_np[a:b])
            out[a:b].copy_(h_out[a:b], non_blocking=True)
        return out

    def close(self):
        """Release buffers without a host sync; return whether decoding was exact (bool, or
        0-d bool tensor on Triton). ``end`` stays valid; no part decodes after it."""
        if self._ok is None:
            ok = True
            if self.lanes:
                if self._dec is None:
                    self._open(None)
                ok = self._dec.check()
            for b in self._bad:
                ok = ok & ((b == 0) if _is_torch(b) else bool(b == 0))
            self._ok, self._dec, self._bad = ok, None, []
            self._words = self._esc = self._bw = self._heads = self._one = None
        return self._ok

    def finish(self) -> int:
        """`close`; return the offset past the stream. Raises ValueError if not decoded exactly."""
        if not bool(self.close()):
            raise ValueError("corrupt lcrans stream, or decoded with other indexes/models")
        return self.end


def _torch():
    import torch

    return torch


def _triton_device() -> str:
    """Current CUDA device, else "cpu" (TRITON_INTERPRET=1 only)."""
    torch = _torch()
    return f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"


def _cuda(device, idx) -> bool:
    if device is not None:
        return str(device).startswith("cuda")
    return _is_torch(idx) and idx.is_cuda


def encode(symbols, indexes, model: Model, *, lanes: int | None = None, backend: str = "auto",
           width: int | None = None) -> bytes:
    """One-part stream of ``symbols`` coded under rows ``indexes`` of ``model``."""
    if lanes is not None:
        lanes = _check_lanes(lanes)
    if (
        _FAST
        and type(symbols) is np.ndarray
        and type(indexes) is np.ndarray
        and symbols.dtype is _I32
        and indexes.dtype is _I32
        and (backend == "auto" or backend == "numba")
        and isinstance(model, Model)
        and 0 < symbols.size == indexes.size
        and _one_lane(symbols.size, lanes)
    ):
        data = _encode_one(symbols.reshape(-1), indexes.reshape(-1), model)
        if data is not None:
            return data
    enc = Encoder(lanes=lanes, backend=backend, width=width)
    enc.add(symbols, indexes, model, copy=False)
    return enc.finish()


def warmup(device=None, *, precision=24, tune: bool = True) -> None:
    """Load (or compile) the kernels ahead of the first real call. With a CUDA ``device``,
    also compile the Triton kernels for ``precision`` (an int or several: kernels are built
    per precision) and, with ``tune``, run the per-machine routing probe (see README);
    without it, the first auto-routed CUDA call probes unless cached or ``LCRANS_TUNE=0``."""
    precs = tuple(map(int, precision)) if np.iterable(precision) else (int(precision),)
    dev = None
    if device is not None:
        torch = _torch()
        dev = torch.device(device)
        if dev.type != "cuda":
            dev = None
        elif dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
    from .model import laplace, scale_grid

    for p in precs:
        m = laplace(scale_grid(0.5, 8.0, 4), precision=p)
        m1 = Model.from_pmf([1.0], precision=p)
        sp = Split(m, m.n_rows + 1, 1)
        for n, lanes, width in ((1000, None, None), (1 << 18, None, None), (1 << 18, 64, BLOCK)):
            k = np.arange(n, dtype=np.int64)
            y = ((k * 7919) % 9 - 4).astype(np.int32)
            y[::97] = 1 << 20  # escapes
            idx = m.index(np.full(n, 0.5) * (1 + (k & 3)))
            backends = [("numba", None)] + ([("triton", dev)] if dev is not None else [])
            for be, d in backends:
                for ys in (y, np.clip(y, -4, 4)):
                    s, i = (ys, idx) if d is None else (_torch().from_numpy(a).to(d) for a in (ys, idx))
                    enc = Encoder(lanes=lanes, backend=be, width=width)
                    enc.add(s, i, m)
                    enc.add(s, i, m)
                    data = enc.finish()
                    dec = Decoder(data, device=d, backend=be)
                    dec.decode(i, m)
                    dec.decode(i, m)
                    dec.finish()
                    enc = Encoder(lanes=lanes, backend=be, width=width)
                    enc.add(s, i, m)
                    enc.add(s[:1], i[:1] * 0, m1)
                    data = enc.finish()
                    dec = Decoder(data, device=d, backend=be)
                    dec.decode(i, m)
                    dec.decode(i[:1] * 0, m1)
                    dec.finish()
            decode(encode(y, idx, m), idx, m)
            enc = Encoder(lanes=lanes, backend="numba", width=width)
            enc.add(y, np.full(n, m.n_rows, np.int32), sp)
            enc.finish()
    if dev is not None:
        _torch().cuda.synchronize(dev)
        if tune:
            from . import tune as _tune

            _tune.steps(dev)


def decode(data, indexes, model: Model, *, offset: int = 0, device=None):
    """Decode a one-part stream, like ``indexes`` (``device="cuda"`` forces the GPU).
    Raises ValueError if not decoded exactly."""
    if (
        _FAST
        and device is None
        and type(indexes) is np.ndarray
        and indexes.dtype is _I32
        and isinstance(model, Model)
        and indexes.size
        and type(data) in (bytes, bytearray)
    ):
        out, status = cpu.decode_one(
            np.frombuffer(data, np.uint8), int(offset), indexes.reshape(-1), model.cdf, model.start,
            model.vmin, model.nsym, model.lut, model.precision, model.lut_bits,
        )  # fmt: skip
        if status == 1:
            return out.reshape(indexes.shape)
        dec = Decoder(data, offset, _one=False)
    else:
        dec = Decoder(data, offset, device=device)
    out = dec.decode(indexes, model)
    dec.finish()
    return out
