"""Parts coded as ordinary streams back to back, each full one finished on a worker thread (see FORMAT.md)."""

from __future__ import annotations

import math
import operator
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .coder import Decoder, Encoder, _check_backend, _check_lanes, _is_torch, _on_cuda
from .format import as_buffer, check_width
from .model import Model
from .split import Split


def _check_syms(syms) -> int:
    try:
        s = operator.index(syms)
    except TypeError:
        s = 0
    if isinstance(syms, bool) or s < 1:
        raise ValueError("syms must be a positive integer")
    return s


def _code(enc: Encoder, held: list) -> bytes:
    """``enc``'s stream after the held host parts, each released once added."""
    while held:
        enc.add(*held.pop(0))
    return enc.finish()


class StreamsEncoder:
    """Codes added parts as streams back to back: a stream ends at the part that brings it to ``syms`` symbols or
    more, the last at `finish`; a full one finishes on a worker thread while the next fills."""

    def __init__(self, *, syms: int, lanes: int | None = None, backend: str = "auto", width: int | None = None):
        self.syms = _check_syms(syms)
        self._args = dict(lanes=_check_lanes(lanes), backend=_check_backend(backend), width=check_width(width))
        self._enc, self._held, self._n = None, [], 0
        self._out: list = []
        self._pending = None  # the stream coding on the worker
        self._pool = None  # per instance and lazy: a module pool hangs after fork
        self._err = None  # a held part's or the last stream's error: raised again by every later call

    def add(self, symbols, indexes, model: Model, *, copy: bool = False) -> None:
        """`Encoder.add` into the open stream, which ends here once it holds ``syms`` symbols or more (after waiting
        for the previous one: at most one is coding). Leave uncopied inputs unchanged until `finish` returns.
        Errors in host parts added without ``copy`` are raised from a later `add` or `finish`, and again by every
        call after."""
        if self._err is not None:
            raise self._err
        if not isinstance(model, (Model, Split)):
            raise TypeError("model must be an lcrans.Model")
        if self._enc is None:
            self._enc = Encoder(**self._args)
        if copy or _on_cuda(symbols) or _on_cuda(indexes):
            try:
                while self._held:  # in part order
                    self._enc.add(*self._held.pop(0))
            except Exception as e:
                self._err = e
                raise
            self._enc.add(symbols, indexes, model, copy=copy)  # on the caller's stream: events, no sync
        else:
            self._held.append((symbols, indexes, model))  # converted and checked on the worker
        self._n += math.prod(np.shape(symbols))
        if self._n >= self.syms:
            self._wait()
            if self._pool is None:
                self._pool = ThreadPoolExecutor(1, thread_name_prefix="lcrans")
            self._pending = self._pool.submit(_code, self._enc, self._held)
            self._enc, self._held, self._n = None, [], 0

    def _wait(self) -> None:
        if self._pending is not None:
            self._out.append(self._pending.result())  # a failed stream stays pending: raised again
            self._pending = None

    def finish(self) -> list[bytes]:
        """The streams, which join to the payload: waits for the pending one, codes the open one on the caller's
        thread, then starts over; ``[]`` without parts."""
        try:
            if self._err is not None:
                raise self._err
            self._wait()
            if self._enc is not None:
                self._out.append(_code(self._enc, self._held))
        except Exception as e:
            self._err = e
            raise
        finally:
            if self._pool is not None:
                self._pool.shutdown()
            self._enc, self._held, self._n, self._pool = None, [], 0, None
        out, self._out = self._out, []
        return out


class StreamsDecoder:
    """Decodes `StreamsEncoder`'s streams part by part, in `add` order, with the same ``syms``. ``end`` is the
    offset past the last stream closed."""

    def __init__(self, data, offset: int = 0, *, syms: int, device=None, backend: str = "auto"):
        self.syms = _check_syms(syms)
        self.device, self.backend = device, _check_backend(backend)
        self._buf, self.end = as_buffer(data), int(offset)
        self._dec, self._n, self._ok = None, 0, True

    def decode(self, indexes, model: Model):
        """`Decoder.decode` of the next part (int32, like ``indexes``); its stream is closed, without a host sync,
        after the part that brings it to ``syms`` symbols."""
        if self._buf is None:
            raise ValueError("the decoder is closed")
        if self._dec is None:
            self._dec = Decoder(self._buf, self.end, device=self.device, backend=self.backend)
        out = self._dec.decode(indexes, model)
        self._n += math.prod(np.shape(indexes))  # .shape: no sync
        if self._n >= self.syms:
            self._shut()
        return out

    def _shut(self) -> None:
        ok = self._dec.close()
        self._ok = self._ok & ok if _is_torch(ok) or _is_torch(self._ok) else bool(self._ok and ok)
        self.end, self._dec, self._n = self._dec.end, None, 0

    def close(self):
        """Closes the open stream and releases the payload; whether every stream decoded exactly (bool, or a 0-d bool
        tensor where `Decoder.close` gives one), without a host sync. ``end`` stays valid; no part decodes after it."""
        if self._dec is not None:
            self._shut()
        self._buf = None
        return self._ok

    def finish(self) -> int:
        """`close`; return the offset past the last stream. Raises ValueError if not decoded exactly."""
        if not bool(self.close()):
            raise ValueError("corrupt lcrans stream, or decoded with other indexes/models")
        return self.end
