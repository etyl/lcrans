"""Host memory of the numba backend: peak bounds, retained memory and leaks.

numba's NRT allocates through CPython's raw allocator, so tracemalloc sees
the kernels' temporaries (``np.empty`` inside njit code) as well as numpy's
own arrays: a traced peak is the coder's whole heap high-water mark (exact
request sizes: no allocator caching, independent of other processes).
Each case runs once unmeasured first (kernel loading, thread pool start).

Cost model, exact up to ``SLACK``, for a stream of ``size`` bytes holding n
symbols, L lanes in G blocks, W words and E escapes packed in X bytes (order
byte and payload; N = 2**20 symbols):

* general encode: packed slots (8 B/symbol, with several models) and final
  states (8 B/lane), alive to the end, with the words (4 B each) and X;
  before the kernel compacts the words, its regions of ``4 L ceil(n / L)``
  B (~4 B/symbol), and in `write_stream` the header and the bytes (2 size
  in all): ``8 L + 32 G + max(4 L ceil(n / L) + 4 W + X, 2 size)`` (one
  model). Measured at the default lanes: 4.62 B/symbol (esc 0), 4.94 (esc
  0.05); queued `Encoder` parts add their int32 copies (8); int64 inputs
  are copied once (8).
* one-lane encode (`encode` of int32 numpy, ``lanes=1`` or below 2**15
  symbols): one numba call, a word buffer of 4 B/symbol, the escape
  offsets (8 B each) while they are packed, then X and the stream bytes,
  then (the words freed) their ``bytes`` copy: ``max(4 n + max(8 E, size)
  + X, 2 size)`` (4.62 B/symbol; 5.13 at esc 0.05; 16.0 with every symbol
  escaped, where the offsets set the peak).
* `Decoder` (general): one copy of the payload, ``4 W + 8 E + 8 L + 8 G``
  (words, escape offsets, final states, block sizes); a one-lane one copies
  the stream's bytes and holds the escape offsets.
* decode: the part's values (4 B/symbol) and, only if the stream has
  escapes, one marker byte per symbol; the general path adds the
  `Decoder`'s payload, the lane states (8 B/lane) and 16 B/block (read
  cursors and ends): 4.69 B/symbol at 4096 lanes (6.20 with escapes). The
  one-lane `decode` reads the caller's bytes in place, parsing the escape
  offsets: 4.00 B/symbol (4.40 with escapes). (The one-lane attempt that
  declines a stream allocates nothing n-sized: it used to leave 4 B/symbol
  alive through the general decode.)

``SLACK`` (8 KiB: headers, interpreter noise) bounds the measured residuals
(1.4 to 6.3 KiB), plus ``8 L`` where per-task copies of the lane states
exist (how many are alive at once depends on the thread count).
"""

import gc
import tracemalloc

import numpy as np
import pytest

from numba import njit

from lcrans import Decoder, Encoder, StreamsEncoder, decode, encode, laplace, scale_grid
from lcrans.format import pack_escapes, read_stream

N = 1 << 20
SLACK = 8 << 10  # interpreter noise, per-task arrays, headers, small tables


@pytest.fixture(scope="module")
def model():
    return laplace(scale_grid())


def _data(model, n, esc=0.0, seed=0):
    """Laplace symbols with ``int(esc * n)`` escapes exactly: the others are
    clipped to their row's range, so no tail value escapes by chance."""
    rng = np.random.default_rng(seed)
    s = np.exp(rng.uniform(np.log(0.11), np.log(256.0), n))
    idx = model.index(s)
    lo = model.vmin[idx]
    y = np.clip(np.round(rng.laplace(0.0, s)), lo, lo + model.nsym[idx] - 1).astype(np.int32)
    if esc:
        k = int(esc * n)
        y[rng.choice(n, k, replace=False)] = rng.integers(1 << 24, 1 << 30, k, dtype=np.int32)
    return y, idx


@pytest.fixture
def traced():
    """``measure(fn) -> (result, peak bytes, retained bytes)`` above the heap
    in use before ``fn``, with ``fn`` run once unmeasured first."""
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()

    def measure(fn):
        fn()
        gc.collect()
        base = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        res = fn()
        cur, peak = tracemalloc.get_traced_memory()
        return res, peak - base, cur - base

    yield measure
    if started:
        tracemalloc.stop()


def _info(data):
    """(lanes L, words W, escapes E, blocks G) of a stream."""
    L, bw, esc, words, _, _, _ = read_stream(memoryview(data))
    return L, words.size, esc.size, bw.size


def _blob(data):
    """Bytes of the escapes' order byte and payload."""
    return pack_escapes(read_stream(memoryview(data))[2])[0].size


def _payload(data):
    """Bytes of a general `Decoder`'s copy of the stream: words, escape offsets
    (int64), final states and block sizes."""
    L, W, E, G = _info(data)
    return 4 * W + 8 * E + 8 * L + 8 * G


def _finish_peak(n, data):
    """Peak of the general host `Encoder.finish` (one model: no packed
    slots) above its queued parts: the final states (8 B/lane) and 32 B of
    cursors and word counts per block throughout, the words and the packed
    escapes; the kernel's word regions (worst case one word per symbol,
    padded to whole steps) before the words are compacted, `write_stream`'s
    header and bytes after. (`prepare`'s escape offsets, 8 B each, are below
    both.)"""
    L, W, E, G = _info(data)
    return 8 * L + 32 * G + max(4 * L * -(-n // L) + 4 * W + _blob(data), 2 * len(data))


@njit(cache=True)
def _nrt_alloc(n):
    a = np.ones(n, np.uint8)
    return a.sum()


def test_tracemalloc_sees_numba_allocations(traced):
    # the bounds below rely on it: numba's NRT allocates through CPython's raw
    # allocator (rtsys.memsys_use_cpython_allocator), which tracemalloc traces
    _, peak, kept = traced(lambda: _nrt_alloc(1 << 22))
    assert peak >= 1 << 22 and kept <= 4096


@pytest.mark.parametrize("esc", [0.0, 0.05])
@pytest.mark.parametrize("lanes", [None, 2, 4096])
def test_encode_peak(model, traced, lanes, esc):
    # one-shot encode of int32 inputs: no input copy
    y, idx = _data(model, N, esc)
    data, peak, kept = traced(lambda: encode(y, idx, model, lanes=lanes))
    L = _info(data)[0]
    assert L == (lanes or L) and L > 1
    assert kept <= len(data) + SLACK
    bound = _finish_peak(N, data)
    assert bound <= peak <= bound + 8 * L + SLACK


@pytest.mark.parametrize("esc", [0.0, 0.05, 1.0])
def test_encode_one_lane_peak(model, traced, esc):
    # one numba call: words (4 B/symbol), the escapes' offsets (8 B each)
    # while they are packed, then their packed bytes and the stream, then
    # (words freed) its bytes copy, which sets the peak once the stream
    # passes 4 B/symbol plus the packed escapes
    y, idx = _data(model, N, esc)
    data, peak, kept = traced(lambda: encode(y, idx, model, lanes=1))
    L, _, E, _ = _info(data)
    assert L == 1
    assert kept <= len(data) + SLACK
    bound = max(4 * N + max(8 * E, len(data)) + _blob(data), 2 * len(data))
    assert bound <= peak <= bound + SLACK


def test_encoder_add_copies_once(model, traced):
    y, idx = _data(model, N)
    enc = Encoder()
    # copy=True: int32 copies of symbols and indexes, nothing else (the
    # measured call queues the second part)
    _, peak, kept = traced(lambda: enc.add(y, idx, model, copy=True))
    assert 8 * N <= kept <= 8 * N + SLACK and peak <= 8 * N + SLACK


def test_encoder_add_keeps_int32_inputs(model, traced):
    """The default (copy=False): int32 inputs are referenced, not copied, so
    the stream codes them as they are at `finish`; other dtypes are converted."""
    y, idx = _data(model, N)
    enc = Encoder()
    _, peak, kept = traced(lambda: enc.add(y, idx, model))
    assert kept <= SLACK and peak <= SLACK
    _, peak, kept = traced(lambda: enc.add(y, idx.astype(np.int16), model))
    assert 4 * N <= kept <= 4 * N + SLACK  # the int32 copy of the int16 indexes
    ys = y.copy()
    enc = Encoder(lanes=4)
    enc.add(ys, idx, model)
    ys[:] = 0  # read at finish: the zeros are coded
    assert enc.finish() == encode(np.zeros_like(y), idx, model, lanes=4)


def test_encoder_finish_peak(model, traced):
    y, idx = _data(model, N, 0.05)

    def run():
        enc = Encoder(lanes=256)
        enc.add(y[: N // 2], idx[: N // 2], model)
        enc.add(y[N // 2 :], idx[N // 2 :], model)
        return enc, enc.finish()

    (enc, data), peak, kept = traced(run)
    # int32 parts are not copied (copy=False); nothing of finish is kept
    assert kept <= len(data) + SLACK
    bound = _finish_peak(N, data)
    assert bound <= peak <= bound + 8 * 256 + SLACK


def test_wide_inputs_peak(model, traced):
    # int64 inputs: one int32 copy each (8 B/symbol), nothing more
    y, idx = (a.astype(np.int64) for a in _data(model, N))
    data, peak, _ = traced(lambda: encode(y, idx, model))
    bound = 8 * N + _finish_peak(N, data)
    assert bound <= peak <= bound + 8 * _info(data)[0] + SLACK


def test_streams_encoder_peak(model, traced):
    """8 streams of int16 parts made as they are added: one stream's `Encoder` peak (on the worker), the next
    stream's held parts (4 B/symbol), the streams so far; not 8 streams' int32 copies."""
    y, idx = _data(model, N)
    S, P = N // 8, N // 16

    def parts(n):
        for a in range(0, n, P):
            yield y[a : a + P].astype(np.int16), idx[a : a + P].astype(np.int16), model

    def run(enc, n):
        for p in parts(n):
            enc.add(*p)
        return enc.finish()

    one, one_peak, _ = traced(lambda: run(Encoder(), S))
    out, peak, _ = traced(lambda: run(StreamsEncoder(syms=S), N))
    assert len(out) == 8 and out[0] == one
    assert one_peak <= peak <= one_peak + 4 * S + sum(map(len, out)) + SLACK


@pytest.mark.parametrize("esc", [0.0, 0.05])
@pytest.mark.parametrize("lanes", [1, 4096])
def test_decode_peak(model, traced, esc, lanes):
    # general path: one copy of the payload, the lane states (8 B/lane, +
    # their per-task copies) and block cursors, the part's values (4
    # B/symbol) and, only if the stream has escapes, one mark byte per
    # symbol; nothing n-sized from the one-lane attempt that declined. One
    # lane: the values and the escape offsets (8 B each), read in place.
    y, idx = _data(model, N, esc)
    data = encode(y, idx, model, lanes=lanes)
    out, peak, kept = traced(lambda: decode(data, idx, model))
    assert np.array_equal(out, y)
    assert kept <= 4 * N + SLACK
    if lanes == 1:
        bound = 4 * N + 8 * _info(data)[2]
    else:
        bound = _payload(data) + 8 * lanes + 16 * _info(data)[3] + 4 * N + (N if esc else 0)
    assert bound <= peak <= bound + 8 * lanes + SLACK


@pytest.mark.parametrize("lanes", [1, 4096])
def test_decoder_holds_one_payload_copy(model, traced, lanes):
    y, idx = _data(model, N, 0.05)
    data = encode(y, idx, model, lanes=lanes)
    dec, peak, kept = traced(lambda: Decoder(data))
    # the header is parsed and the escapes and words copied out of ``data``
    # (one lane: a private copy of the stream's bytes and the escape offsets)
    held = len(data) + 8 * _info(data)[2] if lanes == 1 else _payload(data)
    assert held <= kept <= held + SLACK and peak <= held + SLACK


def test_decoder_between_parts(model, traced):
    # an open decoder keeps the payload and the lane states, nothing per part
    y, idx = _data(model, N, 0.05)
    h = N // 2
    data = encode(y, idx, model, lanes=4096)

    def run():
        dec = Decoder(data)
        return dec, dec.decode(idx[:h], model)

    (dec, out), _, kept = traced(run)
    assert np.array_equal(out, y[:h])
    L, _, _, G = _info(data)
    assert kept <= _payload(data) + 8 * L + 16 * G + 4 * h + SLACK
    assert np.array_equal(dec.decode(idx[h:], model), y[h:])
    dec.finish()


def test_decoder_close_releases(model, traced):
    y, idx = _data(model, N, 0.05)
    data = encode(y, idx, model, lanes=4096)

    def run():
        dec = Decoder(data)
        out = dec.decode(idx, model)
        assert dec.close()
        return dec, out

    (dec, out), _, kept = traced(run)
    assert np.array_equal(out, y)
    # the closed decoder (still referenced) keeps no stream buffer or state:
    # only the returned values remain
    assert kept <= 4 * N + SLACK


def test_no_leak_across_round_trips(model):
    # both kernel variants (serial: lanes <= 32; threaded: 4096 lanes), the
    # one-lane paths, two parts, and a failed decode; 10 rounds, so ~200 B
    # leaked per round fail
    y, idx = _data(model, 1 << 16, 0.05)
    idx2 = np.concatenate([idx, idx[:1000]])

    def once():
        for lanes in (None, 1, 33, 4096):
            enc = Encoder(lanes=lanes)
            enc.add(y, idx, model)
            enc.add(y[:1000], idx[:1000], model)
            data = enc.finish()
            dec = Decoder(data)
            dec.decode(idx, model)
            dec.decode(idx[:1000], model)
            dec.finish()
            one = encode(y[:5000], idx[:5000], model, lanes=lanes)
            decode(one, idx[:5000], model)
        bad = bytearray(data)
        bad[-1] ^= 1
        with pytest.raises(ValueError):
            decode(bytes(bad), idx2, model)

    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        once()
        once()
        gc.collect()
        base = tracemalloc.get_traced_memory()[0]
        for _ in range(10):
            once()
        gc.collect()
        assert tracemalloc.get_traced_memory()[0] - base <= 2 << 10
    finally:
        if started:
            tracemalloc.stop()


def test_nrt_allocations_balanced(model):
    # every NRT allocation made inside the kernels is freed, also when a
    # decode fails (counts allocations, not bytes; needs no tracemalloc)
    from numba.core.runtime import _nrt_python, rtsys

    was_on = _nrt_python.memsys_stats_enabled()
    _nrt_python.memsys_enable_stats()
    try:
        y, idx = _data(model, 1 << 16, 0.05)
        before = rtsys.get_allocation_stats()
        for lanes in (None, 1, 33, 4096):
            data = encode(y, idx, model, lanes=lanes)
            assert np.array_equal(decode(data, idx, model), y)
        bad = bytearray(data)
        bad[-1] ^= 1
        with pytest.raises(ValueError):
            decode(bytes(bad), idx, model)
        del data
        gc.collect()
        after = rtsys.get_allocation_stats()
        assert after.alloc - before.alloc > 0  # stats are live
        assert after.alloc - before.alloc == after.free - before.free
        assert after.mi_alloc - before.mi_alloc == after.mi_free - before.mi_free
    finally:
        if not was_on:
            _nrt_python.memsys_disable_stats()


@pytest.mark.parametrize("lanes", [1, 2])
def test_malformed_escape_count_allocates_little(model, traced, lanes):
    """A header claiming as many escapes as the payload's bytes allow (4 per byte: 2-bit
    codes) whose first code is malformed: every parser rejects it before allocating the
    escape offsets (8 B each, 32 B per stream byte), at most twice the stream's size."""
    from lcrans.format import put_varint

    S = 1 << 20
    buf = np.zeros(S, np.uint8)
    h = (5 << 2) | 1 if lanes == 1 else ((lanes - 2) << 2) | 3
    o = put_varint(buf, 0, h)
    o = put_varint(buf, o, 4 * (S - o - 8) - 1)  # E - 1; then k = 0 and zero bytes: q > 32
    data = buf.tobytes()
    for fn in (lambda: read_stream(memoryview(data)), lambda: Decoder(data),
               lambda: decode(data, np.zeros(10, np.int32), model)):

        def attempt():
            with pytest.raises(ValueError, match="escape code too long"):
                fn()

        _, peak, kept = traced(attempt)
        assert peak <= 2 * S + SLACK and kept <= SLACK, (peak, kept)
