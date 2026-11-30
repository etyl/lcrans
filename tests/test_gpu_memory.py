"""Device-memory regression tests of the Triton backend (CUDA only).

Every figure is torch's ``requested_bytes`` statistic: the bytes the code
asked the caching allocator for, before rounding. Unlike ``allocated_bytes``
it does not depend on the pool's state (a cached block is handed out unsplit
when the remainder is <= 1 MiB, and ``allocated_bytes`` then charges the whole
block), so exact equalities hold whatever earlier tests left in the pool.
Peaks are taken after ``reset_peak_memory_stats``, relative to the bytes in
use right before the measured call.

The bounds are the exact cost model of the code (torch 2.12, RTX 5070), for
parts of ``PART`` symbols, n symbols in all, W output words, E escapes, N
lanes in G blocks of 32:

* ``add``: int32 copies of symbols and indexes, 8 B/symbol, exactly, int64
  indexes too (one fused clamp kernel; it leaves the caller's tensor alone).
* ``finish``, above those copies, the max of
  - prepare: packed slots ``cf`` int64 (8 B/symbol) + int8 escape flags (1)
    + 8 B per slot-kernel program of 1024 symbols (its escape count) + one
    zeroed block fetched in one copy: the sums, wide-escape count and per-part
    escape counts (8 B each) and the first ``C = min(gpu._ESC_SPEC, n)`` escape offsets
    as the programs claim them (12 B each: int64 offset, int32 program).
    Past C escapes, 8 B per program (escape ends) + the escape offsets' low
    words (4 B each, computed and compacted on the device by one launch for
    all parts: no index array, no concatenation of the parts; past 2 parts
    its table adds 56 B per part), copied to the host, then their high words
    the same way if any offset is past int32;
  - encode: ``cf`` + the lanes' word regions ``4 * N *
    ceil(n / N)`` (~4 B/symbol at the default lane count, up to 8 at N = n)
    + the gathered output, 4 B per word (a Triton gather: no index array) +
    ``8 * (2 G + N)`` (region starts, cursors, final states) + ``24 G``
    (gather metadata, if W > 0).
  Measured at PART = 2**20: 12.36 B/symbol at the default lanes (13.43
  with the int64 index gather it replaced), 13.31 at a high rate (17.22),
  13.68 at 50% escapes (15.68 with the raw escapes on the device through
  encode, 20.70 before), 16.25 at N = n/2 (16.63), 14.16 at N = n/8 at a
  high rate; with 4 parts and 50% escapes 13.68 (was 21.66, prepare bound:
  torch.cat + nonzero).
* decode: staging ``4 * max(W, 1) + 8 * max(E, 1) + 284 * G`` (words int32,
  escape offsets int64; 32 int64 states, 3 int64 and 1 int32 per block), the
  outputs (4 B/symbol),
  and, while a part decodes in a stream with escapes, its int8 markers
  (1 B/symbol of the part) + 8 B per chunk of 2048 positions (+1). Measured:
  1.004 B/symbol of the part above staging and outputs (26 before the fill
  went in place: int64 cumsum, index, gather and ``where`` copies). Without
  escapes the peak is ``check()``'s 1 B/lane bool at the end (8.94
  B/symbol at N = n/2).

``SLACK`` (16 KiB, 0.016 B/symbol) covers CUB temporaries and 0-d flags
only: the measured residuals are 0 B (finish, and prepare up to C escapes),
9.3 KiB (prepare past C escapes) and 12 to 81 B (decode), so a new
n-sized temporary, even an int8 one, fails these tests.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

import lcrans  # noqa: E402
from lcrans import gpu  # noqa: E402
from lcrans.format import read_stream  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _gpu_at_any_lane_count(monkeypatch):
    """These tests measure the Triton backend: ``backend="auto"`` with CUDA
    inputs must run there whatever the lane count (README, backend selection)."""
    monkeypatch.setattr(lcrans.coder, "on_host", lambda *a, **k: False)


PART = 1 << 20  # symbols per part
SLACK = 16 << 10  # CUB temporaries, 0-d flags


def _cdiv(a, b):
    return -(-a // b)


@pytest.fixture(scope="module")
def dev():
    d = torch.device("cuda", torch.cuda.current_device())
    torch.zeros(1, device=d)  # initialise the allocator's statistics
    key = "requested_bytes.all.current"
    before = torch.cuda.memory_stats(d).get(key)
    probe = torch.empty(1000, dtype=torch.uint8, device=d)
    tracked = before is not None and torch.cuda.memory_stats(d)[key] - before == 1000
    del probe
    if not tracked:
        pytest.skip("no requested_bytes statistic (old torch, or caching allocator disabled)")
    return d


@pytest.fixture(scope="module")
def model(dev):
    m = lcrans.laplace(lcrans.scale_grid())
    m.device_tables(dev)
    m.device_tables(dev, encode=True)
    return m


def make_parts(model, dev, n_parts, esc_every=0, seed=0, rows=(0, 40), size=PART):
    """Deterministic parts of ``size`` symbols: Laplace samples at each row's
    scale, clipped to the row; every ``esc_every``-th symbol escaped."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_parts):
        r = rng.integers(rows[0], rows[1], size).astype(np.int32)
        s = np.rint(rng.laplace(0.0, model.scales[r])).astype(np.int64)
        lo = model.vmin[r].astype(np.int64)
        s = np.clip(s, lo, lo + model.nsym[r] - 1)
        if esc_every:
            s[::esc_every] = 1_000_000
        out.append((torch.from_numpy(s.astype(np.int32)).to(dev), torch.from_numpy(r).to(dev)))
    return out


def info(data):
    """(lanes, words, escapes, blocks) of a stream."""
    lanes, bw, esc, words, _, _, _ = read_stream(memoryview(data))
    return lanes, int(words.size), int(esc.size), int(bw.size)


def _req(dev, which):
    return torch.cuda.memory_stats(dev)[f"requested_bytes.all.{which}"]


def measure(dev, fn):
    """(result, peak requested bytes above the start, bytes left in use)."""
    torch.cuda.synchronize(dev)
    gc.collect()
    base = _req(dev, "current")
    torch.cuda.reset_peak_memory_stats(dev)
    res = fn()
    torch.cuda.synchronize(dev)
    return res, _req(dev, "peak") - base, _req(dev, "current") - base


def prepare_bytes(n, E, parts=1):
    """`gpu.prepare`'s peak: cf, escape flags, per-program escape counts, the
    fetched block (sums, per-part counts, the first C claimed offsets) and,
    past C escapes, the escape ends, the offsets' low words (then their high
    words) and the compaction's table (56 B per part, past ``gpu._ESC_PARTS``
    parts)."""
    Q = _cdiv(n // parts, 1024) * parts
    C = min(gpu._ESC_SPEC, n)
    fetched = 8 * (4 + parts + C + _cdiv(C, 2))
    late = 8 * Q + 4 * E + (56 * parts if parts > gpu._ESC_PARTS else 0) if E > C else 0
    return 9 * n + 8 * Q + fetched + late


def encode_bytes(n, N, W):
    """`gpu.encode`'s peak with `prepare`'s ``cf``."""
    G = _cdiv(N, 32)
    return 8 * n + 4 * N * _cdiv(n, N) + 4 * W + 8 * (2 * G + N) + (24 * G if W else 0)


@pytest.fixture(scope="module", autouse=True)
def _warm(model, dev):
    """Compile every kernel variant (and warm torch's ops) before measuring."""
    for esc in (0, 7):
        s, r = make_parts(model, dev, 2, esc, size=4096)[0]
        lcrans.decode(lcrans.encode(s, r, model), r, model, device=dev)
        enc = lcrans.Encoder()
        enc.add(s, r, model)
        enc.add(s, r, model)
        enc.finish()


# ---------------------------------------------------------------- encoder
def test_add_holds_int32_copies(model, dev):
    parts = make_parts(model, dev, 2)
    n = 2 * PART
    enc = lcrans.Encoder()

    def add():
        for s, r in parts:
            enc.add(s, r.to(torch.int16), model, copy=True)  # narrower indexes are widened

    _, peak, held = measure(dev, add)
    assert held == 8 * n
    assert peak == 8 * n + 2 * PART  # + the caller's int16 temporary


def test_add_int64_indexes_leaves_them_alone(model, dev):
    """Wide indexes are clamped into an int32 copy, never in the caller's
    tensor (which an in-place clamp of ``a.to(int64)``, a no-op on int64,
    used to overwrite); values past int32 stay out of range. Measured: 8
    B/symbol peak and held, the copies only (one fused clamp kernel; torch's
    ``to`` + 2 ``masked_fill_`` added a 1 B/symbol bool temporary)."""
    idx = torch.tensor([-5, 0, 3, 63, 64, 200, 1 << 32, -(1 << 40), 1 << 40], dtype=torch.int64, device=dev)
    want = idx.tolist()
    enc = lcrans.Encoder()
    enc.add(torch.zeros(idx.numel(), dtype=torch.int32, device=dev), idx, model)
    assert idx.tolist() == want
    with pytest.raises(ValueError, match="6 indexes are out of range"):
        enc.finish()  # 2**32 does not wrap to row 0
    s, r = make_parts(model, dev, 1)[0]
    r64 = r.to(torch.int64)
    keep = r64.clone()
    enc = lcrans.Encoder()
    _, peak, held = measure(dev, lambda: enc.add(s, r64, model, copy=True))
    assert torch.equal(r64, keep)
    assert held == 8 * PART and peak == 8 * PART
    data = enc.finish()
    dec = lcrans.Decoder(data, device=dev)
    assert torch.equal(dec.decode(r64, model), s)  # the decoder's _rows path too
    assert dec.finish() == len(data) and torch.equal(r64, keep)


@pytest.mark.parametrize(
    "n_parts, esc_every, lanes, rows",
    [
        (1, 0, None, (0, 40)),  # default lanes, ~2.9 bits/symbol
        (1, 0, None, (63, 64)),  # high rate: W ~ n / 3
        (1, 100, None, (0, 40)),  # 1% escapes
        (1, 2, None, (0, 40)),  # 50% escapes
        (4, 100, None, (0, 40)),  # several parts
        (4, 2, None, (0, 40)),  # several parts, 50% escapes
        (1, 0, PART // 2, (0, 40)),  # forced lanes: regions 2 words/symbol, W = 0
        (1, 0, PART // 8, (63, 64)),  # forced lanes at a high rate: W > 0
    ],
)
def test_finish_peak(model, dev, n_parts, esc_every, lanes, rows):
    parts = make_parts(model, dev, n_parts, esc_every, rows=rows)
    n = n_parts * PART
    enc = lcrans.Encoder(lanes=lanes)
    for s, r in parts:
        enc.add(s, r, model)
    data, peak, left = measure(dev, enc.finish)
    N, W, E, _ = info(data)
    if lanes is not None:
        assert N == lanes
    assert E == (_cdiv(PART, esc_every) * n_parts if esc_every else 0)
    assert left == 0  # finish frees its transients (the encoder keeps its parts)
    if lanes is not None and rows == (0, 40):
        assert W == 0  # 64-bit states never renormalize in 2 steps
    elif lanes is not None:
        assert W > N  # the gather copies ~1.4 words per lane, 32768 blocks
    bound = max(prepare_bytes(n, E, n_parts), encode_bytes(n, N, W))
    assert bound <= peak <= bound + SLACK


@pytest.mark.parametrize("n_parts, esc_every", [(1, 0), (4, 100), (4, 2)])
def test_prepare_peak(model, dev, n_parts, esc_every):
    """`gpu.prepare` alone: no ``torch.cat`` of the parts (4 B/symbol), no
    ``nonzero`` index (8 B per escape); measured 9.03 B/symbol + 4 per escape
    past C (+ 32 B per part: the one-launch compaction's table), exactly
    ``prepare_bytes``."""
    parts = make_parts(model, dev, n_parts, esc_every)
    n = n_parts * PART
    (cost, bad, esc, cf), peak, left = measure(dev, lambda: gpu.prepare([(s, r, model) for s, r in parts], n))
    E = esc.size
    assert bad == 0 and E == (_cdiv(PART, esc_every) * n_parts if esc_every else 0)
    assert left == 8 * n  # cf; the escape offsets are on the host
    if E:
        s, r = (torch.cat(a).cpu().numpy() for a in zip(*parts))
        hit = s == 1_000_000
        assert np.array_equal(esc, 1_000_000 - (model.vmin + model.nsym)[r[hit]])
    assert prepare_bytes(n, E, n_parts) <= peak <= prepare_bytes(n, E, n_parts) + SLACK


def test_encoder_released_after_finish(model, dev):
    parts = make_parts(model, dev, 2, 50)

    def run():
        enc = lcrans.Encoder()
        for s, r in parts:
            enc.add(s, r, model)
        return enc.finish()

    _, _, left = measure(dev, run)
    assert left == 0


# ---------------------------------------------------------------- decoder
@pytest.mark.parametrize(
    "n_parts, esc_every, lanes",
    [(1, 0, None), (4, 0, None), (1, 100, None), (4, 100, None), (1, PART, None), (1, 0, PART // 2)],
)
def test_decode_peak(model, dev, n_parts, esc_every, lanes):
    parts = make_parts(model, dev, n_parts, esc_every)
    n = n_parts * PART
    enc = lcrans.Encoder(lanes=lanes)
    for s, r in parts:
        enc.add(s, r, model)
    data = enc.finish()
    del enc
    N, W, E, G = info(data)

    def run():
        dec = lcrans.Decoder(data, device=dev)
        outs = [dec.decode(r, model) for _, r in parts]
        assert dec.finish() == len(data)
        return outs

    outs, peak, left = measure(dev, run)
    assert all(torch.equal(o, s) for o, (s, _) in zip(outs, parts))
    assert left == 4 * n  # only the outputs remain: staging freed by finish
    # per 32 lanes their 8 B states (as one warp loads them); per block 3 int64 + 1 int32
    staging = 4 * max(W, 1) + 8 * max(E, 1) + 256 * _cdiv(N, 32) + 28 * G
    # escape fill, in place: the part's int8 markers + per-chunk counts
    # (1.004 B/symbol of the part, not of the stream; was 26)
    transient = PART + 8 * (_cdiv(PART, 2048) + 1) if E else 0
    # finish: check()'s 1 B/lane bool (the lanes back at 2**32)
    bound = staging + 4 * n + max(transient, N)
    assert bound <= peak <= bound + SLACK


# ---------------------------------------------------------------- leaks
def _pinned():
    return torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)


def test_no_leak_repeated_encode_decode(model, dev):
    parts = make_parts(model, dev, 2, 100)
    torch.cuda.synchronize(dev)
    gc.collect()
    base = _req(dev, "current")
    tables = {k: dict(v) for k, v in model._dev.items()}
    pinned = []
    for _ in range(4):
        enc = lcrans.Encoder()
        for s, r in parts:
            enc.add(s, r, model)
        data = enc.finish()
        del enc
        dec = lcrans.Decoder(data, device=dev)
        outs = [dec.decode(r, model) for _, r in parts]
        assert bool(dec.close())
        del dec, outs, data
        torch.cuda.synchronize(dev)
        assert _req(dev, "current") == base
        pinned.append(_pinned())
    # no new table uploads
    assert model._dev.keys() == tables.keys()
    for k, v in tables.items():
        assert model._dev[k].keys() == v.keys() and all(model._dev[k][t] is v[t] for t in v)
    # sequential decoders reuse torch's cached pinned staging: no growth
    assert pinned[-1] == pinned[0]


def test_abandoned_decoder_frees_device_memory(model, dev):
    parts = make_parts(model, dev, 2, 100)
    enc = lcrans.Encoder()
    for s, r in parts:
        enc.add(s, r, model)
    data = enc.finish()
    del enc

    def run():
        dec = lcrans.Decoder(data, device=dev)
        dec.decode(parts[0][1], model)  # never finished or closed

    _, _, left = measure(dev, run)
    assert left == 0


# ---------------------------------------------------------------- tables
@pytest.mark.parametrize("encode_first", [False, True])
@pytest.mark.parametrize("rows, precision", [(1, 12), (16, 16), (64, 24), (64, 30)])
def test_device_tables_size(dev, rows, precision, encode_first):
    """The encoder's tables hold no LUT (int32, rows x (2**lut_bits + 1):
    1.05 MB of 1.55 at 64 rows, P24); a later decode uploads it then."""
    grid = lcrans.scale_grid(n=rows) if rows > 1 else np.array([1.0])
    m = lcrans.laplace(grid, precision=precision)
    # cdf int32, start int64, vmin and nsym int32, LUT int32, cost int32
    common = 4 * m.cdf.size + 16 * rows
    lut = 4 * rows * ((1 << m.lut_bits) + 1)
    cost = 4 * m.cost.size
    calls = [lambda: m.device_tables(dev), lambda: m.device_tables(dev, encode=True)]
    sizes = [common + lut, cost] if not encode_first else [common + cost, lut]
    if encode_first:
        calls.reverse()
    for call, size in zip(calls, sizes):
        _, _, up = measure(dev, call)
        assert up == size
    _, _, again = measure(dev, lambda: (m.device_tables(dev), m.device_tables(dev, encode=True)))
    assert again == 0
    t = m.device_tables(dev)
    assert sorted(t) == ["cdf", "cost", "lut", "nsym", "start", "vmin"]


def test_encoder_uploads_no_lut(dev):
    """A stream encoded on the device uploads the encoder's tables only."""
    m = lcrans.laplace(lcrans.scale_grid(n=16), precision=16)
    s = torch.zeros(1000, dtype=torch.int32, device=dev)
    lcrans.encode(s, s, m)
    assert sorted(m.device_tables(dev, encode=True)) == ["cdf", "cost", "nsym", "start", "vmin"]
    assert lcrans.decode(lcrans.encode(s, s, m), s, m).equal(s)  # the decoder adds it
    assert "lut" in m.device_tables(dev, encode=True)


def test_device_tables_cuda_alias(dev):
    m = lcrans.laplace(lcrans.scale_grid())
    m.device_tables("cuda")
    _, _, more = measure(dev, lambda: m.device_tables(dev))
    assert more == 0
