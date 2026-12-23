import numpy as np
import pytest

import lcrans
from lcrans import Decoder, Encoder, Model, cpu, decode, encode, gaussian, laplace, scale_grid
from lcrans.format import LOG2_LUT, escape_bits, pack_escapes

I32_MIN, I32_MAX = -(2**31), 2**31 - 1


def _data(model, n, seed, family="laplace", spread=1.0):
    rng = np.random.default_rng(seed)
    s = np.exp(rng.uniform(np.log(0.05), np.log(300), n))
    y = rng.laplace(0, s) if family == "laplace" else rng.normal(0, s)
    return np.round(y * spread).astype(np.int32), model.index(s)


def _slots(y, idx, m):
    r = np.asarray(idx, np.int64)
    s = np.asarray(y, np.int64) - m.vmin[r]
    esc = (s < 0) | (s >= m.nsym[r])
    s = np.where(esc, m.nsym[r], s)
    c = m.cdf[m.start[r] + s].astype(np.int64)
    return c, m.cdf[m.start[r] + s + 1] - c, esc


def _prepare(y, idx, m):
    return cpu.prepare([(y, idx, m)], len(y))


def _offsets(y, idx, m):
    """Escape offsets of the escaped symbols, by the FORMAT.md definition."""
    r = np.asarray(idx, np.int64)
    s = np.asarray(y, np.int64) - m.vmin[r]
    esc = (s < 0) | (s >= m.nsym[r])
    return np.where(s < 0, s, s - m.nsym[r])[esc]


def _ideal_bits(y, idx, m):
    _, f, esc = _slots(y, idx, m)
    return float(np.sum(m.precision - np.log2(f))) + escape_bits(_offsets(y, idx, m))


def _round_trip(parts, lanes=None):
    enc = Encoder(lanes=lanes)
    for y, idx, m in parts:
        enc.add(y, idx, m)
    data = enc.finish()
    dec = Decoder(data)
    for y, idx, m in parts:
        out = dec.decode(idx, m)
        assert out.dtype == np.int32
        assert np.array_equal(out, y)
    assert dec.finish() == len(data)
    return data


def _attempt(data, parts):
    """'ok' if the stream decodes and verifies, 'error' on ValueError; any other
    exception (or a crash) fails the test."""
    try:
        dec = Decoder(data)
        for idx, m in parts:
            dec.decode(idx, m)
        dec.finish()
    except ValueError:
        return "error"
    return "ok"


@pytest.mark.parametrize("family", [laplace, gaussian])
@pytest.mark.parametrize("precision", [8, 16, 24, 30])
def test_round_trip_families(family, precision):
    m = family(scale_grid(), precision=precision)
    y, idx = _data(m, 3000, precision, family.__name__)
    _round_trip([(y, idx, m)])
    _round_trip([(y, idx, m)], lanes=33)


def test_round_trip_from_pmf_rows():
    rng = np.random.default_rng(5)
    m = Model.from_pmf(rng.random((7, 40)), rng.integers(-50, 50, 7), nsym=[40, 1, 0, 13, 2, 39, 5], escape=0.05, precision=12)
    idx = rng.integers(0, 7, 4000).astype(np.int32)
    y = (m.vmin[idx] + rng.integers(-3, 45, 4000)).astype(np.int32)
    _round_trip([(y, idx, m)], lanes=40)


@pytest.mark.parametrize("lanes", [1, 31, 32, 33, 100, 777, 10**6])
def test_forced_lanes(lanes):
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 777, lanes)
    data = _round_trip([(y, idx, m)], lanes=lanes)
    assert Decoder(data).lanes == min(lanes, 777)


def test_on_gpu_follows_the_cost_model():
    """``on_gpu`` is ``backend="auto"``'s pick for a CUDA ``device`` (the cost
    model, ``on_host``), ``True`` under ``backend="triton"``, and ``False``
    without a CUDA device; a stream routed to the host decodes there."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA (compute capability)")
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 777, 0)
    for lanes in (8, 64, 512, 777):
        data = encode(y, idx, m, lanes=lanes)
        dec = Decoder(data, device="cuda")
        assert dec.on_gpu == (not lcrans.coder.on_host(dec.lanes, dec.width, True, device="cuda"))
        assert Decoder(data, device="cuda", backend="triton").on_gpu
        assert not Decoder(data).on_gpu and not Decoder(data, device="cpu").on_gpu
        out = dec.decode(torch.from_numpy(idx).cuda(), m)
        assert out.is_cuda and dec._gpu == dec.on_gpu
        follow = Decoder(data)  # no device: the route follows the CUDA indexes
        follow.decode(torch.from_numpy(idx).cuda(), m)
        assert follow.on_gpu == follow._gpu
        follow.finish()
        np.testing.assert_array_equal(out.cpu().numpy(), y)
        dec.finish()


def test_lanes_argument_checked():
    """``lanes`` is None or an integer in [1, 2**20], on every path (the
    one-lane `encode` gate included); more lanes than symbols gives n."""
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 4, 0)
    y, idx = y.astype(np.int32), idx.astype(np.int32)
    for lanes in (0, -1, 2**20 + 1, 1.0, 1.9, True, "2"):
        with pytest.raises(ValueError):
            Encoder(lanes=lanes)
        with pytest.raises(ValueError):
            encode(y, idx, m, lanes=lanes)
    for lanes, n in ((np.int64(3), 3), (5, 4), (2**20, 4)):
        assert Decoder(encode(y, idx, m, lanes=lanes)).lanes == n
    with pytest.raises(ValueError):
        Encoder(backend="cuda")


def test_decode_declined_by_the_one_lane_path_opens_once(monkeypatch):
    """`decode` on a stream the one-call decoder declines (several lanes, or
    invalid) goes straight to the general parser: same values, same errors."""
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 300, 1)
    idx = idx.astype(np.int32)
    multi, one = encode(y, idx, m, lanes=3), encode(y, idx, m, lanes=1)
    calls = []
    monkeypatch.setattr(cpu.DecodeOne, "open", lambda *a: calls.append(a) or (None, 0))
    assert np.array_equal(decode(multi, idx, m), y)
    with pytest.raises(ValueError, match="corrupt"):
        decode(one, idx[::-1].copy(), m)  # other rows: decodes, does not verify
    with pytest.raises(ValueError, match="truncated"):
        decode(one[:-1], idx, m)
    assert not calls


def test_empty_and_single_symbol():
    m = laplace(scale_grid(), precision=16)
    data = encode(np.zeros(0, np.int32), np.zeros(0, np.int32), m)
    assert data == b"\x00"
    assert decode(data, np.zeros(0, np.int32), m).shape == (0,)
    assert Encoder().finish() == b"\x00"
    with pytest.raises(ValueError):
        decode(data, np.zeros(3, np.int32), m)
    for v in (0, 5, I32_MIN, I32_MAX):
        _round_trip([(np.array([v], np.int32), np.array([10], np.int32), m)])


def test_multi_part_boundaries_mid_step():
    rng = np.random.default_rng(7)
    lap = laplace(scale_grid(), precision=16)
    gau = gaussian(scale_grid(n=20), precision=16)
    pmf = Model.from_pmf(rng.random((3, 9)), [-4, 0, 100], nsym=[9, 0, 4], escape=0.2, precision=16)
    parts = []
    for k, (n, m) in enumerate([(37, lap), (50, gau), (1, pmf), (0, lap), (113, lap), (64, pmf), (300, gau)]):
        if m is pmf:
            idx = rng.integers(0, 3, n).astype(np.int32)
            y = rng.integers(-6, 105, n).astype(np.int32)
        else:
            y, idx = _data(m, n, 100 + k)
        parts.append((y, idx, m))
    for lanes in (None, 1, 32, 45, 565):
        _round_trip(parts, lanes=lanes)


@pytest.mark.parametrize("lanes", [33, 100, 1000])
def test_threaded_matches_serial(lanes, monkeypatch):
    rng = np.random.default_rng(lanes)
    lap = laplace(scale_grid(), precision=24)
    pmf = Model.from_pmf(rng.random((3, 9)), [-4, 0, 100], nsym=[9, 0, 4], escape=0.2, precision=24)
    parts = []
    for k, n in enumerate([2000, 1, 777, 5003]):
        if k % 2:
            parts.append((rng.integers(-6, 105, n).astype(np.int32), rng.integers(0, 3, n).astype(np.int32), pmf))
        else:
            parts.append((*_data(lap, n, k, spread=3.0), lap))
    serial = _round_trip(parts, lanes=lanes)
    monkeypatch.setattr(cpu, "_SERIAL", 0)
    monkeypatch.setattr(cpu, "_PREPARE_PAR", 0)
    assert _round_trip(parts, lanes=lanes) == serial


def test_threaded_large_parts_mid_step():
    m = gaussian(scale_grid(), precision=16)
    a = _data(m, 40007, 1, "gaussian", spread=4.0)
    b = _data(m, 33333, 2, "gaussian")
    _round_trip([(*a, m), (*b, m)], lanes=100)  # both parts above the serial threshold


def test_escapes_and_all_escape_rows():
    m = Model.from_pmf(np.ones((2, 3)), -1, nsym=[0, 3], escape=[1.0, 1e-6], precision=24)
    y = np.array([I32_MIN, I32_MAX, 0, -1, 1, 2, -2, 7, I32_MAX, I32_MIN] * 30, np.int32)
    idx = np.tile(np.array([0, 1], np.int32), 150)
    for lanes in (1, 7, 64):
        _round_trip([(y, idx, m)], lanes=lanes)
    lap = laplace(scale_grid(), precision=24)
    y2, idx2 = _data(lap, 5000, 1, spread=40.0)  # many escapes
    y2[::17] = I32_MIN
    y2[5::17] = I32_MAX
    data = _round_trip([(y2, idx2, lap), (y, idx, m)])
    assert lcrans.format.read_stream(memoryview(data))[2].size >= 2 * (5000 // 17)


def test_stream_embedded_at_offset():
    m = gaussian(scale_grid(), precision=24)
    y1, i1 = _data(m, 900, 11, "gaussian")
    y2, i2 = _data(m, 70, 12, "gaussian")
    d1, d2 = encode(y1, i1, m, lanes=40), encode(y2, i2, m)
    buf = bytearray(b"head") + d1 + d2 + b"\x00tail"
    dec = Decoder(buf, 4)
    assert np.array_equal(dec.decode(i1, m), y1)
    end = dec.finish()
    assert end == 4 + len(d1)
    dec = Decoder(memoryview(bytes(buf)), end)
    assert np.array_equal(dec.decode(i2, m), y2)
    assert dec.finish() == 4 + len(d1) + len(d2)
    assert np.array_equal(decode(np.frombuffer(bytes(buf), np.uint8), i2, m, offset=end), y2)


def test_close_returns_the_verdict_and_ends_the_decode():
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 3000, 4)
    data = encode(y, idx, m, lanes=40)
    dec = Decoder(data)
    assert np.array_equal(dec.decode(idx, m), y)
    assert dec.close() is True and dec.close() is True  # idempotent
    assert dec.end == len(data) and dec.finish() == len(data)
    with pytest.raises(ValueError):  # closed: nothing more to decode
        dec.decode(idx[:1], m)
    dec = Decoder(data)
    dec.decode(idx[:-1], m)  # one symbol short
    assert dec.close() is False
    with pytest.raises(ValueError):
        dec.finish()


def test_output_follows_indexes_type_and_shape():
    torch = pytest.importorskip("torch")
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 600, 3)
    data = encode(y.reshape(20, 30), idx.reshape(20, 30), m)
    assert data == encode(y, idx.astype(np.int64), m)
    assert data == encode(torch.from_numpy(y), torch.from_numpy(idx).to(torch.int16), m)
    out = decode(data, idx.reshape(4, 150), m)
    assert out.shape == (4, 150) and np.array_equal(out.ravel(), y)
    t = decode(data, torch.from_numpy(idx.astype(np.int64)).reshape(30, 20), m)
    assert isinstance(t, torch.Tensor) and t.dtype == torch.int32 and t.shape == (30, 20)
    assert np.array_equal(t.numpy().ravel(), y)
    assert np.array_equal(decode(data, idx.tolist(), m), y)


def test_deterministic():
    m = laplace(scale_grid(), precision=24)
    y, idx = _data(m, 20000, 9)
    a = encode(y, idx, m)
    m2 = laplace(scale_grid(), precision=24)
    assert encode(y.copy(), idx.copy(), m2) == a
    assert np.array_equal(m2.cdf, m.cdf)


def test_invalid_inputs():
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 100, 2)
    bad_idx = [idx + 64, idx - 64, idx.astype(np.int64) + 2**32]
    for b in bad_idx:
        with pytest.raises(ValueError):
            encode(y, b, m)
    small = Model.from_pmf(np.ones((2, 4)), precision=16)
    enc = Encoder()  # index 5 is valid globally (after `small`'s 2 rows), not locally
    enc.add(y[:10], np.full(10, 5, np.int32), small)
    enc.add(y, idx, m)
    with pytest.raises(ValueError):
        enc.finish()
    with pytest.raises(ValueError):
        encode(y.astype(np.int64) + 2**31, idx, m)
    with pytest.raises(ValueError):
        encode(y.astype(np.float32), idx, m)
    with pytest.raises(ValueError):
        encode(y[:-1], idx, m)
    with pytest.raises(TypeError):
        encode(y, idx, "laplace")
    enc = Encoder()
    enc.add(y, idx, m)
    with pytest.raises(ValueError):  # one precision per stream
        enc.add(y, idx, laplace(scale_grid(), precision=24))
    data = encode(y, idx, m)
    dec = Decoder(data)
    dec.decode(idx[:50], m)
    with pytest.raises(ValueError):
        dec.decode(idx[50:], laplace(scale_grid(), precision=24))
    with pytest.raises(ValueError):  # nothing decoded
        Decoder(data).finish()
    with pytest.raises(ValueError):  # too few symbols
        decode(data, idx[:-1], m)
    with pytest.raises(ValueError):  # too many symbols
        decode(data, np.r_[idx, idx[:1]], m)
    with pytest.raises(ValueError):  # other indexes
        decode(data, np.clip(idx + 7, 0, 63).astype(np.int32), m)
    with pytest.raises(ValueError):  # indexes out of range while decoding
        decode(data, idx + 64, m)


@pytest.mark.parametrize("parallel", [False, True])
def test_malformed_streams_raise_never_crash(parallel, monkeypatch):
    if parallel:
        monkeypatch.setattr(cpu, "_SERIAL", 0)
        monkeypatch.setattr(cpu, "_PREPARE_PAR", 0)
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 300, 21, spread=8.0)
    y[::50] = I32_MAX
    data = encode(y, idx, m, lanes=40)
    parts = [(idx, m)]
    _, _, esc, words, heads, _, _ = lcrans.format.read_stream(memoryview(data), 0)
    assert esc.size > 0
    word_start = len(data) - 4 * words.size - int(lcrans.format.head_bytes(heads).sum())
    _, _, _, kpos, epos, eend = lcrans.format._parse(np.frombuffer(data, np.uint8), 0)[:6]
    for k in range(len(data)):
        assert _attempt(data[:k], parts) == "error", k
    # rANS has no checksum: a flip can turn the stream into the valid code of
    # another message (e.g. a slot moved by exactly one equal-sized symbol),
    # but nearly every word flip must be detected, and every flip of the escapes
    # (their CRC sets lane 0's final state).
    rng = np.random.default_rng(0)
    caught = []
    for _ in range(300):
        buf = bytearray(data)
        pos = int(rng.integers(len(buf)))
        buf[pos] ^= 1 << int(rng.integers(8))
        res = _attempt(bytes(buf), parts)
        if pos >= word_start:
            caught.append(res == "error")
    assert np.mean(caught) > 0.9
    for pos in [kpos, *range(epos, eend)]:
        for b in range(8):
            buf = bytearray(data)
            buf[pos] ^= 1 << b
            assert _attempt(bytes(buf), parts) == "error", (pos, b)
    for _ in range(300):
        junk = rng.integers(0, 256, int(rng.integers(0, 200)), dtype=np.uint8).tobytes()
        if rng.random() < 0.5 and junk:  # plausible lane count
            junk = bytes([int(rng.integers(1, 80))]) + junk
        _attempt(junk, parts)
    # well-formed header, garbage states and words: sizes consistent
    hdr = data[:word_start]
    for _ in range(50):
        _attempt(hdr + rng.integers(0, 256, len(data) - word_start, dtype=np.uint8).tobytes(), parts)


def _cost_ref(y, idx, m):
    total, bad, escapes = 0, 0, []
    p = m.precision
    for v, r in zip(y.tolist(), idx.tolist()):
        if not 0 <= r < m.n_rows:
            bad += 1
            continue
        s = v - int(m.vmin[r])
        if not 0 <= s < int(m.nsym[r]):
            escapes.append(s if s < 0 else s - int(m.nsym[r]))
            s = int(m.nsym[r])
        st = int(m.start[r])
        f = int(m.cdf[st + s + 1]) - int(m.cdf[st + s])
        e = f.bit_length() - 1
        total += (p << 16) - ((e << 16) + int(LOG2_LUT[((f << 8) >> e) & 255]))
    return total, bad, escapes


@pytest.mark.parametrize("precision", [1, 12, 24, 30])
def test_prepare_cost_matches_python_reference(precision):
    m = laplace(scale_grid(), precision=precision)
    y, idx = _data(m, 70000, precision, spread=3.0)  # > one prepare chunk
    idx[::1000] = 64
    idx[1::1000] = -1
    cost, bad, esc, _ = cpu.prepare([(y, idx, m)], len(y))
    ref = _cost_ref(y, idx, m)
    assert (cost, bad, esc.tolist()) == ref
    assert esc.dtype == np.int64


def test_compression_efficiency():
    m = laplace(scale_grid(), precision=24)
    y, idx = _data(m, 1 << 20, 4)
    y[::4096] = 10**6  # some escapes
    data = encode(y, idx, m)
    lanes, _, esc, words, heads, end, _ = lcrans.format.read_stream(memoryview(data), 0)
    assert end == len(data) and lanes == lcrans.default_lanes(len(y), _prepare(y, idx, m)[0] >> 16)
    assert lanes == 64
    ideal = _ideal_bits(y, idx, m)
    state_bytes = int(lcrans.format.head_bytes(heads).sum())
    blob = pack_escapes(esc)[0]
    header_bits = 8 * (len(data) - (blob.size - 1) - 4 * words.size - state_bytes)
    payload = 8 * len(data) - header_bits
    assert ideal * 0.999 < payload <= ideal * 1.005 + 64 * lanes
    est = (_prepare(y, idx, m)[0] >> 16) + 8 * blob.size
    assert abs(est - ideal) < 0.005 * ideal


def test_cross_backend_byte_identical():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from lcrans import gpu

    if not gpu.available():
        pytest.skip("no Triton device")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = laplace(scale_grid(), precision=16)
    g = Model.from_pmf(np.ones((2, 3)), -1, nsym=[0, 3], escape=[1.0, 1e-3], precision=16)
    y1, i1 = _data(m, 150, 31, spread=6.0)
    y1[::40] = I32_MIN
    y2 = np.array([5, I32_MAX, 0, 1, -1, 9] * 7, np.int32)
    i2 = np.tile(np.array([0, 1], np.int32), 21)
    for lanes in (None, 33):
        cpu_enc = Encoder(lanes=lanes)
        gpu_enc = Encoder(lanes=lanes, backend="triton")
        for y, i, mm in ((y1, i1, m), (y2, i2, g)):
            cpu_enc.add(y, i, mm)
            gpu_enc.add(torch.from_numpy(y).to(dev), torch.from_numpy(i).to(dev), mm)
        data = cpu_enc.finish()
        assert gpu_enc.finish() == data
        dec = Decoder(data, backend="triton", device=dev)
        a = dec.decode(torch.from_numpy(i1).to(dev), m)
        b = dec.decode(i2, g)  # numpy indexes, numpy out
        assert dec.finish() == len(data)
        assert np.array_equal(a.cpu().numpy(), y1) and np.array_equal(b, y2)


def test_lane_policy_counts_escapes():
    """FORMAT.md: est_bits = (sum of cost_fp >> 16) + 8 * (1 + payload bytes). An
    escape-only row costs 0 in cost_fp (f = 2**P), so only the escape term sizes the lanes."""
    m = Model.from_pmf(np.zeros((1, 0)), nsym=0, escape=1.0, precision=16)
    n = 1 << 20
    for y, lanes in ((np.arange(n), 64), (np.zeros(n), 31)):  # zeros: 2 bits each
        data = encode(y.astype(np.int32), np.zeros(n, np.int32), m)
        est = 8 * pack_escapes(y)[0].size
        assert Decoder(data).lanes == lcrans.default_lanes(n, est) == lanes, (est, lanes)


def test_escape_free_streams_unchanged():
    """Streams without escapes are byte-identical to those of lcrans 9ab06fe (before the
    escape codes and their CRC): one-lane and general paths, both widths, two models."""
    import hashlib

    rng = np.random.default_rng(11)
    m = laplace(scale_grid(), precision=16)
    g = Model.from_pmf(rng.random((3, 7)) + 0.1, [-3, 0, 5], escape=1e-3, precision=16)
    h = hashlib.sha256()
    for n, lanes, width in ((1, None, None), (100, None, None), (5000, 7, 1), (5000, 40, 32), (70000, None, None),
                            (70000, 300, None), (3000, 1, None)):
        s = np.exp(rng.uniform(np.log(0.11), np.log(256.0), n))
        idx = m.index(s)
        lo = m.vmin[idx]
        y = np.clip(np.round(rng.laplace(0.0, s)), lo, lo + m.nsym[idx] - 1).astype(np.int32)
        enc = Encoder(lanes=lanes, width=width)
        enc.add(y, idx, m)
        i2 = rng.integers(0, 3, 50).astype(np.int32)
        enc.add((g.vmin[i2] + rng.integers(0, 7, 50)).astype(np.int32), i2, g)
        h.update(enc.finish())
    assert h.hexdigest() == "454e9cf17a5b2d9a67393f337d13771a54907e8df18e3bd35205442a8e25ab3b"


def test_every_int32_round_trips_at_the_edges():
    """INT32_MIN, INT32_MAX and their neighbours under rows at both ends of int32 and rows
    without regular symbols, on every host path; the escape offsets reach +-(2**32 - 1)."""
    lo, hi = I32_MIN, I32_MAX
    m = Model.from_pmf(np.ones((6, 4)), [lo, hi - 3, 0, lo, hi, -7], nsym=[4, 4, 0, 0, 0, 1],
                       escape=[1e-3, 1e-3, 1.0, 1.0, 1.0, 0.5], precision=16)
    vals = np.array([lo, lo + 1, lo + 3, lo + 4, lo + 5, -8, -7, -6, -1, 0, 1, hi - 4, hi - 3, hi - 1, hi], np.int32)
    y = np.tile(vals, 6 * 3)
    idx = np.repeat(np.arange(6, dtype=np.int32), vals.size * 3)
    esc = _offsets(y, idx, m)
    assert esc.min() == -(2**32) + 1 and esc.max() == 2**32 - 1
    for lanes in (1, 2, 5, 33):
        for width in (1, 32):
            data = encode(y, idx, m, lanes=lanes, width=width)
            assert np.array_equal(decode(data, idx, m), y)
            dec = Decoder(data, _one=False)
            assert np.array_equal(dec.decode(idx, m), y) and dec.finish() == len(data)
    # a stream decoded under another row may rebuild a value outside int32: an error, no wrap
    data = encode(y[:1], np.array([1], np.int32), m)  # INT32_MIN below row 1
    with pytest.raises(ValueError):
        decode(data, np.array([0], np.int32), m)  # d = 2**31 - 1 below row 0: INT32_MIN - 2**31
    with pytest.raises(ValueError):
        dec = Decoder(data, _one=False)
        dec.decode(np.array([0], np.int32), m)
        dec.finish()


def test_escape_order_selection():
    """The encoder's k is the smallest minimizing the payload (2 bit_length(d + 2**k) - k
    bits per code), whatever the values' spread; ties go to the smaller k."""
    m = Model.from_pmf(np.zeros((1, 0)), nsym=0, escape=1.0, precision=16)  # d = v or -1 - v
    rng = np.random.default_rng(5)
    cases = [(np.zeros(9), 0), (np.full(9, -1), 0), (np.full(9, 1000), 10), (np.full(9, 1024), 9),
             (np.full(9, 2**31 - 1), 31), (np.full(9, -(2**31)), 31),
             (np.array([0, 2**31 - 1]), 0),  # 66 bits at every k up to 31
             (np.arange(-500, 500), None), (rng.geometric(1e-3, 999) * rng.choice([-1, 1], 999), None),
             (rng.integers(-(2**31), 2**31, 99), None)]
    for y, k in cases:
        y = y.astype(np.int32)
        d = [int(v) if v >= 0 else -1 - int(v) for v in y]
        costs = [sum(2 * (e + (1 << j)).bit_length() - j for e in d) for j in range(33)]
        assert k is None or costs.index(min(costs)) == k
        k = costs.index(min(costs))
        data = encode(y, np.zeros(y.size, np.int32), m)
        assert pack_escapes(lcrans.format.read_stream(memoryview(data))[2])[0][0] == k
        assert data[2 if y.size <= 128 else 3] == k  # h (5 bytes of state), E - 1, then k
        assert m.bits(y, np.zeros(y.size, np.int32)) == costs[k]  # escape-only row: no rANS bits


def test_one_lane_encode_finds_escapes_and_bad_rows_anywhere():
    """The one-lane `encode` codes backwards while checking symbols from the front, and starts
    over (lane 0 then starts at 2**32 + crc) once it finds an escape: the bytes are the general
    path's wherever the escapes are, met by either front first; a bad row anywhere raises."""
    m = laplace(scale_grid(), precision=16)
    for n in (1, 2, 3, 4, 5, 9, 40):
        y0, idx = _data(m, n, n)
        hi = (m.vmin + m.nsym)[idx]
        cases = [[i] for i in range(n)] + [[0, n - 1], [n // 3, n // 2], list(range(n))]
        for pos in cases:
            y = y0.copy()
            y[pos] = hi[pos] + 7
            enc = Encoder(lanes=1)
            enc.add(y, idx, m)
            data = encode(y, idx, m)
            assert data == enc.finish() and np.array_equal(decode(data, idx, m), y), (n, pos)
            for b in range(n):
                bad = idx.copy()
                bad[b] = 64
                with pytest.raises(ValueError):
                    encode(y, bad, m)


def test_decode_from_non_contiguous_buffer():
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 500, 5)
    data = encode(y, idx, m)
    strided = np.frombuffer(data, np.uint8).repeat(2)[::2]
    assert not strided.flags.c_contiguous
    assert np.array_equal(decode(strided, idx, m), y)
    assert np.array_equal(decode(np.frombuffer(data, np.uint8).repeat(2).reshape(-1, 2)[:, 0], idx, m), y)


def test_empty_parts_of_mixed_precision_rejected_at_add():
    enc = Encoder()
    empty = np.zeros(0, np.int32)
    enc.add(empty, empty, laplace([1.0], precision=16))
    with pytest.raises(ValueError):
        enc.add(empty, empty, laplace([1.0], precision=24))


def test_parts_with_distinct_models_round_trip():
    """Each part is coded under its own model's tables (no concatenation)."""
    rng = np.random.default_rng(3)
    models = [Model.from_pmf(rng.random((3, k)), -k // 2, escape=0.01, precision=20) for k in (5, 9, 40, 200)]
    models.append(laplace(scale_grid(), precision=20))
    parts = []
    for k, m in enumerate(models * 2):
        idx = rng.integers(0, m.n_rows, 300 + k).astype(np.int32)
        y = (m.vmin[idx] + rng.integers(-2, m.nsym[idx] + 2)).astype(np.int32)
        parts.append((y, idx, m))
    for lanes in (None, 7, 64):
        _round_trip(parts, lanes=lanes)


def test_narrow_index_dtypes():
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 400, 8)
    data = encode(y, idx, m)
    for dt in (np.uint8, np.int8, np.int16, np.uint16):
        assert encode(y, idx.astype(dt), m) == data
        assert np.array_equal(decode(data, idx.astype(dt), m), y)
    bad = idx.astype(np.uint8)
    bad[7] = 200  # out of range of the 64-row model, not truncated
    with pytest.raises(ValueError):
        encode(y, bad, m)
    with pytest.raises(ValueError):
        decode(data, bad, m)


def test_torch_symbols_add_without_host_sync(monkeypatch):
    torch = pytest.importorskip("torch")
    m = laplace(scale_grid(), precision=16)
    y, idx = _data(m, 300, 6)
    enc = Encoder()

    def no_sync(*a, **k):
        raise AssertionError("Encoder.add read a device value on the host")

    with monkeypatch.context() as mp:
        for name in ("__int__", "__bool__", "__index__", "item", "tolist"):
            mp.setattr(torch.Tensor, name, no_sync)
        enc.add(torch.from_numpy(y).to(torch.int16), torch.from_numpy(idx).to(torch.uint8), m)
        enc.add(torch.from_numpy(y).to(torch.int64), torch.from_numpy(idx).to(torch.int64), m)
    assert enc.finish() == _round_trip([(y, idx, m), (y, idx, m)])
    big = torch.from_numpy(y).to(torch.int64)
    big[3] = 2**31  # caught at finish, not at add
    enc = Encoder()
    enc.add(big, torch.from_numpy(idx), m)
    with pytest.raises(ValueError):
        enc.finish()


def test_warmup_cpu():
    import lcrans

    lcrans.warmup(precision=(12, 24))
    lcrans.warmup("cpu")  # not CUDA: the host kernels only


def test_warmup_runs_split_kernels(monkeypatch):
    names = ["_prepare_wide_ser", "_prepare_wide_par", "_encode_split_ser"]
    if cpu.THREADS > 1:
        names.append("_encode_split_par")
    ran = set()
    for name in names:
        def spy(*args, name=name, kernel=getattr(cpu, name)):
            ran.add(name)
            return kernel(*args)

        monkeypatch.setattr(cpu, name, spy)
    lcrans.warmup()
    assert ran == set(names)
