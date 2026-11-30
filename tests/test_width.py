"""Block width 1: every lane its own word stream (README, Stream format).

Width-1 streams must decode exactly on both backends, be byte-identical
between them, carry their width in the header, and leave width-32 streams
(the default) byte for byte as they were."""

from importlib.util import find_spec

import numpy as np
import pytest

import lcrans
from lcrans import Decoder, Encoder, default_lanes, encode, laplace, scale_grid
from lcrans.format import (BLOCK, MIN_LANE_SYMS, WIDE, as_buffer, default_width, read_stream, read_stream_width,
                           write_stream)

torch = pytest.importorskip("torch")
needs_triton = pytest.mark.skipif(find_spec("triton") is None, reason="needs triton")
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # cpu: Triton interpreter (conftest)
M = laplace(scale_grid(0.1, 64.0, 48), precision=16)


def _data(n, seed, esc=3):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, M.n_rows, n).astype(np.int32)
    sym = rng.laplace(0, 2.0 ** rng.uniform(-3, 5, n)).round().astype(np.int32)
    if esc and n > esc:
        sym[rng.choice(n, esc, replace=False)] = rng.integers(10**5, 2**30, esc) * rng.choice([-1, 1], esc)
    return sym, idx


def _decode(data, idx, backend):
    ix = torch.from_numpy(idx).to(DEV) if backend == "triton" else idx
    d = Decoder(data, backend=backend)
    v = d.decode(ix, M)
    d.finish()
    return v.cpu().numpy() if torch.is_tensor(v) else v


@pytest.mark.parametrize("n,lanes", [(40, 2), (1000, 31), (1000, 33), (5000, 64), (20000, 777), (300, 300)])
@pytest.mark.parametrize("enc_backend", ["numba", "triton"])
@needs_triton
def test_width1_round_trip_and_backends_agree(n, lanes, enc_backend):
    sym, idx = _data(n, n + lanes)
    data = encode(sym, idx, M, lanes=lanes, width=1, backend=enc_backend)
    assert read_stream_width(as_buffer(data))[6] == 1
    if enc_backend == "triton":
        assert data == encode(sym, idx, M, lanes=lanes, width=1, backend="numba")
    for dec_backend in ("numba", "triton"):
        np.testing.assert_array_equal(_decode(data, idx, dec_backend), sym)


def test_default_width_follows_the_lane_count():
    """width=None (the default): 1 for 2..WIDTH1_MAX_LANES lanes, else 32."""
    assert [default_width(k) for k in (1, 2, 255, 256, 257, 1024)] == [32, 1, 1, 1, 32, 32]
    sym, idx = _data(5000, 1)
    for lanes in (2, 40, 256, 257):
        a = encode(sym, idx, M, lanes=lanes)
        assert read_stream_width(as_buffer(a))[6] == default_width(lanes)
        assert a == encode(sym, idx, M, lanes=lanes, width=default_width(lanes))
        b = encode(sym, idx, M, lanes=lanes, width=BLOCK)  # forced: width 32 at any lane count
        assert read_stream_width(as_buffer(b))[6] == BLOCK


def test_lane_floor():
    """The policy keeps at least one lane per MIN_LANE_SYMS symbols, whatever
    the payload, so a highly compressible stream still decodes in parallel."""
    big = 16 * MIN_LANE_SYMS
    assert default_lanes(big, 0) == 16 and default_lanes(big, 66560 * 40) == 40
    assert default_lanes(big - 1, 0) == 15 and default_lanes(MIN_LANE_SYMS - 1, 0) == 1
    assert default_lanes(big) == big >> 14  # no estimate: the symbol count alone


@pytest.mark.skipif(DEV != "cuda", reason="the routing is for CUDA inputs")
@pytest.mark.parametrize("lanes", [3, 4000])  # host, device at any thread count (`on_host`)
def test_auto_backend_by_lane_count(lanes, monkeypatch):
    """backend="auto" with CUDA inputs: a stream of few lanes is coded and
    decoded on the host (CUDA tensors in and out), else on the device; the
    bytes are the same either way."""
    sym, idx = _data(4 * lanes + 5, lanes)
    s, i = torch.from_numpy(sym).cuda(), torch.from_numpy(idx).cuda()
    from lcrans import cpu, gpu

    calls = []
    for be in (cpu, gpu):
        monkeypatch.setattr(be, "encode", (lambda f, tag: lambda *a: calls.append(tag) or f(*a))(be.encode, be.__name__))
    data = encode(s, i, M, lanes=lanes)
    width = lcrans.format.default_width(lanes)
    host = lcrans.coder.on_host(lanes, width, decode=False)
    assert calls == ["lcrans.cpu" if host else "lcrans.gpu"]
    assert data == encode(sym, idx, M, lanes=lanes)
    d = Decoder(data)
    out = d.decode(i, M)
    assert out.is_cuda and torch.equal(out, s)
    assert d._gpu == (not lcrans.coder.on_host(lanes, width, decode=True))
    d.finish()
    d = Decoder(data, backend="triton")  # forced: the device at any lane count
    assert torch.equal(d.decode(i, M), s) and d._gpu
    d.finish()


def test_on_host_cost_model():
    """The routing model against measured crossovers (16M symbols): host or
    device, whichever was faster, on a V100 (arch 7: 20 and 5 host threads)
    and an A40 (arch 8: 8 and 4)."""
    def on_host(lanes, w, dec, t, arch):
        return lcrans.coder.on_host(lanes, w, dec, threads=t, arch=arch)

    assert on_host(256, 1, False, 20, 7) and not on_host(384, BLOCK, False, 20, 7)
    assert on_host(512, BLOCK, True, 20, 7) and not on_host(768, BLOCK, True, 20, 7)
    assert on_host(128, 1, False, 5, 7) and not on_host(384, BLOCK, False, 5, 7)
    assert on_host(256, 1, True, 10, 7) and not on_host(512, BLOCK, True, 10, 7)
    assert on_host(256, 1, False, 8, 8) and not on_host(384, BLOCK, False, 8, 8)
    assert on_host(128, 1, True, 8, 8) and not on_host(256, 1, True, 8, 8)
    assert on_host(128, 1, True, 4, 8) and not on_host(192, 1, True, 4, 8)
    # fewer threads, or fewer blocks than threads, favour the device; so does a newer GPU
    for lanes, w in ((64, 1), (256, 1), (512, BLOCK), (1024, BLOCK)):
        for dec in (False, True):
            hs = [on_host(lanes, w, dec, t, 7) for t in (1, 2, 4, 8, 16, 32, 64)]
            assert hs == sorted(hs)
            assert on_host(lanes, w, dec, 8, 7) >= on_host(lanes, w, dec, 8, 8) == on_host(lanes, w, dec, 8, 9)
    assert on_host(2, 1, True, 1, 6) and not on_host(1 << 16, BLOCK, False, 1 << 10, 7)


@pytest.mark.skipif(DEV != "cuda", reason="the staging is for CUDA indexes")
@pytest.mark.parametrize("lanes", [1, 5])
def test_host_decode_of_cuda_indexes_in_chunks(lanes, monkeypatch):
    """A few-lane stream decoded from CUDA indexes runs on the host through
    pinned chunks: parts of uneven sizes spanning several chunks (and one
    within a chunk), escapes included, on a side stream, give the host decode's
    values as CUDA tensors."""
    monkeypatch.setattr(lcrans.coder, "STAGE_CHUNK", 1000)
    sizes = (3500, 700, 2001)
    sym, idx = _data(sum(sizes), lanes, esc=6)
    data = encode(sym, idx, M, lanes=lanes)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        d, o = Decoder(data), 0
        for k in sizes:
            ix = torch.from_numpy(idx[o : o + k]).cuda().view(1, k)
            out = d.decode(ix, M)
            assert out.is_cuda and out.shape == (1, k) and not d._gpu
            assert np.array_equal(out.cpu().numpy().ravel(), sym[o : o + k])
            o += k
        d.finish()


def test_one_lane_ignores_width():
    sym, idx = _data(3000, 2)
    assert encode(sym, idx, M, lanes=1, width=1) == encode(sym, idx, M, lanes=1)


def test_width1_costs_one_word_count_per_lane():
    """Width 1 adds one block word count (a varint) per lane, nothing else:
    the same states, escapes and words, regrouped per lane."""
    sym, idx = _data(20000, 3)
    a, b = (encode(sym, idx, M, lanes=256, width=w) for w in (BLOCK, 1))
    ra, rb = read_stream_width(as_buffer(a)), read_stream_width(as_buffer(b))
    assert ra[0] == rb[0] == 256
    np.testing.assert_array_equal(ra[4], rb[4])  # lane final states
    np.testing.assert_array_equal(ra[2], rb[2])  # escapes
    assert ra[3].size == rb[3].size and rb[1].size == 256 and ra[1].size == 8
    assert 0 < len(b) - len(a) <= 3 * 256


@pytest.mark.parametrize("backend", ["numba", "triton"])
@needs_triton
def test_width1_multi_part_partial_decode(backend):
    """Parts not aligned to the lane count, decoded one at a time."""
    parts = [_data(n, 10 + n, esc=1) for n in (1, 517, 64, 3001, 2)]
    enc = Encoder(lanes=97, width=1, backend=backend)
    for s, i in parts:
        enc.add(s, i, M)
    data = enc.finish()
    for dec_backend in ("numba", "triton"):
        d = Decoder(data, backend=dec_backend)
        for s, i in parts:
            ix = torch.from_numpy(i).to(DEV) if dec_backend == "triton" else i
            v = d.decode(ix, M)
            np.testing.assert_array_equal(v.cpu().numpy() if torch.is_tensor(v) else v, s)
        assert d.finish() == len(data)


def test_header_round_trip_and_old_reader():
    sym, idx = _data(4000, 4)
    data = encode(sym, idx, M, lanes=100, width=1)
    N, bw, esc, words, heads, end, w, _ = read_stream_width(as_buffer(data))
    assert (N, w, bw.size, end) == (100, 1, 100, len(data))
    assert write_stream(N, bw, esc, words, heads, width=w) == data
    assert read_stream(as_buffer(data))[0] == 100  # the 7-tuple API reads it too
    # the width marker sits above every lane count an old decoder accepts
    assert WIDE > lcrans.format.MAX_LANES


def test_bad_width_and_corruption():
    sym, idx = _data(4000, 5)
    for w in (0, 2, 16, 33, True, "auto"):
        with pytest.raises(ValueError):
            Encoder(width=w)
    data = bytearray(encode(sym, idx, M, lanes=50, width=1))
    for k in range(1, 40):  # every header / count byte flipped: rejected or a failed decode
        c = bytearray(data)
        c[k] ^= 0x40
        with pytest.raises(ValueError):
            _decode(bytes(c), idx, "numba")
    with pytest.raises(ValueError):
        _decode(bytes(data[:-1]), idx, "numba")


@pytest.mark.skipif(DEV != "cuda", reason="65536 lanes in the Triton interpreter is slow")
def test_width1_more_blocks_than_a_grid_axis():
    """Width 1 with > 65535 lanes: the encoder's gather grid swaps its axes."""
    sym, idx = _data(2 * 70000, 6, esc=0)
    a = encode(sym, idx, M, lanes=70000, width=1, backend="triton")
    assert a == encode(sym, idx, M, lanes=70000, width=1, backend="numba")
    np.testing.assert_array_equal(_decode(a, idx, "triton"), sym)


@pytest.mark.parametrize("width", [1, 32])
@pytest.mark.parametrize("lanes", [2, 37, 64, 300])
def test_fused_host_encode_matches_packed_slots(lanes, width):
    """`cpu.encode_parts` (one model: slots looked up while coding) writes
    what `prepare` + `cpu.encode` (packed slots) write, with part boundaries
    mid-step and empty parts."""
    from lcrans import cpu

    parts = [(*_data(k, k + lanes, esc=1), M) for k in (0, 517, 1, lanes + 3, 0, 4001, 2)]
    n = sum(p[0].size for p in parts)
    cf = cpu.prepare(parts, n)[3]
    want = cpu.encode(cf, lanes, M.precision, width)
    got = cpu.encode_parts(parts, lanes, M.precision, width)
    for a, b in zip(want, got):
        np.testing.assert_array_equal(a, b)
    enc = Encoder(lanes=lanes, width=width, backend="numba")
    for s, i, _ in parts:
        enc.add(s, i, M)
    data = enc.finish()
    d = Decoder(data)
    for s, i, _ in parts:
        np.testing.assert_array_equal(d.decode(i, M), s)
    d.finish()
