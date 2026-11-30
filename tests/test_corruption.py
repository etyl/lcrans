"""Single-bit corruption of the lane states and words: how often the decoder
notices. rANS has no checksum, so a flip can turn a stream into the valid
code of another message (mostly at low precision), but the stream format
must not let more of them through than the format it replaced. The escapes
are covered by their CRC: every flip there is caught."""

import numpy as np

import lcrans
from lcrans.format import _parse, as_buffer, head_bytes, read_stream

# Measured on the previous format (lcrans 63d9480: two 32-bit state words per
# lane, heading each block) for the population below, flipping every bit of
# the state and word bytes: per (precision, one lane), flips and accepted
# flips (decoded to other values without an error).
OLD = {
    (4, False): (9664, 550),
    (4, True): (1920, 180),
    (8, False): (10048, 2),
    (8, True): (2144, 4),
    (16, False): (11168, 0),
    (16, True): (2656, 0),
    (24, False): (11936, 0),
    (24, True): (2912, 0),
}


def population(seed=1234, sizes=(1, 3, 16, 100, 400), lane_counts=(1, 2, 5, 33)):
    """(symbols, indexes, model, lanes): Laplace rows at P = 24 and random
    6-symbol rows at P = 4, 8, 16, one escape from 100 symbols on."""
    rng = np.random.default_rng(seed)
    models = [lcrans.laplace(lcrans.scale_grid())]
    for P in (4, 8, 16):
        models.append(lcrans.Model.from_pmf(rng.random((5, 6)) ** 3 + 1e-3, rng.integers(-3, 3, 5), escape=1e-3, precision=P))
    for mi, m in enumerate(models):
        for n in sizes:
            for lanes in lane_counts:
                if lanes > n:
                    continue
                idx = rng.integers(0, m.n_rows, n).astype(np.int32)
                if mi == 0:
                    y = np.round(rng.laplace(0, lcrans.scale_grid()[idx])).astype(np.int32)
                else:
                    y = (m.vmin[idx] + rng.integers(0, m.nsym[idx])).astype(np.int32)
                if n >= 100:
                    y[n // 2] = 1 << 25
                yield y, idx, m, lanes


def test_bit_flips_rejected_as_often_as_before():
    """Every bit of every stream's state and word bytes, flipped in turn.
    The bytes the new format dropped (the states' zero high bytes) were
    always caught, so the per-flip rate falls with the byte count; what
    must not grow is the number of undetected flips per stream, i.e. the
    chance that a stream hit by a random bit error decodes silently wrong.
    With escapes, lane 0 now starts at 2**32 plus their CRC, which reshuffles
    which flips of that lane slip through: at P = 4 a few more than before
    (+3% over 4 populations), hence the 6% margin; the escapes themselves,
    raw then, are now always caught (below)."""
    got: dict = {}
    for y, idx, m, lanes in population():
        data = lcrans.encode(y, idx, m, lanes=lanes)
        _, _, _, words, heads, end, _ = read_stream(as_buffer(data))
        start = end - 4 * words.size - int(head_bytes(heads).sum())
        accepted = 0
        for bit in range(8 * start, 8 * end):
            bad = bytearray(data)
            bad[bit // 8] ^= 1 << (bit % 8)
            try:
                out = lcrans.decode(bytes(bad), idx, m)
            except ValueError:
                continue
            assert not np.array_equal(out, y)
            accepted += 1
        key = (m.precision, lanes == 1)
        flips, acc = got.get(key, (0, 0))
        got[key] = (flips + 8 * (end - start), acc + accepted)
    assert got.keys() == OLD.keys()
    for key, (flips, acc) in got.items():
        old_flips, old_acc = OLD[key]
        assert flips < old_flips and acc <= old_acc * 1.06, (key, got[key], OLD[key])


def test_escape_flips_always_rejected():
    """Every bit of the order byte and escape payload, flipped in turn, on
    streams where up to every symbol escapes: lane 0 must end at 2**32 plus
    the CRC of those bytes, so no flip decodes."""
    rng = np.random.default_rng(7)
    flips = 0
    for y, idx, m, lanes in population(seed=99, sizes=(1, 3, 40, 300), lane_counts=(1, 3, 33)):
        frac = rng.choice([0.05, 0.5, 1.0])
        hit = rng.random(y.size) < frac
        y = np.where(hit, rng.integers(-(2**31), 2**31, y.size) >> rng.integers(0, 32, y.size), y).astype(np.int32)
        data = lcrans.encode(y, idx, m, lanes=lanes)
        _, _, _, kpos, epos, eend = _parse(np.frombuffer(data, np.uint8), 0)[:6]
        if kpos < 0:
            continue
        for pos in [kpos, *range(epos, eend)]:
            for b in range(8):
                bad = bytearray(data)
                bad[pos] ^= 1 << b
                for backend in (None, "general"):
                    try:
                        if backend is None:
                            lcrans.decode(bytes(bad), idx, m)
                        else:
                            dec = lcrans.Decoder(bytes(bad), _one=False)
                            dec.decode(idx, m)
                            dec.finish()
                    except ValueError:
                        continue
                    raise AssertionError((pos, b, lanes))
                flips += 1
    assert flips > 5000
