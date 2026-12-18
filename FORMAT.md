# lcrans stream format

The normative byte layout and coding procedure of an lcrans stream, as written
by both backends. For usage, see [README.md](README.md).

All integers little endian. `varint` is unsigned LEB128 in its shortest form
(the last of several bytes is not 0), at most 9 bytes, so values below `2**63`.

```
varint  h                    0: the stream holds no symbols (nothing follows); else
                             bit 0: has_escapes, bit 1: multi (0: N = 1, 1: N >= 2), and
                             N = 1:  h >> 2 = B, the lane's byte count (B >= 5)
                             N >= 2: h >> 2 = N - 2 (N <= 2**20): block width W = 32, or
                                     h >> 2 = 2**21 + N - 2: W = 1
varint  E - 1                only if has_escapes: E >= 1 escaped values
u8      k                    only if has_escapes: the escape codes' Exp-Golomb order, k <= 32
varint  block_words[G]       N >= 2 only, G = ceil(N / W): each block's renormalization words
u8      codes[ceil(N / 4)]   N >= 2 only: k_j - 5 for lane j in bits 2 (j mod 4) .. 2 (j mod 4) + 1
                             of byte j div 4; the last byte's unused bits are 0
bits    escapes              only if has_escapes: E escape codes (below), in global symbol
                             order, then 0 bits to a byte boundary
        states               each lane's final encoder state x_j, lanes ascending, in k_j bytes
                             (5 to 8): k_j = ceil(bit_length(x_j) / 8), so its top byte is not 0;
                             N = 1: k = 5 + (B - 5) mod 4
u32     words                N = 1: (B - k) / 4 words; N >= 2: sum(block_words) words,
                             the block streams back to back in block order
```

For N = 1 the escape codes come before the lane's B bytes, and their length
is found by parsing them.

A decoder rejects a varint that is not in shortest form or longer than 9
bytes, a state whose top byte is 0 (so every state is in
`[2**32, 2**64)`), `B < 5`, nonzero unused code bits, `N > 2**20`, `k > 32`,
an escape code with `q > 32 - k`, nonzero escape padding bits and any count
or code that runs past the end of the buffer.

**Lanes.** The stream's symbols, all parts concatenated in `add` order, are
numbered by a global position `p`. Symbol `p` is coded on lane `p mod N` at
step `p div N`. Lanes are grouped in blocks of W lanes, W = 32 or 1 (lane
`j` is in block `j div W`; the last block may be partial). Each block owns one
word stream.
The encoder never uses more lanes than symbols (`1 <= N <= n`).

**Streams.** `StreamsEncoder` writes several streams back to back, with
nothing before, between or after them. Its parts, in `add` order, are cut
into streams by their symbol counts (a `Split` part counts once, before
expansion): a stream ends at the first part that brings it to `S = syms`
symbols or more, so parts are never split (a part of `S` symbols or more
ends the stream it joins). The last stream holds the parts after the
last cut: the empty stream `0x00` if they hold no symbols, absent if there
are none (no parts: no bytes). `S` is not stored: the decoder replays the
same part sizes with the same `S`. Each stream picks its own `N`.

**Coder.** rANS with a 64-bit state in `[2**32, 2**64)`, 32-bit words, and
model precision `P` (`1 <= P <= 30`; every model in a stream must share `P`).
A model row `r` has `nsym[r] >= 0` regular slots for values
`vmin[r] .. vmin[r] + nsym[r] - 1` plus one escape slot `nsym[r]`, and a
cumulative table `cdf[r][0 .. nsym[r] + 1]` with `cdf[r][0] = 0`,
`cdf[r][nsym[r] + 1] = 2**P`, every slot frequency `>= 1`.

Slot of value `v` under row `r`: `s = v - vmin[r]` if `0 <= s < nsym[r]`, else
`nsym[r]` (escape; `v` goes to `escapes`). `c = cdf[r][s]`,
`f = cdf[r][s + 1] - c`.

**Escapes.** With `lo = vmin[r]` and `hi = lo + nsym[r] - 1`, an escaped `v`
(`v < lo` or `v > hi`, any `v` if `nsym[r] = 0`) is stored as its distance
past the row's edge and the side: `d = lo - 1 - v`, side 0, if `v < lo`; else
`d = v - hi - 1`, side 1 (`0 <= d < 2**32`). Its code is `d` in Exp-Golomb
order `k`, then the side bit: with `u = d + 2**k` and
`q = bit_length(u) - k - 1`, `q` zero bits, the `bit_length(u)` bits of `u`
most significant first (the first is 1), then the side bit: `2q + k + 2`
bits. Stream bit `i` is bit `i mod 8` (least significant first) of payload
byte `i div 8`. The encoder's `k` is the smallest in `[0, 32]` that
minimizes the payload's bits; it depends on the escaped values only, so
every backend writes the same codes. A decoder reads the codes before any
rANS decoding and rebuilds each value under the row its symbol decodes
with: `v = lo - 1 - d` (side 0) or `v = hi + 1 + d` (side 1), a decoding
error if outside int32.

**Integrity.** With escapes, lane 0's initial encoder state is
`x0 = 2**32 + crc`, `crc` the CRC-32 (IEEE, as `zlib.crc32`) of the byte
`k` followed by the escape payload's bytes (padding included; with `N >= 2`
the two are not adjacent); every other lane, and lane 0 without escapes,
starts at `2**32`. A decoder computes `crc` when it parses the stream and
requires lane 0 to end at `x0`. A change to `k` or the codes that keeps the
payload's length and flips up to two bits, or a burst of up to 32 bits, is
always caught; other changes (including any that change the payload's
length, which shifts what follows) are caught with probability about
`1 - 2**-32`. The other bytes have no checksum.
It costs under 1 bit on average: lane 0 starts at most 1 bit higher.

Encoder, per lane, symbols in decreasing step, state starting at `x = x0` on
lane 0 and `x = 2**32` on the others:

```
if x >= f << (64 - P):  emit(x & 0xFFFFFFFF); x >>= 32
x = ((x // f) << P) + (x % f) + c
```

then store the final state in `states`. The test is exact: compute it as
`x >> (64 - P) >= f`, since `f << (64 - P)` overflows 64 bits when `f = 2**P`
(the escape slot of a row with `nsym = 0`, which never renormalizes).
Decoder, per lane, starting from the lane's state in `states`, symbols in
increasing step:

```
slot = x & (2**P - 1);  s = the largest slot with cdf[r][s] <= slot
x = f * (x >> P) + slot - c
if x < 2**32:  x = x << 32 | next_word()
```

A valid stream leaves lane 0 at `x == x0` and every other lane at
`x == 2**32`, with every word and escape consumed and every escaped value
in int32.

**Word order.** Block `g`'s stream: its lanes' renormalization words in
ascending `(step, lane)` order, i.e. exactly the order in which a decoder
walking steps ascending and the block's lanes ascending consumes them (for
`N = 1`, the lane's words in decode order).

**Block width.** W = 32 (the default) lets a GPU warp step a block's lanes in
lockstep and read its words coalesced. A block is the unit of host
parallelism, though: a block's lanes take their words from one stream in step
order, so one thread decodes the whole block, and the host gets `N / 32`
independent streams. With W = 1 every lane is its own block, so the host
decodes all `N` lanes in parallel (one task per thread). The cost is one
`block_words` varint per lane instead of per 32 lanes, about 1 byte per lane.
The GPU decodes both widths, with per-lane read cursors at W = 1. The
encoder's default (`width=None`, `default_width`) is W = 1 for 2 to
`WIDTH1_MAX_LANES = 256` lanes and W = 32 otherwise: on 16M symbols, W = 1
encodes 1.2-4x and decodes 1.2-3x faster on the host up to 256 lanes (and is
no slower on the GPU there), while from 512 lanes W = 32 decodes as fast or
faster on the host, is faster on the GPU from 16384 lanes, and is smaller
(about 2 bytes per lane: the per-lane word counts). `width=1` or `width=32`
forces a width. A one-lane stream has no width (W = 32 is reported).

**Lane policy** (`lcrans.default_lanes`): `N = n div 2**14` (at least 1), rounded to the
nearest multiple of 32 once it reaches 32; capped at `est_bits div 66560`, i.e.
a budget of `8.125` bytes per lane within `1/1024` of the estimated payload;
raised to at least `n div 2**20` (`MIN_LANE_SYMS`), so a highly compressible
stream still splits into chains of at most about `2**20` steps (16 lanes for
16M symbols decode about 3x faster than one); clamped to `[1, min(n, 65536)]`.
The floor costs at most about 7 bytes per `2**20` symbols. The `8.125` bytes are a constant of the
policy, not a measurement: a lane actually costs about 4.8 bytes at W = 32
(the 4 bytes of its initial state `2**32`, carried by its final state, plus
that state's byte rounding and length code) and about 7 at W = 1 (plus its
word count), so default streams spend about 0.03-0.08% of the payload on
lanes (measured on 16M-symbol fields at 0.3 to 7.4 bits per symbol), and up to
7 bytes per `2**20` symbols where the floor applies (0.35% of a 30 KB payload
of 16M symbols). The encoder's estimate is
`est_bits = (Σ cost_fp(f) >> 16) + 8 * (1 + X)`: the exact integer sum of
fixed-point `-log2(f / 2**P)` (16 fractional bits, see `lcrans.format`) over
every coded symbol, escape slots included, truncated to whole bits, plus the
byte `k` and the `X` bytes of the escape payload (no term without escapes).
Every backend therefore picks the
same `N`. `lanes=` forces `N = min(lanes, n)`, for an integer `lanes` in
`[1, 2**20]` (`ValueError` otherwise); the decoder reads `N` from the stream.
