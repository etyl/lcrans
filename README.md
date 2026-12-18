# lcrans

**lcrans** (rANS for learned compression): interleaved rANS entropy
coding on the CPU (numba) and the GPU (Triton, on torch tensors). Both
backends write **byte-identical streams**: encode on one, decode on the other.

Each symbol is coded under its own model row, e.g. the quantized scale a
hyperprior predicted. Models are integer tables built with integer arithmetic
only, so coded probabilities are identical on every platform and device.

## Install

```
pip install "lcrans @ git+https://github.com/etyl/lcrans.git"          # CPU
pip install "lcrans[gpu] @ git+https://github.com/etyl/lcrans.git"     # + torch, Triton
```

## Quickstart

```python
import torch, lcrans

# symbols: int32 quantized latents; scales: their predicted scales (same shape)
model = lcrans.laplace(lcrans.scale_grid())     # 64 Laplace rows, scales 0.11 .. 256
idx = model.index(scales)                        # nearest row per symbol
data = lcrans.encode(symbols, idx, model)        # int32 symbols; numpy -> CPU
out = lcrans.decode(data, idx, model)            # == symbols

# GPU: same calls with CUDA tensors; the output stays on the device.
out = lcrans.decode(data, torch.from_numpy(idx).cuda(), model)
```

The decoder must use the same indexes and the same model as the encoder:
compute indexes only from data the decoder also has, deterministically. A
different row decodes silently to wrong values.

A stream can hold several parts, each with its own model (all of one
precision). The decoder replays them in order, so a part's indexes may depend
on earlier decoded parts:

```python
enc = lcrans.Encoder()
enc.add(sym_a, idx_a, model_a)
enc.add(sym_b, idx_b, model_b)
data = enc.finish()

dec = lcrans.Decoder(data)          # device="cuda": decode on the GPU when faster
a = dec.decode(idx_a, model_a)
b = dec.decode(idx_b, model_b)
end = dec.finish()                  # checks the stream, returns its end offset
```

## API

| | |
|---|---|
| `laplace(scales)`, `gaussian(scales)` | zero-mean discretized rows, one per scale |
| `flat_laplace(scales, eps=2**-16, octave=None)` | Laplace with a small uniform tail, for rare large outliers; with `octave`, scales too wide for one row return a `Split` |
| `Split(base, rows, octave)` | `base` extended to `rows` rows, `octave` per doubling of the scale: a symbol past base codes as its high bits under a base row plus uniform low bits. Takes a `Model`'s place in `Encoder.add` / `Decoder.decode`; `.low`, `.row` per row, `.bits`, `.device_tables` |
| `Model.from_pmf(pmf, vmin=0, *, nsym=None, escape=0.0, precision=24)` | rows from any weights (numpy or torch) |
| `Model.from_cdf(cdf, lengths=None, offset=0, *, precision=16, scales=None)` | rows from quantized CDFs, e.g. CompressAI's `_quantized_cdf`, `_cdf_length`, `_offset` |
| `scale_grid(lo=0.11, hi=256.0, n=64)` | geometric scale grid |
| `model.index(scales)` | nearest row per scale (numpy or torch), for models built from scales |
| `model.bits(symbols, indexes)` | payload bits without encoding: float64 sum of `-log2 p`, plus the escape codes |
| `model.device_tables(device)` | upload a model's tables ahead of a sync-free GPU decode |
| `warmup(device=None, *, precision=24, tune=True)` | load the kernels (and compile Triton's, per precision) and, with `tune`, run the GPU probe before the first real call |
| `encode(symbols, indexes, model)`, `decode(data, indexes, model, *, device=None)` | one-part streams |
| `Encoder(*, backend="auto")` | `.add(symbols, indexes, model, *, copy=False)`, `.finish()` |
| `Decoder(data, offset=0, *, device=None, backend="auto")` | `.decode(indexes, model)`, `.finish()`, `.close()`, `.on_gpu` |
| `StreamsEncoder(*, syms, backend="auto")` | `.add(symbols, indexes, model, *, copy=False)`, `.finish()` (the streams, a list of bytes) |
| `StreamsDecoder(data, offset=0, *, syms, device=None, backend="auto")` | `.decode(indexes, model)`, `.finish()`, `.close()`, `.end` |

Values outside a row's range are escaped: stored as their distance past the
row's edge in a variable-length (Exp-Golomb) code, so every int32
round-trips, and a value just outside the range costs a few bits, not 32.
For a mean-shifted model, code `round(y - mu)` and add `mu` back.

## Things to know

- **Inputs are not copied.** `add` keeps int32 inputs by reference: leave them
  unchanged until `finish()` returns, or pass `copy=True`. `StreamsEncoder.add`
  keeps them whatever their dtype.
- **Background encoding.** The host kernels release the GIL: to overlap
  coding with inference, submit `encode` (or `Encoder.finish`) to your own
  `ThreadPoolExecutor`. Threaded kernels run one at a time per process.
  `StreamsEncoder` does it for you, stream by stream: its memory grows with
  the output, not the input.
- **Backends.** `backend="auto"` codes numpy arrays and CPU tensors on the CPU.
  With CUDA inputs it picks the GPU or the host per stream, whichever is
  faster for its lane count; the bytes are the same. `"numba"` and `"triton"`
  force a backend.
- **Per-machine tuning.** The first GPU routing decision on a machine measures
  its GPU against its CPU (~1.5 s) and caches the result in `~/.cache/lcrans`
  (`LCRANS_CACHE_DIR`). Run `python -m lcrans.tune` to do it ahead of time;
  `LCRANS_TUNE=0` uses built-in defaults.
- **No host syncs on the GPU.** A Triton decode with `device=` set, CUDA
  indexes and `device_tables` uploaded never waits for the host; `finish()`
  syncs once, `close()` not at all.
- **Threads.** `NUMBA_NUM_THREADS` caps the CPU kernels.
- **No full checksum.** `finish()` rejects nearly every corrupted stream,
  but a damaged stream can occasionally decode to other values. The escaped
  values are covered by a CRC-32 folded into a lane's state (under 1 bit),
  so damage to them is caught (small damage always, the rest bar about
  `2**-32`).

The stream layout and coder are specified in [FORMAT.md](FORMAT.md).

## License

MIT, see [LICENSE](LICENSE).
