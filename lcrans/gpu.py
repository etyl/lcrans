"""Triton backend of the coder on torch tensors (CUDA, or CPU under ``TRITON_INTERPRET=1``).

Lanes renormalize in ascending lane order: streams match the numba backend word for word.
"""

from __future__ import annotations

import contextlib
import itertools
import os
import threading

import numpy as np

try:
    import torch
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover - depends on the install
    torch = triton = tl = None
    _HAVE_TRITON = False

from .format import BLOCK, LOWER, MAX_LANES, block_lanes

_SLOT_BLOCK = 1024
_GATHER_BLOCK = 2048
_ESC_CHUNK = 2048
_ESC_PARTS = 2
_ESC_SPEC = 4096  # escape offsets fetched with prepare's sums (48 KiB); past them, a second sync
assert -(-MAX_LANES // BLOCK) <= 65535


def available() -> bool:
    """Triton importable, with CUDA or the interpreter."""
    if not _HAVE_TRITON:
        return False
    return torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"


def _cdiv(a: int, b: int) -> int:
    return -(-int(a) // int(b))


_INTERPRET_LOCK = threading.Lock() if os.environ.get("TRITON_INTERPRET") == "1" else None


def _on(dev):
    """Make ``dev`` current (Triton ignores tensor devices); serialize interpreter launches."""
    if _INTERPRET_LOCK is not None:
        return _interpreted(dev)
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


@contextlib.contextmanager
def _interpreted(dev):
    with _INTERPRET_LOCK, torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
        yield


if _HAVE_TRITON:

    @triton.jit(do_not_specialize=["n", "rows"])
    def _rows_kernel(a_ptr, out_ptr, n, stride, rows, BLK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLK + tl.arange(0, BLK)
        m = i < n
        v = tl.load(a_ptr + i * stride, mask=m, other=0)
        v = tl.minimum(tl.maximum(v, -1), rows)
        tl.store(out_ptr + i, v.to(tl.int32), mask=m)

    @triton.jit(do_not_specialize=["n", "n_rows", "q0", "part", "C"])
    def _slot_kernel(
        sym_ptr,
        row_ptr,
        cdf_ptr,
        cost_ptr,
        start_ptr,
        vmin_ptr,
        nsym_ptr,
        cf_ptr,  # int64 out: c | f << 32
        esc_ptr,
        count_ptr,  # int64 per program: escapes
        head_ptr,  # int64, zeroed: cost sum, bad rows, escapes, wide escapes, then escapes per part
        off_ptr,  # int64: the first C escape offsets to be claimed, in no particular order
        prog_ptr,  # int32: their programs (stream-wide)
        n,
        n_rows,
        q0,  # the part's first program, stream-wide
        part,
        C,
        BLK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        i = pid.to(tl.int64) * BLK + tl.arange(0, BLK)
        m = i < n
        v = tl.load(sym_ptr + i, mask=m, other=0).to(tl.int64)
        r = tl.load(row_ptr + i, mask=m, other=0).to(tl.int64)
        bad = (r < 0) | (r >= n_rows)
        r = tl.minimum(tl.maximum(r, 0), n_rows - 1)
        st = tl.load(start_ptr + r, mask=m, other=0)
        ns = tl.load(nsym_ptr + r, mask=m, other=0).to(tl.int64)
        s0 = v - tl.load(vmin_ptr + r, mask=m, other=0).to(tl.int64)
        esc = (s0 < 0) | (s0 >= ns)
        s = tl.where(esc, ns, s0)
        c = tl.load(cdf_ptr + st + s, mask=m, other=0).to(tl.int64)
        f = tl.load(cdf_ptr + st + s + 1, mask=m, other=1).to(tl.int64) - c
        tl.store(cf_ptr + i, c | (f << 32), mask=m)
        ok = m & ~bad
        e = (esc & ok).to(tl.int8)
        tl.store(esc_ptr + i, e, mask=m)
        cost = tl.load(cost_ptr + st + s, mask=ok, other=0).to(tl.int64)
        tl.atomic_add(head_ptr, tl.sum(cost, 0))
        nbad = tl.sum((m & bad).to(tl.int64), 0)
        if nbad > 0:
            tl.atomic_add(head_ptr + 1, nbad)
        e32 = e.to(tl.int32)
        cnt = tl.sum(e32, 0).to(tl.int64)
        tl.store(count_ptr + pid, cnt)
        if cnt > 0:
            # claim cnt entries; the host restores the stream order (by program, stably)
            pos = tl.atomic_add(head_ptr + 2, cnt) + (tl.cumsum(e32, 0) - e32).to(tl.int64)
            tl.atomic_add(head_ptr + 4 + part, cnt)
            t = tl.where(s0 < 0, s0, s0 - ns)
            wide = tl.sum(((e32 != 0) & ((t < -(1 << 31)) | (t >= (1 << 31)))).to(tl.int64), 0)
            if wide > 0:  # offsets past int32: the compaction then fetches their high words too
                tl.atomic_add(head_ptr + 3, wide)
            w = (e32 != 0) & (pos < C)
            tl.store(off_ptr + pos, t, mask=w)
            tl.store(prog_ptr + pos, tl.zeros([BLK], tl.int32) + q0 + pid, mask=w)

    @triton.jit(do_not_specialize=["Q", "P"])
    def _esc_kernel(
        sym_ptr,  # int32 symbols
        row_ptr,  # int32 rows (in range where escaped)
        vmin_ptr,  # int32 per row
        nsym_ptr,  # int32 per row
        tab_ptr,  # TAB: int64 [first programs | first positions | ends | 4 shifts (sym, row, vmin, nsym)], P each
        esc_ptr,
        count_ptr,  # int64 escapes per program
        end_ptr,
        out_ptr,  # int32 per escape: its offset's low (HI: high) word
        Q,
        P,  # TAB: parts; else the part's symbols
        TAB: tl.constexpr,
        HI: tl.constexpr,
        BLK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cnt = tl.load(count_ptr + pid)
        if TAB:
            j = 0
            for k in range(0, P, 64):
                t = k + tl.arange(0, 64)
                f = tl.load(tab_ptr + t, mask=t < tl.where(cnt > 0, P, 0), other=Q)
                j += tl.sum((f <= pid).to(tl.int32), 0)
            j = tl.maximum(j - 1, 0)
            q = tl.load(tab_ptr + j)
            o = tl.load(tab_ptr + P + j)
            hi = tl.load(tab_ptr + 2 * P + j)
            sh_s = tl.load(tab_ptr + 3 * P + j)
            sh_r = tl.load(tab_ptr + 4 * P + j)
            sh_v = tl.load(tab_ptr + 5 * P + j)
            sh_n = tl.load(tab_ptr + 6 * P + j)
        else:
            q = 0
            o = 0
            hi = P.to(tl.int64)
            sh_s = 0
            sh_r = 0
            sh_v = 0
            sh_n = 0
        if cnt > 0:  # most programs of a sparse stream have none
            i = o + (pid - q).to(tl.int64) * BLK + tl.arange(0, BLK)
            e = tl.load(esc_ptr + i, mask=i < hi, other=0).to(tl.int32)
            pos = tl.load(end_ptr + pid) - cnt + (tl.cumsum(e, 0) - e).to(tl.int64)
            m = e != 0
            v = tl.load(sym_ptr + (i + sh_s), mask=m, other=0).to(tl.int64)
            r = tl.load(row_ptr + (i + sh_r), mask=m, other=0).to(tl.int64)
            s0 = v - tl.load(vmin_ptr + (r + sh_v), mask=m, other=0).to(tl.int64)
            t = tl.where(s0 < 0, s0, s0 - tl.load(nsym_ptr + (r + sh_n), mask=m, other=0).to(tl.int64))
            if HI:
                t = t >> 32
            tl.store(out_ptr + pos, t.to(tl.int32), mask=m)

    @triton.jit(do_not_specialize=["G"])
    def _gather_kernel(
        buf_ptr,
        out_ptr,
        meta_ptr,  # int64 [source starts | destination starts | lengths], G each
        G,
        BLK: tl.constexpr,
        SWAP: tl.constexpr = False,
    ):
        if SWAP:
            g = tl.program_id(0)
            k = tl.program_id(1).to(tl.int64) * BLK + tl.arange(0, BLK)
        else:
            g = tl.program_id(1)
            k = tl.program_id(0).to(tl.int64) * BLK + tl.arange(0, BLK)
        m = k < tl.load(meta_ptr + 2 * G + g)
        v = tl.load(buf_ptr + tl.load(meta_ptr + g) + k, mask=m)
        tl.store(out_ptr + tl.load(meta_ptr + G + g) + k, v, mask=m)

    @triton.jit(do_not_specialize=["n", "N", "T", "x0"])
    def _enc_kernel(
        cf_ptr,  # int64 per symbol: c | f << 32
        words_ptr,
        base_ptr,
        wpos_ptr,  # int64 per block: region size in, first used word out
        heads_ptr,
        n,
        N,
        T,
        x0,  # lane 0's initial state
        P: tl.constexpr,
        BLK: tl.constexpr,
        W: tl.constexpr = 32,  # block width: BLK or 1
    ):
        g = tl.program_id(0)
        j = g.to(tl.int64) * BLK + tl.arange(0, BLK)
        act = j < N
        if W == 1:
            base = tl.load(base_ptr + j, mask=act, other=0)
            w = tl.load(wpos_ptr + j, mask=act, other=0)
        else:
            base = tl.load(base_ptr + g)
            w = tl.load(wpos_ptr + g)
        LO32 = tl.full([BLK], 0xFFFFFFFF, tl.uint64)
        x = tl.where(j == 0, x0.to(tl.int64).to(tl.uint64), tl.full([BLK], 1 << 32, tl.uint64))
        p = (T - 1).to(tl.int64) * N + j
        cf_n = tl.load(cf_ptr + p, mask=act & (p < n), other=1 << 32)
        for tt in range(T):
            p = (T - 1 - tt).to(tl.int64) * N + j
            valid = act & (p < n)
            cf = cf_n.to(tl.uint64)
            c = cf & LO32
            f = cf >> 32
            cf_n = tl.load(cf_ptr + p - N, mask=act & (p >= N), other=1 << 32)
            # x >= f << (64 - P), safe for f == 2**P
            need = valid & ((x >> (64 - P)) >= f)
            ni = need.to(tl.int32)
            if W == 1:
                pos = w - 1
                w -= ni.to(tl.int64)
            else:
                cnt = tl.sum(ni, 0).to(tl.int64)
                pos = w - cnt + (tl.cumsum(ni, 0) - ni).to(tl.int64)
                w -= cnt
            tl.store(
                words_ptr + base + pos,
                (x & LO32).to(tl.uint32).to(tl.int32, bitcast=True),
                mask=need,
            )
            x = tl.where(need, x >> 32, x)
            q = x // f
            x = tl.where(valid, (q << P) + (x - q * f) + c, x)
        tl.store(heads_ptr + j, x.to(tl.int64, bitcast=True), mask=act)
        if W == 1:
            tl.store(wpos_ptr + j, w, mask=act)
        else:
            tl.store(wpos_ptr + g, w)

    @triton.jit
    def _row_meta(r, a, start_ptr, nsym_ptr, vmin_ptr, n_rows):
        r = r.to(tl.int64)
        bad = a & ((r < 0) | (r >= n_rows))
        r = tl.minimum(tl.maximum(r, 0), n_rows - 1)
        st = tl.load(start_ptr + r, mask=a, other=0)
        ns = tl.load(nsym_ptr + r, mask=a, other=0)
        vm = tl.load(vmin_ptr + r, mask=a, other=0)
        return r, st, ns, vm, tl.max(bad.to(tl.int32), 0)

    @triton.jit(do_not_specialize=["n", "N", "pos0", "t0", "steps", "n_rows"])
    def _dec_kernel(
        row_ptr,
        out_ptr,  # int32, 0 at escapes
        mark_ptr,  # int8 escape markers (HAS_ESC only)
        cdf_ptr,
        start_ptr,
        vmin_ptr,
        nsym_ptr,
        lut_ptr,  # int32 (rows, LB) flat
        x_ptr,
        words_ptr,
        gbase_ptr,
        glen_ptr,
        rpos_ptr,
        err_ptr,
        n,
        N,
        pos0,
        t0,
        steps,
        n_rows,
        P: tl.constexpr,
        SHIFT: tl.constexpr,  # P - lut_bits
        LB: tl.constexpr,  # 2**lut_bits + 1
        HAS_ESC: tl.constexpr,
        BLK: tl.constexpr,
        W: tl.constexpr = 32,  # block width: BLK or 1
    ):
        n = n.to(tl.int64)  # ints may arrive as i32: widen before arithmetic
        N = N.to(tl.int64)
        pos0 = pos0.to(tl.int64)
        t0 = t0.to(tl.int64)
        g = tl.program_id(0)
        j = g.to(tl.int64) * BLK + tl.arange(0, BLK)
        act = j < N
        x = tl.load(x_ptr + j).to(tl.uint64, bitcast=True)
        if W == 1:
            base = tl.load(gbase_ptr + j, mask=act, other=0)
            glen = tl.load(glen_ptr + j, mask=act, other=0)
            rp = tl.load(rpos_ptr + j, mask=act, other=0)
            err = tl.load(err_ptr + j, mask=act, other=0)
        else:
            base = tl.load(gbase_ptr + g)
            glen = tl.load(glen_ptr + g)
            rp = tl.load(rpos_ptr + g)
            err = tl.load(err_ptr + g)
        end = pos0 + n
        LOW = tl.full([BLK], 1 << 32, tl.uint64)
        SLOT = tl.full([BLK], (1 << P) - 1, tl.uint64)
        p = t0 * N + j
        a = act & (p >= pos0) & (p < end)
        r = tl.load(row_ptr + (p - pos0), mask=a, other=0)
        rr_n, st_n, ns_n, vm_n, bad_n = _row_meta(
            r, a, start_ptr, nsym_ptr, vmin_ptr, n_rows
        )
        r_n = tl.load(row_ptr + (p + N - pos0), mask=act & (p + N < end), other=0)
        for tt in range(steps):
            p = (t0 + tt) * N + j
            a = act & (p >= pos0) & (p < end)
            rr, st, ns, vm = rr_n, st_n, ns_n, vm_n
            err |= bad_n
            rr_n, st_n, ns_n, vm_n, bad_n = _row_meta(
                r_n, act & (p + N < end), start_ptr, nsym_ptr, vmin_ptr, n_rows
            )
            q2 = p + 2 * N
            r_n = tl.load(row_ptr + (q2 - pos0), mask=act & (q2 < end), other=0)

            # largest s with cdf[s] <= slot: LUT bracket, then binary search
            slot = x & SLOT
            lp = lut_ptr + rr * LB + (slot >> SHIFT).to(tl.int64)
            lo = tl.load(lp, mask=a, other=0)
            hi = tl.load(lp + 1, mask=a, other=0)
            rowp = cdf_ptr + st
            while tl.max(hi - lo, 0) > 0:
                mid = (lo + hi + 1) >> 1
                open_ = hi > lo
                cv = tl.load(rowp + mid, mask=open_, other=0).to(tl.uint64)
                le = cv <= slot
                lo = tl.where(open_ & le, mid, lo)
                hi = tl.where(open_ & ~le, mid - 1, hi)
            c = tl.load(rowp + lo, mask=a, other=0).to(tl.uint64)
            f = tl.load(rowp + lo + 1, mask=a, other=1).to(tl.uint64) - c
            x = tl.where(a, f * (x >> P) + slot - c, x)

            need = a & (x < LOW)
            ni = need.to(tl.int32)
            if W == 1:
                q = rp
            else:
                q = rp + (tl.cumsum(ni, 0) - ni).to(tl.int64)
            inb = q < glen
            wd = tl.load(words_ptr + base + q, mask=need & inb, other=0)
            x = tl.where(need, (x << 32) | wd.to(tl.uint32, bitcast=True).to(tl.uint64), x)
            if W == 1:
                err |= (need & ~inb).to(tl.int32)
                rp += ni.to(tl.int64)
            else:
                err |= tl.max((need & ~inb).to(tl.int32), 0)
                rp += tl.sum(ni, 0).to(tl.int64)

            esc = lo == ns
            o = p - pos0
            tl.store(out_ptr + o, tl.where(esc, 0, vm + lo), mask=a)
            if HAS_ESC:
                tl.store(mark_ptr + o, esc.to(tl.int8), mask=a)
            else:
                err |= tl.max((a & esc).to(tl.int32), 0)
        tl.store(x_ptr + j, x.to(tl.int64, bitcast=True), mask=act)
        if W == 1:
            tl.store(rpos_ptr + j, rp, mask=act)
            tl.store(err_ptr + j, err, mask=act)
        else:
            tl.store(rpos_ptr + g, rp)
            tl.store(err_ptr + g, err)

    @triton.jit(do_not_specialize=["n"])
    def _esc_count_kernel(mark_ptr, cnt_ptr, n, CHUNK: tl.constexpr):
        g = tl.program_id(0)
        i = g.to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
        mk = tl.load(mark_ptr + i, mask=i < n, other=0)
        tl.store(cnt_ptr + g, tl.sum(mk.to(tl.int64), 0))

    @triton.jit(do_not_specialize=["n_chunks", "E"])
    def _esc_scan_kernel(
        cnt_ptr,  # int64 [n_chunks + 1]: counts in, first escape indexes out
        cursor_ptr,
        err_ptr,
        n_chunks,
        E,
        BLK: tl.constexpr,
    ):
        run = tl.load(cursor_ptr)
        for k in range(0, n_chunks, BLK):
            i = k + tl.arange(0, BLK)
            m = i < n_chunks
            c = tl.load(cnt_ptr + i, mask=m, other=0)
            tl.store(cnt_ptr + i, run + tl.cumsum(c, 0) - c, mask=m)
            run += tl.sum(c, 0)
        tl.store(cnt_ptr + n_chunks, run)
        tl.store(cursor_ptr, run)
        tl.store(err_ptr, tl.load(err_ptr) | (run > E).to(tl.int32))

    @triton.jit(do_not_specialize=["n", "E", "n_rows"])
    def _esc_fill_kernel(
        out_ptr,
        mark_ptr,
        first_ptr,
        esc_ptr,  # int64 offsets, at least 1 entry
        row_ptr,
        vmin_ptr,
        nsym_ptr,
        err_ptr,
        n,
        E,
        n_rows,
        CHUNK: tl.constexpr,
    ):
        g = tl.program_id(0)
        lo = tl.load(first_ptr + g)
        i = g.to(tl.int64) * CHUNK + tl.arange(0, CHUNK)
        hi = tl.where(tl.load(first_ptr + g + 1) > lo, n, 0)
        mk = tl.load(mark_ptr + i, mask=i < hi, other=0).to(tl.int32)
        e = mk != 0
        k = tl.minimum(lo + (tl.cumsum(mk, 0) - 1).to(tl.int64), E - 1)
        t = tl.load(esc_ptr + k, mask=e, other=0)
        r = tl.load(row_ptr + i, mask=e, other=0).to(tl.int64)
        r = tl.minimum(tl.maximum(r, 0), n_rows - 1)  # bad rows are flagged by _dec_kernel
        v = tl.load(vmin_ptr + r, mask=e, other=0).to(tl.int64) + t
        v += tl.where(t >= 0, tl.load(nsym_ptr + r, mask=e, other=0).to(tl.int64), 0)
        out = e & (v >= -(1 << 31)) & (v < (1 << 31))
        tl.store(out_ptr + i, v.to(tl.int32), mask=out)
        if tl.max((e & ~out).to(tl.int32), 0) > 0:
            tl.store(err_ptr, 1)


def rows_int32(a: "torch.Tensor", rows: int) -> "torch.Tensor":
    """1-d int64 rows (may be strided) as int32 clamped to ``[-1, rows]``; no host sync."""
    n = a.numel()
    out = torch.empty(n, dtype=torch.int32, device=a.device)
    if n:
        with _on(a.device):
            _rows_kernel[(_cdiv(n, 1024),)](a, out, n, a.stride(0), int(rows), BLK=1024, num_warps=4)
    return out


def prepare(parts, n: int) -> tuple[int, int, np.ndarray, "torch.Tensor"]:
    """``(cost_fp_sum, n_bad_rows, escapes, cf)`` over ``parts`` [(int32 symbols, int32 rows,
    model)], ``n`` symbols in all; as `lcrans.cpu.prepare`, ``cf`` on the device. One sync,
    two past ``_ESC_SPEC`` escapes (their offsets then compacted on the device)."""
    parts = [(sym.reshape(-1).contiguous(), row.reshape(-1).contiguous(), m) for sym, row, m in parts]
    dev = parts[0][0].device
    cf = torch.empty(n, dtype=torch.int64, device=dev)
    esc = torch.empty(n, dtype=torch.int8, device=dev)
    progs = [_cdiv(sym.numel(), _SLOT_BLOCK) for sym, _, _ in parts]
    Q, H, C = sum(progs), 4 + len(parts), min(_ESC_SPEC, n)
    # [escapes per program | head (sums, escapes, wide ones, per part) | first C claimed offsets | their
    # programs (int32)]
    work = torch.zeros(Q + H + C + (C + 1) // 2, dtype=torch.int64, device=dev)
    counts, tail = work[:Q], work[Q:]
    o = q = 0
    with _on(dev):
        for j, ((sym, row, m), k) in enumerate(zip(parts, progs)):
            if k:
                dt = m.device_tables(dev, encode=True)
                _slot_kernel[(k,)](
                    sym, row, dt["cdf"], dt["cost"], dt["start"], dt["vmin"], dt["nsym"],
                    cf[o:], esc[o:], counts[q:], tail, tail[H:], tail[H + C :].view(torch.int32),
                    sym.numel(), m.n_rows, q, j, C, BLK=_SLOT_BLOCK, num_warps=4,
                )  # fmt: skip
            o += sym.numel()
            q += k
    if dev.type == "cuda":
        host = torch.empty(tail.numel(), dtype=torch.int64, pin_memory=True)
        host.copy_(tail, non_blocking=True)
        torch.cuda.current_stream(dev).synchronize()
        h = host.numpy()
    else:
        h = tail.numpy()
    cost, bad, E, wide = (int(v) for v in h[:4])
    if E <= C:  # all claimed: in stream order, by program (each claims its escapes in order)
        t, p = h[H : H + E], h[H + C :].view(np.int32)[:E]
        if E > 1 and (p[1:] < p[:-1]).any():
            key = p.astype(np.int64) << 32 | np.arange(E)  # unique: a plain sort is stable
            key.sort()
            escapes = t[key & 0xFFFFFFFF]
        else:
            escapes = t.copy()
        return cost, bad, escapes, cf
    # the offsets' low words, compacted in stream order on the device; their high words too
    # if any is past int32
    ends = torch.cumsum(counts, 0)
    words = 2 if wide else 1
    out = torch.empty(E, dtype=torch.int32, device=dev)
    host = torch.empty(words * E, dtype=torch.int32, pin_memory=dev.type == "cuda")
    for k in range(words):
        _compact_escapes(parts, progs, esc, counts, ends, out, k == 1)
        host[k * E : (k + 1) * E].copy_(out, non_blocking=True)
    if dev.type == "cuda":
        torch.cuda.current_stream(dev).synchronize()
    h = host.numpy()
    # widened into pinned memory too: a fresh numpy array would page-fault all through (~0.9 ns
    # per escape)
    escapes = torch.empty(E, dtype=torch.int64, pin_memory=dev.type == "cuda").numpy()
    np.copyto(escapes, h[E:] if wide else h)
    if wide:
        escapes <<= 32
        escapes |= h[:E].view(np.uint32)
    return cost, bad, escapes, cf


def _compact_escapes(parts, progs, esc, counts, ends, out, hi: bool) -> None:
    """The escape offsets of ``parts`` (int32 symbols, int32 rows, model), their low (``hi``:
    high) words compacted into ``out``: by one launch past ``_ESC_PARTS`` parts, else one per
    part."""
    dev = out.device
    with _on(dev):
        if sum(k > 0 for k in progs) > _ESC_PARTS:
            keep = [(p, k) for p, k in zip(parts, progs) if k]
            tabs = [p[2].device_tables(dev, encode=True) for p, _ in keep]
            cols = [[p[0] for p, _ in keep], [p[1] for p, _ in keep],
                    [t["vmin"] for t in tabs], [t["nsym"] for t in tabs]]  # fmt: skip
            bases, tab, P = _esc_table(cols, [k for _, k in keep])
            _esc_kernel[(sum(progs),)](
                *bases, tab.to(dev), esc, counts, ends, out, sum(progs), P,
                TAB=True, HI=hi, BLK=_SLOT_BLOCK, num_warps=4,
            )  # fmt: skip
        else:
            o = q = 0
            for (sym, row, m), k in zip(parts, progs):
                if k:
                    dt = m.device_tables(dev, encode=True)
                    _esc_kernel[(k,)](
                        sym, row, dt["vmin"], dt["nsym"], sym, esc[o:], counts[q:], ends[q:], out, k,
                        sym.numel(), TAB=False, HI=hi, BLK=_SLOT_BLOCK, num_warps=4,
                    )  # fmt: skip
                o += sym.numel()
                q += k


def _esc_table(cols, progs) -> tuple[list, "torch.Tensor", int]:
    """``(bases, table, P)`` of the P parts with ``progs`` programs (all > 0): ``cols`` are
    int32 tensors per part (symbols, rows, then per-row tables), each column read at int32
    offsets from its lowest-addressed tensor; the symbol columns at the parts' positions."""
    sizes = [s.numel() for s in cols[0]]
    first = list(itertools.accumulate(progs, initial=0))[:-1]
    pos = list(itertools.accumulate(sizes, initial=0))
    bases, shifts = [], []
    for c, ts in enumerate(cols):
        if _INTERPRET_LOCK is not None and ts[0].is_cuda:
            base = torch.cat(ts)
            addr = [4 * o for o in itertools.accumulate((t.numel() for t in ts), initial=0)]
        else:
            addr = [t.data_ptr() for t in ts]
            base = ts[addr.index(min(addr))]
        bases.append(base)
        shifts += [(a - min(addr)) // 4 - (pos[k] if c < 2 else 0) for k, a in enumerate(addr[: len(ts)])]
    return bases, torch.tensor(first + pos[:-1] + pos[1:] + shifts, dtype=torch.int64), len(sizes)


def _excl_cumsum(a: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a)
    np.cumsum(a[:-1], out=out[1:])
    return out


def encode(cf: "torch.Tensor", N: int, precision: int, width: int = BLOCK,
           x0: int = LOWER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host ``(words uint32, block_words, heads uint64)`` for ``cf`` from `prepare` (rows in
    range) on ``N`` lanes, lane 0 starting at ``x0``."""
    n, N = cf.numel(), int(N)
    if not 1 <= N <= n:
        raise ValueError("need 1 <= lanes <= symbols")
    dev = cf.device
    T = _cdiv(n, N)
    W = int(width)
    lanes = block_lanes(N, W)
    G = lanes.size
    progs = _cdiv(N, BLOCK)
    cap = lanes * T
    base = _excl_cumsum(cap)
    # [region starts | cursors | final states]
    meta = torch.from_numpy(np.concatenate([base, cap, np.zeros(N, np.int64)])).to(dev)
    base_d, back = meta[:G], meta[G:]
    buf = torch.empty(int(cap.sum()), dtype=torch.int32, device=dev)
    with _on(dev):
        _enc_kernel[(progs,)](cf, buf, base_d, back, back[G:], n, N, T, int(x0), P=int(precision), BLK=BLOCK,
                              W=W, num_warps=1)
    back = back.cpu().numpy()
    w, heads = back[:G], back[G:].view(np.uint64)
    lens = cap - w
    total = int(lens.sum())
    out = torch.empty(total, dtype=torch.int32, device=dev)
    if total:
        gi = torch.from_numpy(np.concatenate([base + w, _excl_cumsum(lens), lens])).to(dev)
        chunks, swap = _cdiv(lens.max(), _GATHER_BLOCK), G > 65535
        with _on(dev):
            _gather_kernel[(G, chunks) if swap else (chunks, G)](
                buf, out, gi, G, BLK=_GATHER_BLOCK, SWAP=swap, num_warps=4
            )
    del buf
    words = out.cpu().numpy().view(np.uint32)
    return words, lens.astype(np.int64), heads


class Decode:
    """One stream's decoder state on the device. Header errors raise ``ValueError``; data
    errors are flagged on the device and reported by ``ok()``."""

    def __init__(self, words, block_words, escapes, heads, N: int, device=None, width: int = BLOCK,
                 x0: int = LOWER):
        if not _HAVE_TRITON:
            raise RuntimeError("the Triton backend needs torch and triton")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        words = np.ascontiguousarray(words, dtype=np.uint32).reshape(-1)
        escapes = np.ascontiguousarray(escapes, dtype=np.int64).reshape(-1)
        bw = np.asarray(block_words, dtype=np.int64).reshape(-1)
        heads = np.ascontiguousarray(heads, dtype=np.uint64).reshape(-1)
        self.N = N = int(N)
        if N < 1:
            raise ValueError("corrupt stream: no lanes")
        self.W = W = int(width)
        G = -(-N // W)
        self.progs = -(-N // BLOCK)
        if bw.size != G or (bw < 0).any() or int(bw.sum()) != words.size or heads.size != N:
            raise ValueError("corrupt stream: block sizes")
        if (heads < np.uint64(LOWER)).any():
            raise ValueError("corrupt stream: lane state below 2**32")
        gbase = _excl_cumsum(bw)

        cuda = dev.type == "cuda"
        nw, E = words.size, escapes.size
        h32 = torch.empty(max(nw, 1), dtype=torch.int32, pin_memory=cuda)
        h32.numpy()[:nw] = words.view(np.int32)
        Gp = G + (G & 1)
        X = self.progs * BLOCK
        e0 = X + 3 * Gp
        h64 = torch.zeros(e0 + max(E, 1), dtype=torch.int64, pin_memory=cuda)
        h64n = h64.numpy()
        h64n[:N] = heads.view(np.int64)
        h64n[X : X + G] = gbase
        h64n[X + Gp : X + Gp + G] = bw
        h64n[e0 : e0 + E] = escapes
        d32 = h32.to(dev, non_blocking=cuda)
        d64 = h64.to(dev, non_blocking=cuda)
        self.words = d32[:nw]
        self.escapes = d64[e0:]
        self.n_escapes = E
        self.x0 = int(x0)
        self.x = d64[:X]
        self.gbase = d64[X : X + G]
        self.glen = d64[X + Gp : X + Gp + G]
        self.rpos = d64[X + 2 * Gp : X + 2 * Gp + G]
        self.err = torch.zeros(G, dtype=torch.int32, device=dev)
        self.esc_cursor = torch.zeros(1, dtype=torch.int64, device=dev)
        self.esc_err = torch.zeros(1, dtype=torch.int32, device=dev)
        self._hold = (h32, h64)  # pinned: must outlive the async copies
        self._bufs = (d32, d64, self.err, self.esc_cursor, self.esc_err)
        self._stream = torch.cuda.current_stream(dev) if cuda else None

    def _follow(self) -> None:
        """Order the current stream after the previous launch's stream (no host sync)."""
        if self._stream is None:
            return
        cur = torch.cuda.current_stream(self.device)
        if cur != self._stream:
            cur.wait_stream(self._stream)
            for t in self._bufs:
                t.record_stream(cur)
            self._stream = cur

    def decode(self, row: "torch.Tensor", tables, pos0: int) -> "torch.Tensor":
        """int32 values of positions ``[pos0, pos0 + len(row))`` on the device; no host sync."""
        dev = self.device
        row = row.reshape(-1)
        if row.device != dev:
            raise ValueError(f"indexes must be on {dev}")
        row = row.contiguous()
        n, N, pos0 = row.numel(), self.N, int(pos0)
        out = torch.empty(n, dtype=torch.int32, device=dev)
        if n == 0:
            return out
        P, B = int(tables.precision), int(tables.lut_bits)
        dt = tables.device_tables(dev)
        self._follow()
        E = self.n_escapes
        if E:
            mark = torch.empty(n, dtype=torch.int8, device=dev)
            chunks = _cdiv(n, _ESC_CHUNK)
            cnt = torch.empty(chunks + 1, dtype=torch.int64, device=dev)
        else:
            mark = out
        t0 = pos0 // N
        with _on(dev):
            _dec_kernel[(self.progs,)](
                row, out, mark, dt["cdf"], dt["start"], dt["vmin"], dt["nsym"], dt["lut"],
                self.x, self.words, self.gbase, self.glen, self.rpos, self.err,
                n, N, pos0, t0, (pos0 + n - 1) // N - t0 + 1, int(tables.n_rows),
                P=P, SHIFT=P - B, LB=(1 << B) + 1, HAS_ESC=bool(E), BLK=BLOCK, W=self.W, num_warps=1,
            )  # fmt: skip
            if E:
                # k-th marker takes escapes[cursor + k]
                _esc_count_kernel[(chunks,)](mark, cnt, n, CHUNK=_ESC_CHUNK, num_warps=4)
                _esc_scan_kernel[(1,)](cnt, self.esc_cursor, self.esc_err, chunks, E, BLK=1024, num_warps=4)
                _esc_fill_kernel[(chunks,)](
                    out, mark, cnt, self.escapes, row, dt["vmin"], dt["nsym"], self.esc_err, n, E,
                    int(tables.n_rows), CHUNK=_ESC_CHUNK, num_warps=4,
                )  # fmt: skip
        return out

    def check(self) -> "torch.Tensor":
        """0-d device bool: lane 0 at ``x0``, the others at ``2**32``, all words and escapes
        consumed, no errors."""
        self._follow()
        bad = torch.stack(
            [
                self.x[0] != self.x0,
                (self.x[1 : self.N] != LOWER).any(),
                (self.rpos != self.glen).any(),
                (self.esc_cursor != self.n_escapes).any(),
                (self.err != 0).any(),
                self.esc_err.any(),
            ]
        ).any()
        return ~bad

    def ok(self) -> bool:
        """`check` on the host (one sync)."""
        return bool(self.check())
