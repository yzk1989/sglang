"""Opt-in native SM90 FP8 QSA prefill over independent K/V pools.

The optimized path currently requires two KV heads per rank. Physical slots
are shared across the two heads; CP segment and causal bounds are resolved
before the pipelined CUDA attention kernel. TMA writes only actual query heads,
avoiding padded global outputs and a separate unpack kernel.

QK and PV use native FP8 GMMA, with FP32 accumulation/softmax and BF16 output.
No global-memory KV packing, BF16 conversion, or full-context copy is required.
"""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _quantize_query(
    Q,
    OUT,
    SCALE,
    # Query row count changes with eager prefill batches; keep it out of the JIT key.
    N,
    H: tl.constexpr,
    G: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    DYNAMIC: tl.constexpr,
):
    row = tl.program_id(0)
    hs = tl.arange(0, 64)
    ds = tl.arange(0, 256)
    qrow = row // H
    group = row % H
    vals = tl.load(
        Q + qrow * S0 + (group * G + hs[:, None]) * S1 + ds[None, :] * S2,
        mask=hs[:, None] < G,
        other=0.0,
    ).to(tl.float32)
    scale = tl.full((), 1.0, tl.float32)
    if DYNAMIC:
        amax = tl.max(tl.max(tl.abs(vals), 1), 0)
        scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(amax / 448.0, 1.0e-12))))
    normalized = tl.minimum(tl.maximum(vals / scale, -448.0), 448.0)
    tl.store(OUT + row * 64 * 256 + hs[:, None] * 256 + ds[None, :], normalized)
    tl.store(SCALE + row, scale)


# Batch size, pool/table dimensions and CP entry counts vary during eager
# prefill. They affect addressing, not the kernel layout, so reuse one binary.
@triton.jit(
    do_not_specialize=["N", "POOL", "TS0", "WIDTH", "TABLE_ROWS", "ENTRIES"]
)
def _physical_indices(
    IND,
    TABLE,
    REQ,
    LENS,
    OUT,
    # Query row count changes with eager prefill batches; keep it out of the JIT key.
    N,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    PAD: tl.constexpr,
    POOL,
    IS0: tl.constexpr,
    IS1: tl.constexpr,
    TS0,
    TS1: tl.constexpr,
    WIDTH,
    TABLE_ROWS,
    ENTRIES,
    BLOCK: tl.constexpr,
):
    folded = tl.program_id(0)
    row = folded
    head = 0
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ix = tl.load(IND + row * IS0 + col * IS1, mask=col < TOPK, other=-1)
    lo = tl.full((), 0, tl.int32)
    hi = tl.full((), ENTRIES, tl.int32)
    steps = ENTRIES
    while steps > 0:
        mid = (lo + hi + 1) // 2
        after = row >= tl.load(REQ + mid)
        lo = tl.where(after, mid, lo)
        hi = tl.where(after, hi, mid - 1)
        steps = steps // 2
    entry = tl.minimum(lo, ENTRIES - 1)
    start = tl.load(REQ + entry)
    end = tl.load(REQ + entry + 1)
    length = row - start + tl.load(LENS + entry) - (end - start) + 1
    req = entry % TABLE_ROWS
    valid = (
        (col < TOPK)
        & (ix >= 0)
        & (ix < length)
        & (ix < WIDTH)
        & (req >= 0)
        & (req < TABLE_ROWS)
    )
    slot = tl.load(
        TABLE + req.to(tl.int64) * TS0 + ix.to(tl.int64) * TS1, mask=valid, other=0
    )
    valid = valid & (slot >= 0) & (slot < POOL)
    physical = slot.to(tl.int64)
    tl.store(
        OUT + folded * PAD + col,
        tl.where(valid, physical, -1).to(tl.int32),
        mask=col < PAD,
    )


class QSAFP8PrefillWorkspace:
    def __init__(self):
        self.buffers = {}

    def _buffer(self, name, shape, dtype, device):
        # Prefill runs eagerly: retain only the largest buffer for each purpose.
        # Decode's per-shape graph retention is unsafe here because variable
        # prefill batch sizes would accumulate hundreds of large allocations.
        size = math.prod(shape)
        old = self.buffers.get(name)
        if (
            old is None
            or old.numel() < size
            or old.dtype != dtype
            or old.device != device
        ):
            old = torch.empty((size,), dtype=dtype, device=device)
            self.buffers[name] = old
        return old[:size].view(shape)

    def forward(self, q, k, v, table, req, indices, lengths, scale, *, dynamic=True):
        if (
            q.ndim != 3
            or q.shape[-1] != 256
            or q.dtype != torch.bfloat16
            or k.ndim != 3
            or k.shape[-1] != 256
            or v.shape != k.shape
            or k.dtype != torch.float8_e4m3fn
            or v.dtype != k.dtype
        ):
            raise ValueError("QSA FP8 requires BF16 Q and independent FP8 K/V, dim 256")
        n, qheads, _ = q.shape
        h = k.shape[1]
        if not 0 < h or qheads % h or not 0 < qheads // h <= 64:
            raise ValueError("QSA FP8 supports 1..64 query heads per KV head")
        if (
            indices.ndim != 2
            or indices.shape[0] != n
            or indices.shape[1] <= 0
            or indices.dtype != torch.int32
            or req.ndim != 1
            or req.numel() < 2
            or lengths.shape != (req.numel() - 1,)
            or req.dtype not in (torch.int32, torch.int64)
            or lengths.dtype not in (torch.int32, torch.int64)
            or table.ndim != 2
            or table.dtype not in (torch.int32, torch.int64)
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Invalid QSA FP8 metadata")
        for t in (q, k, v, table, req, indices, lengths):
            if not t.is_cuda or t.device != q.device:
                raise ValueError("QSA FP8 requires one CUDA device")
        if not k.is_contiguous() or not v.is_contiguous():
            raise ValueError("QSA FP8 requires contiguous K/V pools")
        if n == 0:
            return torch.empty_like(q)
        from sglang.kernels.ops.attention.qsa_q8kv8_prefill_direct_sm90 import (
            sparse_qsa_q8kv8_direct_fwd,
        )

        g = qheads // h
        topk = indices.shape[1]
        pad = triton.cdiv(topk, 128) * 128
        qb = self._buffer("q", (n * h, 64, 256), torch.float8_e4m3fn, q.device)
        qs = self._buffer("q_scale", (n * h,), torch.float32, q.device)
        ib = self._buffer("indices", (n, 1, pad), torch.int32, q.device)
        ob = self._buffer("out", (n * h, g, 256), torch.bfloat16, q.device)
        mb = self._buffer("max", (n * h, 64), torch.float32, q.device)
        lb = self._buffer("lse", (n * h, 64), torch.float32, q.device)
        identity = self._buffer("identity", (), torch.float32, q.device)
        identity.fill_(1.0)
        _quantize_query[(n * h,)](q, qb, qs, n, h, g, *q.stride(), dynamic, num_warps=8)
        _physical_indices[(n, triton.cdiv(pad, 256))](
            indices,
            table,
            req,
            lengths,
            ib,
            n,
            h,
            topk,
            pad,
            k.shape[0],
            *indices.stride(),
            *table.stride(),
            table.shape[1],
            table.shape[0],
            req.numel() - 1,
            BLOCK=256,
        )
        sparse_qsa_q8kv8_direct_fwd(
            qb, k, v, ib, qs, identity, out=ob, max_logits=mb, lse=lb, scale=scale
        )
        return ob.view(n, qheads, 256)


_WORKSPACES = {}


def sparse_qsa_fp8_paged_prefill(
    q, k, v, table, indices, cu_q, lengths, scale, **unused
):
    if k.ndim != 3 or k.shape[1] != 2:
        raise ValueError("Native QSA prefill currently requires two KV heads per rank")
    if (
        cu_q.dtype != torch.int32
        or lengths.dtype != torch.int32
        or table.dtype != torch.int32
    ):
        raise ValueError(
            "Native QSA prefill requires int32 causal and request metadata"
        )
    key = q.device
    if key not in _WORKSPACES:
        _WORKSPACES[key] = QSAFP8PrefillWorkspace()
    return _WORKSPACES[key].forward(q, k, v, table, cu_q, indices, lengths, scale)
