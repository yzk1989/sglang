"""Opt-in SM90 FP8 QSA with direct independent K/V pool reads.

QK and PV use native FP8 GMMA, with FP32 accumulation/softmax and BF16 output.
No global-memory KV packing, BF16 conversion, or full-context copy is required.
"""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_query(
    Q,
    OUT,
    SCALE,
    N: tl.constexpr,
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


@triton.jit
def _physical_indices(
    IND,
    TABLE,
    REQ,
    LENS,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    PAD: tl.constexpr,
    POOL: tl.constexpr,
    IS0: tl.constexpr,
    IS1: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    WIDTH: tl.constexpr,
    TABLE_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    folded = tl.program_id(0)
    row = folded // H
    head = folded % H
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ix = tl.load(IND + row * IS0 + col * IS1, mask=col < TOPK, other=-1)
    length = tl.load(LENS + row)
    req = tl.load(REQ + row)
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
    physical = slot.to(tl.int64) * H + head
    tl.store(
        OUT + folded * PAD + col,
        tl.where(valid, physical, -1).to(tl.int32),
        mask=col < PAD,
    )


@triton.jit
def _unpack(
    IN, OUT, N: tl.constexpr, H: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = x // (H * G * 256)
    head = x // 256 % (H * G)
    d = x % 256
    src = ((row * H + head // G) * 64 + head % G) * 256 + d
    value = tl.load(IN + src, mask=row < N, other=0.0)
    tl.store(OUT + x, value, mask=row < N)


class QSAFP8DecodeWorkspace:
    def __init__(self):
        self.buffers = {}
        self._buffers_by_shape = {}

    def _buffer(self, name, shape, dtype, device):
        # Every captured graph embeds raw device pointers. Keep strong references
        # for ALL captured shapes, including buffers allocated in eager warmup.
        # Replacing the last shape lets the allocator recycle live graph inputs.
        key = (name, tuple(shape), dtype, torch.device(device))
        old = self._buffers_by_shape.get(key)
        if old is None:
            old = torch.empty(shape, dtype=dtype, device=device)
            self._buffers_by_shape[key] = old
        self.buffers[name] = old  # Expose the current view for numerical diagnostics.
        return old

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
            or req.shape != (n,)
            or lengths.shape != (n,)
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
        from sglang.kernels.ops.attention.qsa_q8kv8_prefill_sm90 import (
            sparse_qsa_q8kv8_direct_fwd,
        )

        g = qheads // h
        topk = indices.shape[1]
        pad = triton.cdiv(topk, 128) * 128
        qb = self._buffer("q", (n * h, 64, 256), torch.float8_e4m3fn, q.device)
        qs = self._buffer("q_scale", (n * h,), torch.float32, q.device)
        ib = self._buffer("indices", (n * h, 1, pad), torch.int32, q.device)
        ob = self._buffer("out", (n * h, 64, 256), torch.bfloat16, q.device)
        mb = self._buffer("max", (n * h, 64), torch.float32, q.device)
        lb = self._buffer("lse", (n * h, 64), torch.float32, q.device)
        identity = self._buffer("identity", (), torch.float32, q.device)
        identity.fill_(1.0)
        _quantize_query[(n * h,)](q, qb, qs, n, h, g, *q.stride(), dynamic, num_warps=8)
        _physical_indices[(n * h, triton.cdiv(pad, 256))](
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
            BLOCK=256,
        )
        sparse_qsa_q8kv8_direct_fwd(
            qb, k, v, ib, qs, identity, out=ob, max_logits=mb, lse=lb, scale=scale
        )
        result = torch.empty_like(q, memory_format=torch.contiguous_format)
        _unpack[(triton.cdiv(result.numel(), 1024),)](ob, result, n, h, g, BLOCK=1024)
        return result
