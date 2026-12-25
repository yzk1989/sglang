"""Experimental SM90 Q8KV8 adapter for QSA's independent 256-dim K and V.

The native QSA256 variant stages packed [K256,V256] rows, consumes a 256-dim
query and returns the 256-dim weighted V. KV heads are folded into query rows and each GQA group is padded to 64.
This is an explicit opt-in backend: packing and padding can outweigh FP8 gains.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_query(
    Q,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    folded = x // (64 * 256)
    head = x // 256 % 64
    dim = x % 256
    qrow = folded // H
    group = folded % H
    values = tl.load(
        Q + qrow * S0 + (group * G + head) * S1 + dim * S2,
        mask=(qrow < N) & (head < G) & (dim < 256),
        other=0.0,
    )
    tl.store(OUT + x, values.to(OUT.dtype.element_ty), mask=folded < N * H)


@triton.jit
def _pack_kv(
    K,
    V,
    TABLE,
    CU,
    LENGTHS,
    OUT,
    BS: tl.constexpr,
    H: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(1)
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = x // (H * 512)
    head = x // 512 % H
    dim = x % 512
    length = tl.load(LENGTHS + req)
    valid = token < length
    slot = tl.load(TABLE + req * TS0 + token * TS1, mask=valid, other=0).to(tl.int64)
    kd = tl.minimum(dim, 255)
    vd = tl.maximum(dim - 256, 0)
    kb = tl.load(
        K + slot * KS0 + head * KS1 + kd * KS2, mask=valid & (dim < 256), other=0
    )
    vb = tl.load(
        V + slot * VS0 + head * VS1 + vd * VS2, mask=valid & (dim >= 256), other=0
    )
    start = tl.load(CU + req).to(tl.int64)
    tl.store(OUT + start * H * 512 + x, tl.where(dim < 256, kb, vb), mask=valid)


@triton.jit
def _pack_indices(
    INDICES,
    CUQ,
    CUK,
    LENS,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    BS: tl.constexpr,
    ENTRIES: tl.constexpr,
    TOPK: tl.constexpr,
    PAD_TOPK: tl.constexpr,
    SI0: tl.constexpr,
    SI1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    folded = x // PAD_TOPK
    col = x % PAD_TOPK
    row = folded // H
    head = folded % H
    valid_row = row < N
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = lo + ENTRIES
    steps = ENTRIES
    while steps > 0:
        mid = (lo + hi + 1) // 2
        start = tl.load(CUQ + mid)
        after = row >= start
        lo = tl.where(after, mid, lo)
        hi = tl.where(after, hi, mid - 1)
        steps = steps // 2
    entry = tl.minimum(lo, ENTRIES - 1)
    start = tl.load(CUQ + entry)
    end = tl.load(CUQ + entry + 1)
    req = entry % BS
    context_end = tl.load(LENS + entry)
    visible = row - start + context_end - (end - start) + 1
    logical = tl.load(
        INDICES + row * SI0 + col * SI1, mask=valid_row & (col < TOPK), other=-1
    )
    base = tl.load(CUK + req)
    context_length = tl.load(CUK + req + 1) - base
    packed = (base.to(tl.int64) + logical) * H + head
    valid = (
        valid_row
        & (col < TOPK)
        & (logical >= 0)
        & (logical < visible)
        & (logical < context_length)
    )
    tl.store(OUT + x, tl.where(valid, packed, -1).to(tl.int32), mask=folded < N * H)


@triton.jit
def _unpack_output(
    IN, OUT, N: tl.constexpr, H: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr
):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = x // (H * G * 256)
    head = x // 256 % (H * G)
    dim = x % 256
    folded = row * H + head // G
    src = (folded * 64 + head % G) * 256 + dim
    value = tl.load(IN + src, mask=row < N, other=0.0)
    tl.store(OUT + x, value, mask=row < N)


class QSAQ8KV8Workspace:
    """Grow-only scratch reused sequentially on the caller's CUDA stream."""

    def __init__(self):
        self.buffers = {}
        self._identity_scale = None
        self._context_key = None

    def _buffer(self, name, shape, dtype, device):
        old = self.buffers.get(name)
        if (
            old is None
            or old.device != device
            or old.dtype != dtype
            or old.shape[1:] != shape[1:]
            or old.shape[0] < shape[0]
        ):
            old = torch.empty(shape, dtype=dtype, device=device)
            self.buffers[name] = old
        return old[: shape[0]]

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_table: torch.Tensor,
        indices: torch.Tensor,
        cu_q: torch.Tensor,
        kv_lens: torch.Tensor,
        scale: float,
        *,
        context_lens: Sequence[int],
    ):
        if not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] != 9:
            raise ValueError("QSA flashmla_sparse_q8 requires CUDA SM90")
        if q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[-1] != 256:
            raise ValueError("QSA Q8 prefill requires BF16 q [tokens, heads, 256]")
        if (
            k_cache.ndim != 3
            or k_cache.shape[-1] != 256
            or v_cache.shape != k_cache.shape
            or k_cache.dtype != torch.float8_e4m3fn
            or v_cache.dtype != k_cache.dtype
        ):
            raise ValueError("QSA Q8 prefill requires independent FP8 E4M3 K/V pools")
        if any(
            x.device != q.device
            for x in (k_cache, v_cache, slot_table, indices, cu_q, kv_lens)
        ):
            raise ValueError("QSA Q8 prefill tensors must share one CUDA device")
        lengths = tuple(int(x) for x in context_lens)
        bs = len(lengths)
        h = k_cache.shape[1]
        if h <= 0 or q.shape[1] % h or not 0 < q.shape[1] // h <= 64:
            raise ValueError("QSA Q8 prefill requires 1..64 query heads per KV head")
        if (
            not bs
            or slot_table.ndim != 2
            or slot_table.shape[0] != bs
            or any(x < 0 or x > slot_table.shape[1] for x in lengths)
        ):
            raise ValueError("Invalid QSA Q8 request context lengths")
        entries = cu_q.numel() - 1
        if (
            cu_q.ndim != 1
            or entries <= 0
            or entries % bs
            or kv_lens.shape != (entries,)
        ):
            raise ValueError("QSA Q8 requires cu_q/kv_lens for whole request groups")
        if (
            indices.ndim != 2
            or indices.shape[0] != q.shape[0]
            or indices.shape[1] <= 0
            or indices.dtype != torch.int32
            or cu_q.dtype != torch.int32
            or kv_lens.dtype != torch.int32
            or slot_table.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Invalid QSA Q8 sparse metadata")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("QSA attention scale must be finite and positive")
        n, qheads, _ = q.shape
        if n == 0:
            return torch.empty_like(q)
        if not sum(lengths):
            raise ValueError("Nonempty QSA queries require nonempty contexts")
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "Experimental QSA Q8 prefill requires eager prefill (CUDA graphs disabled)"
            )
        from sglang.kernels.ops.attention.qsa_q8kv8_prefill_sm90 import (
            sparse_qsa_q8kv8_prefill_fwd,
        )

        g = qheads // h
        topk = indices.shape[1]
        pad_topk = triton.cdiv(topk, 128) * 128
        real_rows = sum(lengths) * h
        if real_rows + pad_topk >= 2**31:
            raise ValueError("QSA Q8 packed context exceeds int32 index range")
        qbuf = self._buffer("q", (n * h, 64, 256), torch.float8_e4m3fn, q.device)
        kvbuf = self._buffer(
            "kv", (real_rows + pad_topk, 1, 512), torch.float8_e4m3fn, q.device
        )
        ibuf = self._buffer("indices", (n * h, 1, pad_topk), torch.int32, q.device)
        obuf = self._buffer("out", (n * h, 64, 256), torch.bfloat16, q.device)
        mbuf = self._buffer("max", (n * h, 64), torch.float32, q.device)
        lbuf = self._buffer("lse", (n * h, 64), torch.float32, q.device)
        # Keep CPU-to-device metadata in persistent buffers: no query tensor sync.
        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length)
        cuk = self._buffer("cuk", (bs + 1,), torch.int32, q.device)
        lens = self._buffer("lens", (bs,), torch.int32, q.device)
        context_key = (q.device, lengths)
        if self._context_key != context_key:
            cuk.copy_(torch.tensor(cu, dtype=torch.int32))
            lens.copy_(torch.tensor(lengths, dtype=torch.int32))
            self._context_key = context_key
        _pack_query[(triton.cdiv(n * h * 64 * 256, 1024),)](
            q, qbuf, n, h, g, *q.stride(), BLOCK=1024
        )
        _pack_kv[(triton.cdiv(max(lengths) * h * 512, 1024), bs)](
            k_cache.view(torch.uint8),
            v_cache.view(torch.uint8),
            slot_table,
            cuk,
            lens,
            kvbuf.view(torch.uint8),
            bs,
            h,
            *k_cache.stride(),
            *v_cache.stride(),
            *slot_table.stride(),
            BLOCK=1024,
        )
        kvbuf[real_rows:].zero_()
        _pack_indices[(triton.cdiv(n * h * pad_topk, 512),)](
            indices,
            cu_q,
            cuk,
            kv_lens,
            ibuf,
            n,
            h,
            bs,
            entries,
            topk,
            pad_topk,
            *indices.stride(),
            BLOCK=512,
        )
        if self._identity_scale is None or self._identity_scale.device != q.device:
            self._identity_scale = torch.ones((), dtype=torch.float32, device=q.device)
        sparse_qsa_q8kv8_prefill_fwd(
            qbuf,
            kvbuf,
            ibuf,
            scale,
            self._identity_scale,
            out=obuf,
            max_logits=mbuf,
            lse=lbuf,
        )
        result = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        _unpack_output[(triton.cdiv(result.numel(), 1024),)](
            obuf, result, n, h, g, BLOCK=1024
        )
        return result
