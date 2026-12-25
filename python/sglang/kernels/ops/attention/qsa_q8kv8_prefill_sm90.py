"""Experimental native FP8 QSA256 prefill primitive for SM90."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "qsa_q8kv8_prefill_sm90",
        cuda_files=["qsa_q8kv8_prefill_sm90/entry.cuh"],
        cuda_wrappers=[
            ("dispatch", "sparse_qsa_q8kv8_dispatch"),
            ("direct_dispatch", "sparse_qsa_q8kv8_direct_dispatch"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-DNDEBUG",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "--use_fast_math",
        ],
        extra_dependencies=["cutlass"],
    )


def sparse_qsa_q8kv8_prefill_fwd(
    q, kv, indices, scale, identity, *, out, max_logits, lse
):
    """q:[N,64,256], kv:[slots,1,512] as [K,V], output:[N,64,256]."""
    if not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] != 9:
        raise ValueError("Native QSA Q8KV8 requires CUDA SM90")
    if q.ndim != 3 or q.shape[1:] != (64, 256) or q.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected contiguous FP8 q [N,64,256]")
    n = q.shape[0]
    if kv.ndim != 3 or kv.shape[1:] != (1, 512) or kv.dtype != q.dtype:
        raise ValueError("Expected FP8 packed [K256,V256] rows")
    if (
        indices.ndim != 3
        or indices.shape[:2] != (n, 1)
        or indices.dtype != torch.int32
        or indices.shape[-1] <= 0
        or indices.shape[-1] % 128
    ):
        raise ValueError("Expected int32 indices [N,1,128-aligned topk]")
    if kv.shape[0] < indices.shape[-1]:
        raise ValueError("Packed KV requires a zero padding band of topk rows")
    expected = (
        (out, (n, 64, 256), torch.bfloat16),
        (max_logits, (n, 64), torch.float32),
        (lse, (n, 64), torch.float32),
    )
    for t, shape, dtype in expected:
        if t.shape != shape or t.dtype != dtype:
            raise ValueError("Invalid native QSA output buffer")
    if identity.numel() != 1 or identity.dtype != torch.float32:
        raise ValueError("Native QSA requires one FP32 identity scale")
    for t in (q, kv, indices, identity, out, max_logits, lse):
        if t.device != q.device or not t.is_contiguous():
            raise ValueError("Native QSA tensors must be contiguous on the same device")
    if n == 0:
        return out
    _module()["dispatch"](
        q,
        kv,
        indices,
        identity,
        out,
        max_logits,
        lse,
        float(scale),
        torch._C._cuda_getCurrentRawStream(q.device.index),
    )
    return out


def sparse_qsa_q8kv8_direct_fwd(
    q, k, v, indices, q_scale, identity, *, out, max_logits, lse, scale
):
    """Native FP8 attention over independent contiguous K/V pools (SM90)."""
    n = q.shape[0]
    if (
        not q.is_cuda
        or torch.cuda.get_device_capability(q.device)[0] != 9
        or q.shape != (n, 64, 256)
        or q.dtype != torch.float8_e4m3fn
        or k.ndim != 3
        or k.shape[-1] != 256
        or v.shape != k.shape
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or k.shape[0] * k.shape[1] >= 2**31
    ):
        raise ValueError("Invalid SM90 QSA256 direct-pool tensors")
    if (
        indices.ndim != 3
        or indices.shape[:2] != (n, 1)
        or indices.shape[-1] % 128
        or indices.shape[-1] <= 0
        or indices.dtype != torch.int32
        or q_scale.shape != (n,)
        or q_scale.dtype != torch.float32
        or identity.numel() != 1
        or identity.dtype != torch.float32
    ):
        raise ValueError("Invalid QSA FP8 sparse indices/scales")
    for t, shape, dtype in (
        (out, (n, 64, 256), torch.bfloat16),
        (max_logits, (n, 64), torch.float32),
        (lse, (n, 64), torch.float32),
    ):
        if tuple(t.shape) != shape or t.dtype != dtype:
            raise ValueError("Invalid QSA FP8 output buffer")
    for t in (q, k, v, indices, q_scale, identity, out, max_logits, lse):
        if t.device != q.device or not t.is_contiguous():
            raise ValueError("QSA FP8 tensors must be contiguous on one CUDA device")
    if n:
        _module()["direct_dispatch"](
            q,
            k,
            v,
            indices,
            q_scale,
            identity,
            out,
            max_logits,
            lse,
            float(scale),
            torch._C._cuda_getCurrentRawStream(q.device.index),
        )
    return out
