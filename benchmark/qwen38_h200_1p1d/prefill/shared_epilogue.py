"""Test-only BF16 shared gate epilogue, preserving mul rounding before add."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mul_add(
    raw, gate, out, N: tl.constexpr, H: tl.constexpr, GS: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < N
    a = tl.load(raw + i, m, other=0).to(tl.float32)
    g = tl.load(gate + (i // H) * GS, m, other=0).to(tl.float32)
    # Match two BF16 torch operations, without FMA/reassociation.
    product = (a * g).to(tl.bfloat16).to(tl.float32)
    y = tl.load(out + i, m, other=0).to(tl.float32)
    tl.store(out + i, product + y, m)


def apply(raw, gate, out):
    assert (
        raw.dtype == out.dtype == gate.dtype == torch.bfloat16
        and raw.is_contiguous()
        and out.is_contiguous()
    )
    assert raw.shape == out.shape and gate.numel() == len(raw)
    _mul_add[(triton.cdiv(raw.numel(), 1024),)](
        raw,
        gate,
        out,
        raw.numel(),
        raw.shape[1],
        gate.stride(0),
        1024,
        enable_fp_fusion=False,
    )
    return out
