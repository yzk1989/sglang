from pathlib import Path
import torch
from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "qsa_q8kv8_prefill_direct_sm90",
        cuda_files=["qsa_q8kv8_prefill_direct_sm90/entry.cuh"],
        cuda_wrappers=[("direct_dispatch", "sparse_qsa_q8kv8_direct_dispatch")],
        extra_cuda_cflags=[
            "-O3",
            "-DNDEBUG",
            "-DCUTE_USE_PACKED_TUPLE=1",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "--use_fast_math",
        ],
        extra_dependencies=["cutlass"],
    )


def sparse_qsa_q8kv8_direct_fwd(
    q, k, v, indices, q_scale, identity, *, out, max_logits, lse, scale
):
    assert (
        k.shape[1] == 2
    ), "Native QSA prefill currently requires two KV heads per rank"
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
