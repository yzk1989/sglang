"""Hopper HC gated combine followed by grouped Gemma RMSNorm.

Both outputs are materialized. Variance uses the rounded BF16 residual,
matching the unfused sequence rather than normalizing an FP32 intermediate.
"""
import torch
from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args

@cache_once
def _module():
    args=make_cpp_args(4,2560,is_arch_support_pdl(),torch.bfloat16)
    return load_jit("hc_combine_norm",*args,cuda_files=["elementwise/hc_combine_norm.cuh"],
                    cuda_wrappers=[("run",f"HcCombineNormKernel<{args}>::run")])

def hc_combine_norm(y,r,n,w,nw,eps=1e-6,out=None,norm_out=None):
    if out is None: out=torch.empty_like(r)
    if norm_out is None: norm_out=torch.empty_like(r)
    if r.numel():
        _module().run(y.reshape(-1,2560),r.reshape(-1,10240),n.reshape(-1,10240),w,
                      out.reshape(-1,10240),nw,norm_out.reshape(-1,10240),eps)
    return out,norm_out
