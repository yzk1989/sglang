"""GDN projection, restricted to PD prefill long rows."""

from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent


def install():
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet as GDN
    from sglang.kernels.ops.gemm import fp8_scaled_mm
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    old = GDN._forward_input_proj
    cache = {}

    def call(self, x):
        if (
            not isinstance(x, torch.Tensor)
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or len(x) < 2048
        ):
            return old(self, x)
        lid = self.layer_id
        w = self.in_proj_qkvz.weight
        if (
            w.dtype != torch.bfloat16
            or self.in_proj_qkvz.bias is not None
            or self.in_proj_ba.bias is not None
        ):
            return old(self, x)
        if lid not in cache:
            s = w.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 448
            q = (w.float() / s).clamp(-448, 448).to(torch.float8_e4m3fn).t()
            cache[lid] = (q, s.t().contiguous(), w.data_ptr())
        wq, sw, ptr = cache[lid]
        assert ptr == w.data_ptr(), "weights changed; restart test worker"
        q, s = sglang_per_token_quant_fp8(x)
        out = fp8_scaled_mm(q, wq, s, sw, out_dtype=torch.bfloat16, bias=None)
        ba, _ = self.in_proj_ba(x)
        return out, ba

    GDN._forward_input_proj = call
