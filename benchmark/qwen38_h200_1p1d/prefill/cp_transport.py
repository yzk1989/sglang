"""CP2 FP8 hidden transport, with skinny BF16 BA exchange.

This uses the existing CP gather-ownership hook, not its BF16 async GEMM.
All eligibility decisions use shared metadata. Small/empty shards keep the
original gather -> existing FP8 projection. No conv/state/output contract changes.
"""

import torch
import torch.nn.functional as F
import torch.distributed as dist


def install():
    from sglang.srt.models import qwen4_exp as model
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.cp.utils import cp_gather_after_forward
    from sglang.srt.layers.cp.qwen_gdn_async_projection import restore_zigzag_rows
    from sglang.kernels.ops.gemm import fp8_scaled_mm
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    cache = {}

    def project(local, forward_batch, layer):
        p = get_parallel()
        meta = forward_batch.attn_cp_metadata
        rows = list(meta.per_rank_logical_token or meta.per_rank_actual_token)
        w = layer.in_proj_qkvz.weight
        b = layer.in_proj_ba.weight
        threshold = 12000
        eligible = (
            len(rows) == 2
            and p.attn_cp_size == p.tp_size == 2
            and p.attn_cp_rank == p.tp_rank
            and min(rows) >= threshold
            and local.dtype == w.dtype == b.dtype == torch.bfloat16
            and w.is_contiguous()
            and b.is_contiguous()
            and layer.in_proj_qkvz.bias is None
            and layer.in_proj_ba.bias is None
        )
        if not eligible:
            return layer._forward_input_proj(
                cp_gather_after_forward(local, forward_batch)
            )
        group = p.tp_group.device_group
        rank = p.attn_cp_rank
        lid = layer.layer_id
        if lid not in cache:
            scale = w.float().abs().amax(1, keepdim=True).clamp_min(1e-12) / 448
            qweight = (w.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).t()
            all_b = torch.empty(
                (b.shape[0] * 2, b.shape[1]), dtype=b.dtype, device=b.device
            )
            dist.all_gather_into_tensor(all_b, b, group=group)
            cache[lid] = (
                qweight,
                scale.t().contiguous(),
                all_b,
                w.data_ptr(),
                b.data_ptr(),
            )
        qw, sw, all_b, wp, bp = cache[lid]
        assert (wp, bp) == (w.data_ptr(), b.data_ptr()), (
            "projection weights changed; restart experiment"
        )
        n = max(rows)
        x = local[: rows[rank]].contiguous()
        if len(x) < n:
            x = F.pad(x, (0, 0, 0, n - len(x)))
        q, a = sglang_per_token_quant_fp8(x)

        def gather(t):
            out = torch.empty((n * 2, *t.shape[1:]), dtype=t.dtype, device=t.device)
            dist.all_gather_into_tensor(out, t, group=group)
            return out

        def restore(t):
            return restore_zigzag_rows(
                t, rows, list(meta.reverse_split_len), list(meta.cp_reverse_index)
            )

        fullq = restore(gather(q.view(torch.uint8))).view(torch.float8_e4m3fn)
        fulla = restore(gather(a))
        ba_local = F.linear(x, all_b)
        ba_full = gather(ba_local)[:, rank * b.shape[0] : (rank + 1) * b.shape[0]]
        result = fp8_scaled_mm(
            fullq, qw, fulla, sw, out_dtype=torch.bfloat16, bias=None
        )
        out = result, restore(ba_full)
        return out

    model.project_qwen_gdn_cp_input = project
    # The plain NCCL candidate needs no symmetric BF16 gather workspace.
    model.prepare_qwen_gdn_cp_workspace = lambda *args, **kwargs: None
