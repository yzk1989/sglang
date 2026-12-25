"""Overlap zigzag CP input gathering with the two BF16 GDN projections.

The boundary keeps rank-local rows until this module. Only row-wise linear
projections move before sequence restoration; convolution and recurrence keep
their original globally ordered inputs. Unsupported operands use the original
gather-then-project path. This is independent of MoE input/output transport.
"""
import logging
import mmap
import os
from typing import List, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)
_WORKSPACE = {}
_LOGGED = set()
_CONTROL = None
_MIN_ROWS = 4096


def qwen_gdn_cp_async_enabled():
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    return (
        os.environ.get("SGLANG_QWEN_GDN_CP_ASYNC", "0") == "1"
        and p.enable_cp_tp_group_sharing
        and p.attn_cp_size == p.tp_size
        and p.tp_size > 1
        and p.attn_dp_size == 1
        and p.cp_strategy == "zigzag"
    )


def prepare_qwen_gdn_cp_workspace(hidden_size, max_local_rows):
    """Collective setup outside capture; subsequent layers share the workspace."""
    if not qwen_gdn_cp_async_enabled():
        return
    import torch.distributed._symmetric_memory as sm
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group.device_group
    name = group.group_name
    key = (torch.cuda.current_device(), name)
    required = max_local_rows * hidden_size * 2
    if _WORKSPACE.get(key, 0) >= required:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("GDN CP symmetric workspace must be prepared outside capture")
    sm.enable_symm_mem_for_group(name)
    sm.get_symm_mem_workspace(name, required)
    _WORKSPACE[key] = required


def restore_zigzag_rows(x, per_rank_rows, reverse_splits, reverse_index):
    """Drop per-rank padding before undoing the original multi-request zigzag."""
    padded = x.shape[0] // len(per_rank_rows)
    ranks = x.split(padded, dim=0)
    # Split rank views directly: compacting first would add a full-width copy
    # of the much wider projected activations before the final permutation.
    parts = []
    segments = len(reverse_splits) // len(per_rank_rows)
    for rank, (r, n) in enumerate(zip(ranks, per_rank_rows)):
        sizes = reverse_splits[rank * segments:(rank + 1) * segments]
        parts.extend(r[:n].split(sizes, dim=0))
    return torch.cat([parts[i] for i in reverse_index], dim=0)


@torch.library.custom_op("sglang::qwen_gdn_cp_async_projection", mutates_args=(), device_types="cuda")
def qwen_gdn_cp_async_projection(
    local_hidden: torch.Tensor,
    qkvz_weight: torch.Tensor,
    ba_weight: torch.Tensor,
    per_rank_rows: List[int],
    reverse_splits: List[int],
    reverse_index: List[int],
    group_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    import torch.distributed._symmetric_memory  # Register the fused operation.

    _, projected = torch.ops.symm_mem.fused_all_gather_matmul(
        local_hidden, [qkvz_weight.t(), ba_weight.t()], 0,
        group_name, return_A=False,
    )
    # Keep the separately tuned GEMMs and restore BOTH outputs before Conv/GDN.
    return tuple(restore_zigzag_rows(y, per_rank_rows, reverse_splits, reverse_index)
                 for y in projected)


@qwen_gdn_cp_async_projection.register_fake
def _fake(local_hidden, qkvz_weight, ba_weight, per_rank_rows,
          reverse_splits, reverse_index, group_name):
    n = sum(per_rank_rows)
    return (local_hidden.new_empty((n, qkvz_weight.shape[0])),
            local_hidden.new_empty((n, ba_weight.shape[0])))


def project_qwen_gdn_cp_input(local_hidden, forward_batch, layer):
    from sglang.srt.layers.cp.utils import cp_gather_after_forward
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import get_parallel

    global _CONTROL
    meta = forward_batch.attn_cp_metadata
    rows = list(meta.per_rank_logical_token or meta.per_rank_actual_token)
    padded = max(rows)
    w, b = layer.in_proj_qkvz.weight, layer.in_proj_ba.weight
    # All ranks must make the same collective choice: use the maximum rank
    # size, never the individual shard size, for the threshold.
    eligible = (
        padded >= _MIN_ROWS
        and local_hidden.is_cuda and local_hidden.dtype == torch.bfloat16
        and w.dtype == b.dtype == torch.bfloat16
        and isinstance(layer.in_proj_qkvz.quant_method, UnquantizedLinearMethod)
        and isinstance(layer.in_proj_ba.quant_method, UnquantizedLinearMethod)
        and layer.in_proj_qkvz.bias is None and layer.in_proj_ba.bias is None
        and w.is_contiguous() and b.is_contiguous()
    )
    control_path = os.environ.get("SGLANG_QWEN_GDN_CP_ASYNC_CONTROL")
    if control_path:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Live GDN A/B control requires eager prefill; remove control for graph capture")
        if _CONTROL is None:
            with open(control_path, "rb") as f:
                _CONTROL = mmap.mmap(f.fileno(), 1, access=mmap.ACCESS_READ)
        eligible = eligible and bool(_CONTROL[0])
    p = get_parallel()
    name = p.tp_group.device_group.group_name
    key = (torch.cuda.current_device(), name)
    required = padded * local_hidden.shape[1] * 2
    if eligible and _WORKSPACE.get(key, 0) < required:
        if torch.cuda.is_current_stream_capturing():
            eligible = False
        else:
            prepare_qwen_gdn_cp_workspace(local_hidden.shape[1], padded)
    if not eligible:
        return layer._forward_input_proj(cp_gather_after_forward(local_hidden, forward_batch))
    rank = p.attn_cp_rank
    x = local_hidden[:rows[rank]].contiguous()
    if x.shape[0] < padded:
        x = F.pad(x, (0, 0, 0, padded - x.shape[0]))
    if layer.layer_id not in _LOGGED:
        logger.info("Qwen GDN async CP projection active: layer=%s cp=%s local_rows=%s qkvz=%s ba=%s",
                    layer.layer_id, p.attn_cp_size, padded, tuple(w.shape), tuple(b.shape))
        _LOGGED.add(layer.layer_id)
    return qwen_gdn_cp_async_projection(
        x, w, b, rows, list(meta.reverse_split_len), list(meta.cp_reverse_index), name,
    )
