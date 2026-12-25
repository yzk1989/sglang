"""Qwen zigzag CP MoE input transport, retaining the existing EP reduction.

The ordinary MoE-CP boundary gathers padded rank-major rows (not sequence
order). This path uses exactly that order for every packet field. Global
expert IDs are transported intact and the existing EP dispatcher owns them.
"""
import logging
import mmap
import os

import torch
import torch.nn.functional as F

_ENABLED = os.environ.get('SGLANG_QWEN_CP_MOE_FP8_TRANSPORT', '0') == '1'
_MIN_ROWS = int(os.environ.get('SGLANG_QWEN_CP_MOE_FP8_MIN_ROWS', '16384'))
_LAYERS = {}
_SHARED_GATE_UP = {}
_LOGGED = set()
_VERIFIED = set()
_CONTROL = None
if os.environ.get('QWEN_CP_MOE_FP8_CONTROL'):
    with open(os.environ['QWEN_CP_MOE_FP8_CONTROL'], 'rb') as f:
        _CONTROL = mmap.mmap(f.fileno(), 1, access=mmap.ACCESS_READ)
logger = logging.getLogger(__name__)


def qwen_cp_moe_fp8_enabled():
    if not _ENABLED:
        return False
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    return (p.enable_prefill_cp and p.enable_cp_tp_group_sharing
            and p.cp_strategy == 'zigzag' and p.attn_cp_size == p.tp_size > 1
            and p.attn_dp_size == p.moe_dp_size == p.pp_size == 1
            and p.tp_size % p.moe_ep_size == 0
            and get_moe_a2a_backend().value == 'none'
            and get_moe_runner_backend().is_deep_gemm())


def register_qwen_cp_moe_fp8_layer(layer):
    if qwen_cp_moe_fp8_enabled():
        if layer.reduce_results or layer.enable_shared_expert_fusion:
            raise ValueError('Qwen CP FP8 transport needs a boundary-owned reduction and separate shared expert')
        _LAYERS[layer.layer_id] = layer
        from sglang.srt.layers.cp.qwen_static_expert_placement import install_static_expert_placement
        install_static_expert_placement(layer)


def _validate_layer(layer):
    from sglang.srt.layers.moe.moe_runner import deep_gemm
    from sglang.srt.runtime_context import get_exec
    if (deep_gemm.deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        or not deep_gemm.deep_gemm_sm120.use_swizzle()
        or not layer.experts.quant_method.runner.runner_backend.is_deep_gemm()
        or layer.shared_expert is None or layer.shared_expert_gate is None
        or layer.shared_expert.gate_up_proj.weight.dtype != torch.bfloat16
        or layer.shared_expert.down_proj.weight.dtype != torch.bfloat16
        or layer.shared_expert.gate_up_proj.bias is not None):
        raise ValueError('Unsupported Qwen CP FP8 transport quantization/placement')
    if get_exec().moe.enable_eplb or get_exec().moe.init_expert_location != "trivial":
        from sglang.srt.runtime_context import get_parallel
        p = get_parallel()
        if (get_exec().moe.ep_num_redundant_experts != 0
            or get_exec().moe.ep_dispatch_algorithm != "dynamic"
            or p.moe_ep_size != p.tp_size or p.moe_tp_size != 1):
            raise ValueError(
                "Qwen CP FP8 EPLB requires whole-expert EP=TP, dynamic dispatch, "
                "and zero redundant experts"
            )


def _shared_gate_up_weight(layer, cp_size):
    """Replicate the small BF16 shared gate/up matrix once after weight load.

    Gathered rows are [rank, gate/up, local intermediate, hidden]. Regroup
    all gates before all ups for the original SiLU operator. Down weights
    remain partitioned and consume their original intermediate slice.
    """
    from sglang.srt.runtime_context import get_parallel
    if layer.layer_id not in _SHARED_GATE_UP:
        weight = layer.shared_expert.gate_up_proj.weight
        local_i = weight.shape[0] // 2
        full = weight.new_empty((cp_size * weight.shape[0], weight.shape[1]))
        get_parallel().tp_group.all_gather_into_tensor(full, weight)
        full = full.view(cp_size, 2, local_i, weight.shape[1]).transpose(0, 1).contiguous().view(-1, weight.shape[1])
        _SHARED_GATE_UP[layer.layer_id] = full
    return _SHARED_GATE_UP[layer.layer_id]


@torch.library.custom_op('sglang::qwen_cp_moe_fp8_transport', mutates_args=(), device_types='cuda')
def qwen_cp_moe_fp8_transport(local_hidden: torch.Tensor, layer_id: int,
                              padded_rows: int, cp_size: int, valid_rows: int = -1) -> torch.Tensor:
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
    from sglang.kernels.ops.quantization.qwen_cp_moe_fp8_packet import (
        add_gated_shared, pack_qwen_cp_moe_fp8, unpack_qwen_cp_moe_fp8)
    from sglang.srt.layers.dp_attention import moe_cp_all_gather_into_tensor
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
    recorder = get_global_expert_distribution_recorder()
    layer = _LAYERS[layer_id]
    if valid_rows < 0:
        valid_rows = local_hidden.shape[0]
    if valid_rows > local_hidden.shape[0] or valid_rows > padded_rows:
        raise ValueError("CP valid rows exceed the local input")
    if local_hidden.dtype != torch.bfloat16 or local_hidden.shape[0] > padded_rows:
        raise ValueError('Expected a BF16 CP shard no larger than the padded rank rows')
    # Identical padding/row ownership to layer_boundary.ops.moe_cp_gather.
    if local_hidden.shape[0] < padded_rows:
        local_hidden = F.pad(local_hidden, (0, 0, 0, padded_rows-local_hidden.shape[0]))
    flags = 1 if _CONTROL is None else _CONTROL[0]
    enabled = bool(flags & 1) and (padded_rows * cp_size >= _MIN_ROWS or flags & 4)
    if not enabled:
        gathered = local_hidden.new_empty((padded_rows * cp_size, local_hidden.shape[1]))
        moe_cp_all_gather_into_tensor(gathered, local_hidden)
        # Every rank computes the gathered rows, but count each logical token
        # once across CP. Holes between rank blocks are physical padding.
        rank = get_parallel().attn_cp_rank
        with recorder.with_select_experts_rows(rank * padded_rows, valid_rows):
            return layer(gathered)
    _validate_layer(layer)
    full_weight = _shared_gate_up_weight(layer, cp_size)
    shared_local = layer.shared_expert.act_fn(F.linear(local_hidden, full_weight))
    logits, _ = layer.gate(local_hidden)
    # TopK performs the native logical->physical remap before packing IDs.
    # Only the originating CP shard records them; gathering must not recount.
    with recorder.with_select_experts_rows(0, valid_rows):
        topk = layer.topk(local_hidden, logits)
    q, scale = sglang_per_token_group_quant_fp8(local_hidden, 128)
    payload = pack_qwen_cp_moe_fp8(q, scale, topk.topk_weights, topk.topk_ids,
                                  local_hidden, layer.shared_expert_gate.weight, shared_local, cp_size)
    gathered = payload.new_empty((padded_rows * cp_size, payload.shape[1]))
    moe_cp_all_gather_into_tensor(gathered, payload)
    q, sr, weights, ids, gate, shared_act = unpack_qwen_cp_moe_fp8(
        gathered, local_hidden.shape[1], topk.topk_ids.shape[1],
        shared_local.shape[1], get_parallel().tp_group.rank_in_group, cp_size)
    if flags & 2 and (layer_id, padded_rows) not in _VERIFIED:
        bf16 = local_hidden.new_empty(q.shape)
        moe_cp_all_gather_into_tensor(bf16, local_hidden)
        bq, bs = sglang_per_token_group_quant_fp8(bf16, 128)
        bl, _ = layer.gate(bf16)
        bt = layer.topk(bf16, bl)
        assert torch.equal(q.view(torch.uint8), bq.view(torch.uint8)), 'CP quantized values differ'
        assert torch.equal(sr, bs), 'CP quantization scales differ'
        assert torch.equal(ids, bt.topk_ids), 'CP global expert routes differ'
        assert torch.equal(weights, bt.topk_weights), 'CP routing weights differ'
        shared_ref, _ = layer.shared_expert.gate_up_proj(bf16)
        shared_ref = layer.shared_expert.act_fn(shared_ref)
        torch.testing.assert_close(shared_act, shared_ref, rtol=.008, atol=2e-6)
        logger.info('Qwen CP FP8 transport exact input/scale/routes/weights verified layer=%s rows=%s',
                    layer_id, q.shape[0])
        _VERIFIED.add((layer_id, padded_rows))
    # This checkpoint excludes shared experts from FP8 quantization. The
    # narrower intermediate travels in BF16; down projection stays local.
    shared, _ = layer.shared_expert.down_proj(shared_act)
    shape_only = local_hidden.new_empty(q.shape)
    routed = layer.experts.forward_impl(shape_only, StandardTopKOutput(weights, ids, None),
                                        pre_quant_input=(q, sr))
    output = add_gated_shared(routed, shared, gate)
    if layer_id not in _LOGGED:
        logger.info('Qwen CP FP8 fused transport layer=%s local_rows=%s payload_row_bytes=%s BF16_row_bytes=%s',
                    layer_id,padded_rows,payload.shape[1],local_hidden.shape[1]*2)
        _LOGGED.add(layer_id)
    return output


@qwen_cp_moe_fp8_transport.register_fake
def _fake(local_hidden, layer_id, padded_rows, cp_size, valid_rows=-1):
    return local_hidden.new_empty((padded_rows * cp_size, local_hidden.shape[1]))
