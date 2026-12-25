"""Opt-in, reversible expert placement for CP=TP=EP two-rank diagnostics.

Router logits and logical TopK stay unchanged. Expert weights and scales move
with their logical IDs; a declared in-place op maps only the selected IDs.
Placement changes happen once per layer between workload phases, never on
normal tokens. The CPU group broadcasts the phase at layer0 so ranks cannot
choose different collectives if a control byte changes at a call boundary.
"""
import json
import logging
import mmap
import os
import torch
import triton
import triton.language as tl

_LAYERS = {}
_STATE = {}
_INDEX = {}
_RUN_FLAGS = 33 if os.environ.get('SGLANG_QWEN_CP_RS', '0') == '1' else 1
_CONTROL = None
_MAPPING = None
if os.environ.get('SGLANG_QWEN_STATIC_PLACEMENT'):
    with open(os.environ['SGLANG_QWEN_STATIC_PLACEMENT']) as f:
        _MAPPING = json.load(f)['physical_to_logical_map']
    if len(_MAPPING) != 48 or any(sorted(p) != list(range(512)) for p in _MAPPING):
        raise ValueError('Expected a bijective 48-layer, 512-expert placement')
    with open(os.environ['SGLANG_QSA_TUNE_CONTROL'], 'rb') as f:
        _CONTROL = mmap.mmap(f.fileno(), 1, access=mmap.ACCESS_READ)


def current_phase_flags():
    return _RUN_FLAGS


@triton.jit
def _map_selected_ids(IDS, MAP, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(IDS + i, i < N, -1)
    y = tl.load(MAP + x, (i < N) & (x >= 0) & (x < 512), -1)
    tl.store(IDS + i, y, i < N)


def _change_weights(layer_id, enabled, weights):
    from sglang.srt.runtime_context import get_parallel
    p = get_parallel()
    if not (p.tp_size == p.attn_cp_size == p.moe_ep_size == 2
            and p.moe_tp_size == p.moe_dp_size == p.attn_dp_size == p.pp_size == 1):
        raise ValueError('Static diagnostic placement currently requires CP=TP=EP2, DP/PP1')
    if _STATE.get(layer_id, False) == enabled:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('Expert placement transitions must run outside CUDA graph capture')
    group = p.tp_group
    rank = group.rank_in_group
    physical_to_logical = torch.tensor(_MAPPING[layer_id], device=weights[0].device, dtype=torch.long)
    logical_to_physical = torch.argsort(physical_to_logical)
    order = physical_to_logical if enabled else logical_to_physical
    for weight in weights:
        if weight.shape[0] != 256:
            raise ValueError('Expert parameter has an unsupported physical layout')
        # The expert axis remains outermost after DeepGEMM's weight transforms.
        source = weight.detach().contiguous()
        wire = source.view(torch.uint8) if source.dtype == torch.float8_e4m3fn else source
        gathered = wire.new_empty((512, *wire.shape[1:]))
        group.all_gather_into_tensor(gathered, wire)
        selected = gathered.index_select(0, order[rank * 256:(rank + 1) * 256])
        weight.copy_(selected.view(source.dtype))
    _INDEX[layer_id] = logical_to_physical.to(torch.int32)
    _STATE[layer_id] = enabled
    logging.getLogger(__name__).info("Qwen static expert placement transition layer=%s enabled=%s rank=%s", layer_id, enabled, rank)


@torch.library.custom_op('sglang::qwen_static_expert_placement_',
                        mutates_args=('ids',), device_types='cuda')
def apply_placement_(ids: torch.Tensor, layer_id: int) -> None:
    global _RUN_FLAGS
    from sglang.srt.runtime_context import get_parallel
    if layer_id == 0:
        p = get_parallel()
        flags = [int(_CONTROL[0]) if p.tp_group.rank_in_group == 0 else None]
        torch.distributed.broadcast_object_list(flags, src=p.tp_group.ranks[0],
                                                group=p.tp_group.cpu_group)
        _RUN_FLAGS = flags[0]
    enabled = bool(_RUN_FLAGS & 64)
    # This stateful operator owns registered expert storage, like the enclosing
    # CP MoE custom op. Do not pass whole expert weights as mutated operands:
    # graph functionalization would otherwise clone them on normal tokens.
    experts = _LAYERS[layer_id].experts
    _change_weights(layer_id, enabled, (experts.w13_weight, experts.w2_weight,
                    experts.w13_weight_scale_inv, experts.w2_weight_scale_inv))
    if enabled and ids.numel():
        _map_selected_ids[(triton.cdiv(ids.numel(), 256),)](
            ids, _INDEX[layer_id], ids.numel(), 256)


@apply_placement_.register_fake
def _fake(ids, layer_id):
    return None


def install_static_expert_placement(layer):
    if _MAPPING is None:
        return
    from sglang.srt.runtime_context import get_exec
    if get_exec().moe.enable_eplb or get_exec().moe.init_expert_location != 'trivial':
        raise ValueError('Diagnostic placement cannot be combined with another remapper')
    if layer.layer_id in _LAYERS:
        raise ValueError('Duplicate expert-placement layer')
    _LAYERS[layer.layer_id] = layer
    original_forward = layer.topk.forward
    layer_id = layer.layer_id
    def forward(*args, **kwargs):
        topk = original_forward(*args, **kwargs)
        apply_placement_(topk.topk_ids, layer_id)
        return topk
    layer.topk.forward = forward
