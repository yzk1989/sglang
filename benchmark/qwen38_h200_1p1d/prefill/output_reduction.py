import torch
from peer import Peer, mapping


def install():
    from sglang.srt.layers.layer_boundary import ops, boundary
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet as GDN

    original = ops.cp_take_back_in_token_order
    assert original is boundary.cp_take_back_in_token_order
    buf = key = index = pending = None

    def project(layer, x, fb):
        nonlocal buf, pending
        assert pending is None, "previous GDN output not consumed"
        meta = fb.attn_cp_metadata
        if (
            meta is None
            or not hasattr(meta, "zigzag_index")
            or not meta.zigzag_index
            or not 4096 <= x.shape[0] <= 32768
            or x.ndim != 2
            or x.shape[1] != 3072
            or x.dtype != torch.bfloat16
            or torch.cuda.is_current_stream_capturing()
        ):
            return layer(x)
        p = get_parallel()
        if (
            p.attn_cp_size != 2
            or p.tp_size != 2
            or layer.reduce_results
            or not layer.input_is_parallel
            or layer.bias is not None
            or layer.weight.dtype != torch.bfloat16
            or layer.weight.shape != (2560, 3072)
            or not hasattr(layer.quant_method, "apply_into")
        ):
            return layer(x)
        if buf is None:
            buf = Peer(p.tp_group.device_group)
        assert buf.stream == torch.cuda.current_stream()
        y, b = layer(x, output_tensor=buf.store[: len(x)])
        assert y.data_ptr() == buf.store.data_ptr() and b is None
        pending = (fb, y)
        return y, b

    def take(hidden_states, residual, forward_batch, *, group):
        nonlocal pending, key, index
        if pending is None:
            return original(hidden_states, residual, forward_batch, group=group)
        fb, y = pending
        pending = None
        assert (
            fb is forward_batch
            and hidden_states.data_ptr() == y.data_ptr()
            and group is not None
        )
        p = get_parallel()
        rank = p.tp_rank
        meta = fb.attn_cp_metadata
        assert ops._sum_group(group).ranks == p.tp_group.ranks
        split = tuple(meta.split_list)
        order = tuple(meta.zigzag_index)
        rows = meta.per_rank_actual_token[rank]
        assert sum(split) == meta.total_seq_lens <= len(y) and rows > 0
        new = (split, order, rows)
        if new != key:
            index = mapping(*new, y.device)
            key = new
        out = buf.reduce(y, index)
        return out, residual

    GDN._cp_peer_project = staticmethod(project)
    ops.cp_take_back_in_token_order = boundary.cp_take_back_in_token_order = take
