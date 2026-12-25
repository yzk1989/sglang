"""H200 prefix attention and local HC normalization."""

import torch
import attention_tunable as impl


def sparse_gqa_paged_prefill_triton(
    q, k, v, table, indices, cu_q, kv_lens, scale, *, max_q
):
    selected = (
        len(q) >= 2048 and q.shape[1] == 24 and k.shape[1] == 2 and q.shape[2] == 256
    )
    cfg = (32, 1, 2) if selected else None
    impl._FORCED_CONFIG = cfg
    args = (q, k, v, table, indices, cu_q, kv_lens, scale)
    out = impl.sparse_gqa_paged_prefill_triton(*args, max_q=max_q)
    return out


def install_controls():
    import sglang.srt.layers.attention.qwen_sparse_attn_backend as backend

    backend.sparse_gqa_paged_prefill_triton = sparse_gqa_paged_prefill_triton
    from sglang.srt.layers.hyperconnection import GatedResidual

    old = GatedResidual.combine_and_normalize

    def combine(self, y, residuals, next_norm):
        self._hc_fuse_norm = (
            len(y) >= 2048 and self.hidden_size == 2560 and self.hc_count == 4
        )
        out, norm = old(self, y, residuals, next_norm)
        return out, norm

    GatedResidual.combine_and_normalize = combine

    # GatedResidualState's fused write/read is atomic after the boundary's row
    # transport. Set only this local pair's opt-in; do not relax hc_norms guards.
    from sglang.srt.layers.layer_boundary.residual.gated import GatedResidualState

    old_update = GatedResidualState.update_and_read_ffn_input

    def update(self, y, residual, out_norm=None):
        owner = getattr(self.attn_combine, "__self__", None)
        if owner is not None and hasattr(owner, "attn_hyper_connection"):
            hc = owner.attn_hyper_connection
            hc._hc_fuse_norm = (
                len(y) >= 2048
                and hc.hidden_size == 2560
                and hc.hc_count == 4
                and y.is_cuda
                and y.dtype == torch.bfloat16
            )
        return old_update(self, y, residual, out_norm)

    GatedResidualState.update_and_read_ffn_input = update
